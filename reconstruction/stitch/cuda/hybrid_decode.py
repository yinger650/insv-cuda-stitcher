"""Run the software HEVC workers used by the live CUDA stitch capture."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from capture_merge_uv import SAMPLE_SOURCE, run_capture


def ring_ready(path):
    try:
        with path.open("rb") as file:
            return any(file.read(4))
    except FileNotFoundError:
        return False


def cpu_ranges(boundaries, interval, advance=0):
    ranges = []
    for index in range(interval - advance, len(boundaries) - 1, interval):
        first, end = boundaries[index:index + 2]
        if ranges and ranges[-1][0] + ranges[-1][1] == first:
            ranges[-1][1] += end - first
        else:
            ranges.append([first, end - first])
    if not ranges:
        raise ValueError("The requested interval selects no CPU GOPs")
    return ranges


def worker_plan(boundaries, interval, advance, lanes, secondary=None, secondary_delay=0):
    """Return (span, worker) in source order. An overlapping GOP goes to the primary."""
    if secondary_delay and (secondary is None or not 0 < secondary_delay < secondary):
        raise ValueError("Secondary GOP delay requires a secondary interval longer than the delay")
    primary = cpu_ranges(boundaries, interval, advance)
    if secondary is None:
        plan = [(span, i % lanes) for i, span in enumerate(primary)]
    else:
        if lanes != 2 or min(interval, secondary) < 2 or not 0 <= advance < min(interval, secondary):
            raise ValueError("Independent CPU intervals require two workers and a valid GOP advance")
        starts = {span[0] for span in primary}
        plan = [(span, 0) for span in primary]
        # Delay the first secondary window, without wrapping it into the
        # bootstrap GOP or adding a partial interval before it.
        extra = cpu_ranges(boundaries, secondary, advance - secondary_delay)
        plan.extend((span, 1) for span in extra if span[0] not in starts)
        plan.sort()
    if {worker for _, worker in plan} != set(range(lanes)):
        raise ValueError("Each CPU decoder must receive at least one GOP")
    return plan


def spaced_windows(boundaries, first, count, advance, lanes):
    """Distribute complete GOPs over the remaining timeline, including its short tail."""
    last = len(boundaries) - 2
    if not 0 <= advance < first or not 2 <= count <= last - first + 1 or lanes not in (1, 2):
        raise ValueError("Invalid CPU window count, first GOP or lens advance")
    # Round to nearest with ties up. Shift only after rounding so both lenses
    # have the same spacing and neither ever schedules the bootstrap GOP.
    intervals = count - 1
    result = []
    for i in range(count):
        gop = first + (i * (last - first) + intervals // 2) // intervals - advance
        start, end = boundaries[gop:gop + 2]
        result.append(([start, end - start], i % lanes))
    return result


def worker_timings(output, plans, lanes):
    """Read the producer's window times, independently of the GPU uploader's wait counters."""
    timings = []
    for i in range(2 * lanes):
        lane, track = divmod(i, 2)
        log = (output / f"hybrid-lens-{i}.log").read_text(errors="replace")
        rows = [json.loads(line[len("X5_WINDOW "):]) for line in log.splitlines()
                if line.startswith("X5_WINDOW ")]
        if not rows:  # Older worker binaries only wrote the total frame count.
            continue
        if [[row["first"], row["count"]] for row in rows] != [span for span, owner in plans[track] if owner == lane]:
            raise RuntimeError(f"X5 worker {i} timings disagree with its assigned frame windows")
        for row in rows:
            if (row["track"] != track or row["threads"] < 1 or row["ringFullNs"] < 0 or
                    row["packPublishNs"] < 0 or row["ringFullNs"] + row["packPublishNs"] > row["elapsedNs"]):
                raise RuntimeError(f"Invalid X5 worker {i} timing: {row}")
        layout = "yuv420p" if "X5_PLANAR_RING" in log.splitlines() else "nv12"
        timings.append(dict(track=track, lane=lane, windows=rows, ringFormat=layout,
                            activeNs=sum(r["elapsedNs"] - r["ringFullNs"] for r in rows),
                            ringFullNs=sum(r["ringFullNs"] for r in rows),
                            packPublishNs=sum(r["packPublishNs"] for r in rows)))
    if timings and len(timings) != 2 * lanes:
        raise RuntimeError("Missing X5 window timings for one or more workers")
    return timings


def dispatch_config(args):
    config = {"dispatch": str(args.native_decode_dispatch.resolve(strict=True))}
    if args.decode_ahead:
        from capture_merge_uv import SAMPLE_SOURCE
        from reencode_stitch_shards import indexed_hevc_packets

        index = indexed_hevc_packets(SAMPLE_SOURCE, include_bootstrap=args.nvdec_early)
        config.update(depth=args.decode_ahead, source=index["source"], packets=index["packets"])
        config["earlyLanes"] = args.nvdec_early
        config["earlySeams"] = bool(args.cuda_flow_ahead)
        config["lanes"] = args.nvdec_devices
        config["mapped"] = args.nvdec_mapped
        config["overlapCopy"] = args.nvdec_overlap_copy
    return config


def capture_hybrid(output, script, args, frame_indices):
    from replay_stitch_shards import source_boundaries

    directory = Path(__file__).resolve().parent
    source = SAMPLE_SOURCE
    boundaries = source_boundaries(source)
    intervals = [args.hybrid_gop_interval, args.hybrid_track1_interval or args.hybrid_gop_interval]
    advance = intervals[1] // 2 if args.hybrid_stagger else (args.hybrid_advance or 0)
    lanes = 2 if args.hybrid_parallel_gops else 1
    if args.hybrid_windows:
        plans = [spaced_windows(boundaries, *args.hybrid_windows, shift, lanes) for shift in (0, advance)]
    else:
        plans = [worker_plan(boundaries, interval, shift, lanes, args.hybrid_secondary_interval,
                             args.hybrid_secondary_delay)
                 for interval, shift in zip(intervals, (0, advance))]
    track_ranges = [[span for span, _ in plan] for plan in plans]
    owners = [[worker for _, worker in plan] for plan in plans]
    worker_cpus = [args.hybrid_worker_cpus]
    if lanes == 2:
        worker_cpus.append(args.hybrid_secondary_cpus or args.hybrid_worker_cpus)
    if args.nvdec_devices:
        for track, devices in enumerate(args.nvdec_devices):
            remaining = sum(not any(start <= first < start + count for start, count in track_ranges[track])
                            for first in boundaries[1:-1])
            if remaining < len(devices):
                raise ValueError(f"Track {track} has only {remaining} GPU GOPs after SDK and CPU assignments")
    worker, library = (path.resolve(strict=True) for path in args.hybrid_decode)
    started = time.monotonic()

    with TemporaryDirectory(prefix="x5-hybrid-", dir="/dev/shm") as temporary:
        rings = Path(temporary)
        paths = [rings / f"lens-{i}.ring" for i in range(lanes * 2)]
        config = dict(library=str(library), rings=[str(path) for path in paths],
                      pin=not args.hybrid_staged_upload)
        if args.native_decode_dispatch:
            config.update(dispatch_config(args), trackRanges=track_ranges, owners=owners, parallel=lanes > 1,
                          uploadDepth=args.hybrid_upload_ahead)
            hook, token = directory / "install_decode_dispatch.js", "X5_DISPATCH_CONFIG"
        else:
            config.update(ranges=track_ranges[0])
            hook, token = directory / "install_hybrid_decode.js", "X5_HYBRID_CONFIG"
        script += hook.read_text(encoding="utf-8").replace(token, json.dumps(config))
        workers = []
        try:
            for i, path in enumerate(paths):
                lane, track = divmod(i, 2)
                cpus = worker_cpus[lane]
                affinity = ["taskset", "-c", cpus[track]] if cpus else []
                with path.with_suffix(".log").open("wb") as log:
                    workers.append(subprocess.Popen([
                        *affinity, str(worker), str(source), str(track), str(path),
                        *(str(value) for span, owner in plans[track] if owner == lane for value in span),
                    ], stdout=log, stderr=subprocess.STDOUT))
            deadline = time.monotonic() + 10
            while not all(ring_ready(path) for path in paths):
                if time.monotonic() >= deadline or any(worker.poll() not in (None, 0) for worker in workers):
                    diagnostics = [log.read_text(errors="replace").strip() for log in rings.glob("*.log")]
                    raise RuntimeError(f"Could not start the X5 software HEVC workers: {diagnostics}")
                time.sleep(0.01)
            captures = run_capture(output, script, args.accel, frame_indices, video=True, cancellable=True,
                                   flowstate=args.flowstate, source_quality=args.source_quality)
            reports = [row for row in captures if row["record"] == "hybrid-decode"]
            if len(reports) != 1 or sorted(d["track"] for d in reports[0]["decoders"]) != [0, 1]:
                # Once the consumer exits, blocked ring writers cannot make progress.
                raise RuntimeError(f"Missing X5 hybrid decoder report. Check {output / 'sdk-output.log'}")
            for i, decoder in enumerate(workers):
                if decoder.wait(timeout=5) != 0:
                    raise RuntimeError(f"X5 software HEVC worker {i} failed")
        finally:
            for decoder in workers:
                if decoder.poll() is None:
                    decoder.kill()
                decoder.wait()
            if output.is_dir():
                for log in rings.glob("*.log"):
                    shutil.copyfile(log, output / f"hybrid-{log.name}")

    counts = [sum(span[1] for span in ranges) for ranges in track_ranges]
    for decoder in reports[0]["decoders"]:
        count = counts[decoder["track"]]
        if (decoder["input"] != boundaries[-1] or decoder["output"] != boundaries[-1] or
                decoder["cpu"] != count or decoder["native"] != boundaries[-1] - count or
                (decoder["upload"] or {}).get("count") != count or decoder["discarded"] > decoder["forwarded"] or
                (args.decode_ahead and (decoder["forwarded"] or decoder["discarded"]))):
            raise RuntimeError(f"Incomplete X5 hybrid decoder timeline: {decoder}")
        if args.hybrid_upload_ahead:
            queue = decoder["upload"].get("queue", {})
            if (queue.get("depth") != args.hybrid_upload_ahead or queue.get("pending") != 0 or
                    not 1 <= queue.get("peak", 0) <= min(count, args.hybrid_upload_ahead) or queue.get("waitNs", -1) < 0):
                raise RuntimeError(f"Invalid CPU upload queue on track {decoder['track']}: {queue}")
            print(f"CPU upload track {decoder['track']} queued up to {queue['peak']} frames, "
                  f"reader waited {queue['waitNs'] / 1e9:.3f} s")
    report = dict(seconds=time.monotonic() - started, trackRanges=track_ranges, workersPerTrack=lanes,
                  workerCpus=worker_cpus, **reports[0])
    if args.hybrid_windows:
        report.update(spacedWindows=args.hybrid_windows, advance=advance, owners=owners)
    if args.hybrid_secondary_interval is not None:
        report.update(owners=owners, primaryIntervals=intervals, secondaryInterval=args.hybrid_secondary_interval,
                      secondaryDelay=args.hybrid_secondary_delay, advance=advance)
    timings = worker_timings(output, plans, lanes)
    if timings:
        report["workerTimings"] = timings
        for worker in timings:
            print(f"CPU track {worker['track']} lane {worker['lane']} {worker['ringFormat']} "
                  f"active {worker['activeNs'] / 1e9:.3f} s "
                  f"(pack and publish {worker['packPublishNs'] / 1e9:.3f} s), "
                  f"ring full {worker['ringFullNs'] / 1e9:.3f} s")
    if track_ranges[0] == track_ranges[1]:
        report["ranges"] = track_ranges[0]
    (output / "hybrid-decode.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Decoded and uploaded {counts[0]} and {counts[1]} X5 frames on CPU for tracks 0 and 1")
    return captures


def verify_producer_waits(row, depth):
    """Each display callback can wait once, starting with output depth + 1."""
    stats = row.get("producer")
    if stats is None:
        if depth > 128:
            raise RuntimeError("Missing extended NVDEC queue report")
        return  # Legacy dispatch libraries only report the consumer.
    fields = ("depth", "waits", "fullNs", "startupFullNs")
    if (not isinstance(stats, dict) or any(type(stats.get(k)) is not int for k in fields) or
            stats["depth"] != depth or not 0 <= stats["waits"] <= max(0, row["frames"] - depth) or
            not 0 <= stats["startupFullNs"] <= stats["fullNs"] or
            (stats["waits"] and row["peak"] != depth) or (not stats["waits"] and stats["fullNs"])):
        raise RuntimeError(f"Invalid NVDEC producer queue statistics: {stats}")
    print(f"NVDEC producer {row['track']}/{row['index']} depth {depth}, full {stats['waits']} times "
          f"for {stats['fullNs'] / 1e9:.3f} s including {stats['startupFullNs'] / 1e9:.3f} s at startup")


def verify_copy_retirement(row):
    """Local non-direct outputs each need exactly one release after the copy."""
    stats = row.get("copies")
    count = row["frames"] - row["direct"] - row["peerCopies"]
    if (not isinstance(stats, dict) or
            any(type(stats.get(k)) is not int for k in ("retired", "waits", "retireNs")) or
            stats["retired"] != count or not 0 <= stats["waits"] <= count or
            stats["retireNs"] < 0 or (not count and stats["retireNs"])):
        raise RuntimeError(f"Invalid NVDEC copy retirement statistics: {stats}, expected {count}")
    print(f"NVDEC {row['track']}/{row['index']} retired {count} copies in "
          f"{stats['retireNs'] / 1e9:.6f} s with {stats['waits']} waits")


def verify_nvdec_lanes(args, captures, output):
    """Reconstruct expected ownership independently of the native producer."""
    reports = [row for row in captures if row["record"] == "nvdec-lane"]
    retired = json.loads((output / "nvdec-retired.json").read_text(encoding="utf-8")) if args.nvdec_mapped else []
    if args.nvdec_mapped and len(retired) != len(reports):
        raise RuntimeError(f"Missing NVDEC retirement reports: {retired}")
    if len(reports) != sum(map(len, args.nvdec_devices)):
        raise RuntimeError(f"Incomplete NVDEC lane reports: {reports}")
    spans = [[], []]
    if args.hybrid_decode:
        spans = json.loads((output / "hybrid-decode.json").read_text(encoding="utf-8"))["trackRanges"]
    for track, devices in enumerate(args.nvdec_devices):
        windows = [first for first in range(120, 12084, 120)
                   if not any(start <= first < start + count for start, count in spans[track])]
        for index, device in enumerate(devices):
            expected = sum(min(120, 12084 - first) for first in windows[index::len(devices)])
            rows = [row for row in reports if row["track"] == track and row["index"] == index]
            if (len(rows) != 1 or rows[0]["device"] != device or rows[0]["frames"] != expected or
                    not 1 <= rows[0]["peak"] <= args.decode_ahead or
                    rows[0]["peerCopies"] not in (0, expected) or
                    (device != rows[0]["destination"] and rows[0]["peerCopies"] != expected) or
                    not 0 <= rows[0]["direct"] <= expected - rows[0]["peerCopies"] or
                    not 0 <= rows[0]["direct"] - rows[0]["returned"] <= rows[0]["peakDirect"] or
                    (rows[0]["direct"] > 0) != (rows[0]["peakDirect"] > 0) or
                    not 0 <= rows[0]["peakDirect"] <= min(args.nvdec_mapped, rows[0]["direct"]) or
                    (args.nvdec_mapped and not rows[0]["peerCopies"] and not rows[0]["peakDirect"])):
                raise RuntimeError(f"Unexpected NVDEC coverage on track {track}, lane {index}: {rows}")
            verify_producer_waits(rows[0], args.decode_ahead)
            if args.nvdec_overlap_copy:
                verify_copy_retirement(rows[0])
            if args.nvdec_early:
                startup = rows[0].get("startup")
                if (not startup or not 1 <= startup["input"] < 120 or
                        not 0 <= startup["queued"] <= rows[0]["peak"] or
                        startup["leadNs"] <= 0):
                    raise RuntimeError(f"Invalid early NVDEC launch: {startup}")
                print(f"NVDEC track {track} lane {index} started after {startup['input']} packets, "
                      f"{startup['leadNs'] / 1e6:.2f} ms before GOP 1, {startup['queued']} frames ready")
            if args.nvdec_mapped:
                released = [row["returned"] for row in retired if row["track"] == track and row["index"] == index]
                if released != [rows[0]["direct"]]:
                    raise RuntimeError(f"Unreleased NVDEC frames at teardown: {rows[0]}, returned {released}")
                rows[0]["returnedAtShutdown"] = released[0]
            returned = rows[0].get("returnedAtShutdown", rows[0]["returned"])
            print(f"NVDEC track {track} lane {index} GPU {device} to {rows[0]['destination']}: "
                  f"{expected} frames, {rows[0]['peerCopies']} inter-context copies, "
                  f"{rows[0]['direct']} mapped (peak {rows[0]['peakDirect']}, {returned} returned), "
                  f"peak {rows[0]['peak']}, wait {rows[0]['waitNs'] / 1e9:.3f} s")
    (output / "nvdec-lanes.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
