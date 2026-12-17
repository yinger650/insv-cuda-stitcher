#!/usr/bin/env python3
"""Verify that two X5 exports supplied the same timestamped NV12 bytes to the encoder."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess

from verify_flow import require, video_pts
from x5_output import DEFAULT_SIZE, SOURCE_SIZE, verify_source_output


def read_frames(directory, size=DEFAULT_SIZE):
    width, height = size
    path = directory / "encoder-hashes.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    tracks = video_pts(directory / "stitched.mp4")
    require(len(tracks) == 1 and tracks[0][0] == Fraction(1, 60000), f"Unexpected output time base in {directory}")
    _, output_pts = tracks[0]
    require(len(rows) == len(output_pts) == 12085, f"Incomplete X5 export in {directory}")
    for ordinal, (row, pts) in enumerate(zip(rows, output_pts)):
        require(row["ordinal"] == ordinal and row["sendStatus"] == 0 and int(row["pts"]) == pts
                and row["hostFormat"] == "nv12" and row["nativeFormat"] == "cuda"
                and (row["width"], row["height"]) == size
                and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]),
                f"Invalid encoder frame {ordinal} in {directory}")
        prefix = directory / f"encoder-{ordinal}"
        plane_files = [prefix.with_name(f"{prefix.name}-plane-{i}.bin") for i in (0, 1)]
        if plane_files[0].exists():
            require([plane.stat().st_size for plane in plane_files] == [width * height, width * height // 2],
                    f"Incomplete raw NV12 fixture {prefix}")
            digest = hashlib.sha256()
            for plane in plane_files:
                digest.update(plane.read_bytes())
            require(digest.hexdigest() == row["sha256"], f"Raw NV12 digest mismatch at {prefix}")
    return rows


def verify_tail(reference, directory):
    """Timing runs use --encoder --range 12081 1, including the repeated last frame."""
    for expected in reference[-8:]:
        ordinal = expected["ordinal"]
        prefix = f"encoder-{ordinal}"
        row = json.loads((directory / f"{prefix}.json").read_text(encoding="utf-8"))
        fields = ("ordinal", "pts", "width", "height", "hostFormat", "nativeFormat", "sendStatus")
        require(all(row[key] == expected[key] for key in fields) and len(row["planes"]) == 2,
                f"Unexpected tail metadata at frame {ordinal}")
        digest = hashlib.sha256()
        for plane, height in enumerate((expected["height"], expected["height"] // 2)):
            name = f"{prefix}-plane-{plane}.bin"
            data = (directory / name).read_bytes()
            require(row["planes"][plane]["name"] == name and
                    len(data) == row["planes"][plane]["bytes"] == expected["width"] * height,
                    f"Invalid tail frame {ordinal}, plane {plane}")
            digest.update(data)
        require(digest.hexdigest() == expected["sha256"], f"NV12 tail mismatch at frame {ordinal}")
    return row


def verify_wavefront(last, required):
    launches = last.get("cudaWaveLaunches", 0)
    if required or launches:
        require(launches == last.get("cudaInversePairs") == 48344 and last.get("cudaInverseSplits") == 0,
                "Incomplete multi-warp inverse-search coverage")


def verify_mp4(reference, candidate):
    """Check the entire encoded result without reading back 300 GB of raw frames."""
    expected = [(Fraction(1, 60000), [i * 1001 for i in range(12085)])]
    for directory in (reference, candidate):
        require(video_pts(directory / "stitched.mp4") == expected, f"Incomplete MP4 timeline in {directory}")
    last = json.loads((candidate / "encoder-12084.json").read_text(encoding="utf-8"))
    require(last["sendStatus"] == 0 and last["ordinal"] == 12084 and int(last["pts"]) == 12084 * 1001
            and last["cudaRender"]["frames"] == 12084 and last["cudaRender"]["submitted"] == 12085,
            "Incomplete accelerated export")
    result = subprocess.run(["cmp", str(reference / "stitched.mp4"), str(candidate / "stitched.mp4")])
    require(result.returncode == 0, "MP4 comparison failed")
    print("All 12085 video timestamps verified. MP4 matches the reference byte for byte.")
    return last


def verify_nvenc_tuning(directory, requested):
    session = json.loads((directory / "native-nvenc.json").read_text(encoding="utf-8"))
    require(isinstance(session, dict) and session.get("record") == "native-nvenc"
            and session.get("submitted") == session.get("packets") == 12085
            and session.get("closed") == 1 and session.get("bytes") == 2003838604
            and session.get("tuning") == requested, f"Expected a complete native NVENC {requested} session")
    print(f"Native NVENC tuning {requested} verified for all 12085 packets")


def verify_step_graph(stats, calls, required=False):
    """The two workers each warm up eight times and instantiate on their ninth call."""
    if stats is None and not required:
        return
    launches = max(0, calls - 16)
    graphs = 2 if launches else 0
    expected = dict(graphs=graphs, launches=launches, changes=2 * (launches - graphs))
    require(calls % 2 == 0 and stats == expected,
            f"Unexpected FDS step graph coverage {stats}, expected {expected}")
    print(f"FDS step graphs {graphs}, launches {launches}, search updates {expected['changes']}")


def verify_upload_queues(directory, depth, staged, secondary_interval=None, windows=None, secondary_delay=None):
    """Cross-check queued submissions against complete source GOPs on each lens."""
    report = json.loads((directory / "hybrid-decode.json").read_text(encoding="utf-8"))
    require(report["record"] == "hybrid-decode" and len(report["trackRanges"]) == 2 and
            sorted(row["track"] for row in report["decoders"]) == [0, 1], "Missing hybrid decoder tracks")
    independent = "secondaryInterval" in report
    delay = report.get("secondaryDelay", 0)
    require(type(delay) is int and 0 <= delay and (independent or "secondaryDelay" not in report)
            and (secondary_delay is None or (independent and delay == secondary_delay)),
            "Incorrect secondary software decoder delay")
    if windows is not None or "spacedWindows" in report:
        require(not independent and "spacedWindows" in report, "Missing or conflicting CPU window schedule")
        first, count = report["spacedWindows"]
        shift, lanes = report["advance"], report["workersPerTrack"]
        require(0 <= shift < first < 100 and 2 <= count <= 101 - first and lanes in (1, 2)
                and (windows is None or [first, count, shift] == list(windows)),
                "Incorrect CPU window schedule")
        require(report.get("owners") == [[i % lanes for i in range(count)]] * 2 and
                len(report.get("workerTimings", [])) == 2 * lanes, "Missing CPU window owners or timings")
        for track in range(2):
            expected = []
            for i in range(count):
                # Independently interpolate the two endpoints, rounding ties up.
                start, rem = divmod((count - 1 - i) * first + i * 100, count - 1)
                gop = start + (2 * rem >= count - 1) - track * shift
                expected.append([120 * gop, min(120, 12084 - 120 * gop)])
            require(report["trackRanges"][track] == expected, f"Incorrect CPU windows on track {track}")
        print(f"Verified {count} software GOPs per track from GOP {first}, second lens advanced by {shift}")
    if secondary_interval is not None:
        require(report.get("secondaryInterval") == secondary_interval,
                "Missing or incorrect secondary software decoder interval")
    if independent:
        require(report["workersPerTrack"] == 2 and len(report["primaryIntervals"]) == 2 and
                len(report["owners"]) == 2 and len(report["workerTimings"]) == 4,
                "Incomplete independent software decoder plan")
        for track, interval in enumerate(report["primaryIntervals"]):
            shift = report["advance"] if track else 0
            second = report["secondaryInterval"]
            require(min(interval, second) >= 2 and 0 <= shift < min(interval, second) and delay < second,
                    "Invalid software decoder intervals")
            # Reconstruct assignment from absolute GOP ordinals, independently of the producer.
            expected, owners = [], []
            for gop in range(1, 101):
                secondary_position = gop + shift - delay
                if (gop + shift) % interval and (secondary_position < second or secondary_position % second):
                    continue
                expected.append([120 * gop, 84 if gop == 100 else 120])
                owners.append(0 if (gop + shift) % interval == 0 else 1)
            require(expected == report["trackRanges"][track] and owners == report["owners"][track],
                    f"Incorrect software GOP assignment on track {track}")
    if "workerTimings" in report:
        lanes = report["workersPerTrack"]
        require(lanes in (1, 2) and sorted((w["track"], w["lane"]) for w in report["workerTimings"]) ==
                [(t, i) for t in range(2) for i in range(lanes)], "Missing software decoder workers")
        for worker in report["workerTimings"]:
            actual = [[w["first"], w["count"]] for w in worker["windows"]]
            track, lane = worker["track"], worker["lane"]
            spans = report["trackRanges"][track]
            assigned = ([span for span, owner in zip(spans, report["owners"][track]) if owner == lane]
                        if independent else spans[lane::lanes])
            require(actual and actual == assigned,
                    "Software decoder windows disagree with the upload plan")
    for row in report["decoders"]:
        track = row["track"]
        previous, total = 120, 0
        for start, count in report["trackRanges"][track]:
            end = start + count
            require(previous <= start < end <= 12084 and start % 120 == 0 and (end == 12084 or end % 120 == 0),
                    f"Invalid software GOP range on track {track}")
            previous, total = end, total + count
        upload = row["upload"]
        require(row["input"] == row["output"] == 12084 and
                upload["count"] == row["cpu"] == total > 0 and row["native"] == 12084 - total,
                f"Unexpected software frame count on track {track}")
        if staged:
            require(upload["registered"] == 0 and upload["copyHostNs"] > 0,
                    f"Missing staged uploads on track {track}")
        if depth:
            queue = upload.get("queue") or {}
            require(queue.get("depth") == depth and 1 <= queue.get("peak", 0) <= min(depth, total)
                    and queue.get("pending") == 0 and queue.get("waitNs", -1) >= 0,
                    f"Incomplete CUDA upload queue on track {track}")
            print(f"Track {track} delivered {total} software frames through a {depth}-frame CUDA queue")


def verify_sphere(directory, last):
    """Check live X5 map coverage and account for the extra coordinate prefix."""
    path = directory / "line-sphere.json"
    compact = last.get("cudaCompactFlowTransfers") or {}
    if not path.exists() and not compact.get("downloads"):
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    n = 12084
    require(isinstance(report, dict) and isinstance(report.get("verify"), bool)
            and report.get("record") == "line-sphere" and report.get("left") == report.get("right") == n,
            "Incomplete CUDA line-to-sphere maps")
    full = n if report["verify"] else len(range(0, n, 30))
    require(last.get("cudaFlowTransfers") == {"uploads": n, "downloads": n}
            and compact.get("downloads") == n - full and 0 <= compact.get("uploads", -1) < n,
            "Inconsistent line-to-sphere transfer counters")
    luma_and_coords = 2 * (60 * 1080 + 5060 * 8)
    flow_bytes = 2 * 60 * 8 * (1080 * full + 10 * (n - full))
    mode = "verified against SDK" if report["verify"] else "applied"
    return (f"{2*n} CUDA line-to-sphere maps {mode}, {n-full} compact downloads, "
            f"{n * luma_and_coords + flow_bytes} flow bridge bytes downloaded")


def verify_encoder_dispatch(directory):
    worker = json.loads((directory / "encoder-hash-worker.json").read_text(encoding="utf-8"))
    require(worker.get("record") == "encoder-hash-worker" and worker.get("nativeDispatch") is True and
            worker.get("count") == worker.get("waits") == 12085 and 1 <= worker["peak"] <= 4 and
            worker["waitNs"] >= 0 and worker["hashNs"] > 0,
            "Incomplete native delivery and NV12 readback coverage")
    print("Native SDK encoder dispatch and 12085 asynchronous readbacks verified")


def verify_flowstate(reference, candidate, mapper):
    for directory in (reference, candidate):
        log = (directory / "sdk.log").read_text(encoding="utf-8", errors="replace")
        require("input Gyro Data count: 204456," in log and "set stab type: kStill" in log
                and "gyrolib quat size: 12084" in log and "flowstate ON" in log
                and re.search(r"PlaneStitchingRenderModelImpl[^\n]*set stabilizer: 0x[1-9a-fA-F]", log),
                f"Expected X5 gyro stabilization, kStill and 12084 poses in {directory}")
        if "Use exposure time Wrong!" in log:
            print(f"SDK warned about exposure timing in {directory}")
    state = json.loads((candidate / "flowstate.json").read_text(encoding="utf-8"))
    require(state["record"] == "flowstate" and state["mapper"] == mapper and state["frames"] == 12084
            and 0 < state["changes"] < state["frames"], "Missing per-frame FlowState rotations")
    if mapper != "sdk":
        require(state["maps"] == 2 * state["frames"] and
                state["compared"] == (state["maps"] if mapper == "verify" else 0),
                "Incomplete FlowState map coverage")
    print(f"FlowState kStill verified on both exports, {state['changes']} rotation changes, {mapper} mapper")


def verify_map_deltas(directory, last, required):
    path = directory / "map-deltas.json"
    if not required and not path.exists():
        return
    render = last.get("cudaRender") or {}
    require(render.get("hostMapFrames") == render.get("asyncFrames") == 12084
            and render.get("hostMapUploads") == 24168, "Missing asynchronous host maps for delta uploads")
    report = json.loads(path.read_text(encoding="utf-8"))
    keys = ("full", "partial", "unchanged", "chunks", "uploadBytes", "originalBytes")
    require(isinstance(report, dict) and report.get("record") == "map-deltas"
            and all(type(report.get(key)) is int and report[key] >= 0 for key in keys),
            "Invalid stitch map delta counters")
    full, partial, unchanged, chunks, actual, original = (report[k] for k in keys)
    size = 200 * 100 * (16 + 4)
    require(full > 0 and full + partial + unchanged == 12084
            and partial <= chunks <= partial * ((size - 1) // 132)
            and actual == full * size + chunks * 132 and original == 12084 * size
            and (not required or (partial > 0 and actual < original)),
            "Inconsistent stitch map delta coverage or upload byte count")
    print(f"Stitch map updates used {actual} of {original} bytes including indices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--source-quality", action="store_true",
                        help="Check 5760x2880 HEVC output and combined input video bitrate")
    parser.add_argument("--mp4-only", action="store_true",
                        help="Compare the full MP4 and timeline without a raw NV12 digest manifest")
    parser.add_argument("--require-flowstate", choices=("sdk", "cuda", "verify"),
                        help="Check X5 gyro data, stabilization mode, live rotations and lens map coverage")
    parser.add_argument("--require-map-deltas", action="store_true",
                        help="Require partial CUDA map updates and verify upload byte counts")
    parser.add_argument("--require-encoder-dispatch", action="store_true",
                        help="Require native SDK frame delivery with a full asynchronous hash run")
    parser.add_argument("--require-wavefront", action="store_true",
                        help="Require multi-warp submissions for all 48,344 X5 search pairs")
    parser.add_argument("--require-step-graph", action="store_true",
                        help="Require both CUDA graphs and every steady FDS step")
    parser.add_argument("--require-nvenc-tuning", choices=("hq", "ll", "ull"),
                        help="Check the completed native H.264 session and tuning mode")
    parser.add_argument("--require-upload-ahead", type=int, metavar="N",
                        help="Verify both CPU upload queues at the requested depth")
    parser.add_argument("--require-staged-upload", action="store_true",
                        help="Require CPU frames to pass through pinned staging buffers")
    parser.add_argument("--require-secondary-interval", type=int, metavar="N",
                        help="Check independent software worker assignments and the secondary GOP interval")
    parser.add_argument("--require-secondary-delay", type=int, metavar="GOPS",
                        help="Verify the delay applied to each secondary worker's windows")
    parser.add_argument("--require-hybrid-windows", type=int, nargs=3, metavar=("FIRST", "COUNT", "ADVANCE"),
                        help="Verify exact CPU GOP ranges and the second track's advance")
    parser.add_argument("--tail-only", action="store_true",
                        help="Compare only the eight raw inputs of a --range 12081 1 timing capture")
    args = parser.parse_args()
    if args.mp4_only and (args.tail_only or args.require_encoder_dispatch):
        parser.error("--mp4-only requires a regular timing capture without --tail-only or encoder dispatch")
    if args.require_encoder_dispatch and args.tail_only:
        parser.error("--require-encoder-dispatch requires a full encoder hash manifest")
    if args.require_upload_ahead is not None and not 1 <= args.require_upload_ahead <= 120:
        parser.error("--require-upload-ahead accepts 1 to 120 frames")
    if args.require_secondary_interval is not None and args.require_secondary_interval < 2:
        parser.error("--require-secondary-interval accepts intervals of at least 2 GOPs")
    try:
        if args.require_flowstate:
            verify_flowstate(args.reference, args.candidate, args.require_flowstate)
        if args.require_encoder_dispatch:
            verify_encoder_dispatch(args.candidate)
        if args.require_nvenc_tuning:
            verify_nvenc_tuning(args.candidate, args.require_nvenc_tuning)
        if (args.require_upload_ahead or args.require_staged_upload or args.require_secondary_interval
                or args.require_hybrid_windows or args.require_secondary_delay is not None):
            verify_upload_queues(args.candidate, args.require_upload_ahead, args.require_staged_upload,
                                 args.require_secondary_interval, args.require_hybrid_windows, args.require_secondary_delay)
        size = SOURCE_SIZE if args.source_quality else DEFAULT_SIZE
        if args.source_quality:
            from capture_merge_uv import SAMPLE_SOURCE
            for directory in (args.reference, args.candidate):
                verify_source_output(directory, SAMPLE_SOURCE)
        if args.mp4_only:
            last = verify_mp4(args.reference, args.candidate)
            verify_map_deltas(args.candidate, last, args.require_map_deltas)
            verify_wavefront(last, args.require_wavefront)
            verify_step_graph(last.get("cudaStepGraph"), 24172, args.require_step_graph)
            return 0
        reference = read_frames(args.reference, size)
        require(all(not ({"cudaMedianCalls", "cudaInversePairs", "cudaRender", "cudaFlowTransfers", "cudaStepGraph"} & row.keys())
                    for row in reference),
                "Reference must use the original SDK paths")
        if args.tail_only:
            last = verify_tail(reference, args.candidate)
            verify_map_deltas(args.candidate, last, args.require_map_deltas)
            verify_wavefront(last, args.require_wavefront)
            verify_step_graph(last.get("cudaStepGraph"), 24172, args.require_step_graph)
            print("Timing capture only. Last 8 encoder inputs match reference PTS and NV12 SHA-256.")
            return 0
        candidate = read_frames(args.candidate, size)
        verify_map_deltas(args.candidate, candidate[-1], args.require_map_deltas)
        verify_wavefront(candidate[-1], args.require_wavefront)
        verify_step_graph(candidate[-1].get("cudaStepGraph"), 24172, args.require_step_graph)
        calls = []
        pairs = []
        if "cudaMedianCalls" in candidate[-1]:
            calls = [row["cudaMedianCalls"] for row in candidate]
            require(calls == sorted(calls) and calls[-1] == 24172, "Candidate did not use CUDA for all median calls")
        if "cudaInversePairs" in candidate[-1]:
            pairs = [row["cudaInversePairs"] for row in candidate]
            require(pairs == sorted(pairs) and pairs[-1] == 48344
                    and all(row["cudaInverseSplits"] == 0 for row in candidate),
                    "Unexpected paired inverse-search coverage")
        rendered = candidate[-1].get("cudaRender")
        native = args.candidate / "native-nvenc.json"
        input_waits = 0
        if native.exists():
            session = json.loads(native.read_text(encoding="utf-8"))
            require(isinstance(session, dict) and session.get("record") == "native-nvenc"
                    and session["submitted"] == session["packets"] == len(candidate)
                    and session["closed"] == 1 and session["bytes"] > 0,
                    "Incomplete native encoder session")
            input_waits = session.get("inputWaits", 0)
            require(input_waits == 0 or (input_waits == len(candidate) and rendered
                    and rendered.get("asyncFrames") == 12084 and rendered.get("directEncoderFrames") == 12085),
                    "Incomplete NVENC stream dependencies")
        if rendered:
            require(rendered["frames"] == 12084 and rendered["submitted"] == 12085
                    and all(row["cudaRender"]["submitted"] == i + 1 for i, row in enumerate(candidate)),
                    "Incomplete live CUDA rendering coverage")
            if "decoderFrames" in rendered:
                require(all(row["cudaRender"]["decoderFrames"] == row["cudaRender"]["frames"]
                            for row in candidate), "Incomplete direct decoder-input coverage")
            if "skippedUploads" in rendered:
                require(rendered["skippedUploads"] == 2 * 12084, "Incomplete decoder-upload bypass")
            if "hostMapFrames" in rendered:
                require(rendered["hostMapUploads"] == 2 * 12084 and all(
                    row["cudaRender"]["hostMapFrames"] == row["cudaRender"]["frames"] for row in candidate),
                    "Incomplete direct stitch-map upload coverage")
            if "skippedIntermediateUploads" in rendered:
                require(rendered["skippedIntermediateUploads"] == 12085, "Incomplete intermediate-upload bypass")
            if "footprintFrames" in rendered:
                require(all(row["cudaRender"]["footprintFrames"] == row["cudaRender"]["frames"]
                            for row in candidate), "Incomplete precomputed-footprint rendering")
            if "directEncoderFrames" in rendered:
                require(all(row["cudaRender"]["directEncoderFrames"] == ordinal + 1
                            for ordinal, row in enumerate(candidate)), "Incomplete zero-copy encoder handoff")
            if "asyncFrames" in rendered:
                require(all(row["cudaRender"]["asyncFrames"] == min(ordinal + 1, 12084)
                            for ordinal, row in enumerate(candidate)), "Incomplete asynchronous render handoff")
            if "seamLumaRemaps" in rendered:
                require(rendered["seamLumaRemaps"] == 2 * 12084
                        and rendered["skippedSeamLumaCopies"] in (0, 2 * 12084),
                        "Incomplete CUDA seam luma coverage")
            if "seamPairDownloads" in rendered:
                require(rendered["seamPairDownloads"] == rendered["seamLumaDownloads"] == 12084,
                        "Incomplete paired seam luma downloads")
            if "seamDecodeEventWaits" in rendered:
                require(rendered["seamDecodeEventWaits"] == 2 * 12084,
                        "Incomplete decoder event coverage for the seam sampler")
        transfers = candidate[-1].get("cudaFlowTransfers")
        sphere_summary = verify_sphere(args.candidate, candidate[-1])
        compact = candidate[-1].get("cudaCompactFlowTransfers") or {}
        mapped = compact.get("mappedUploads", 0)
        if mapped:
            require(transfers and mapped == compact["uploads"] and 0 < mapped < 12084,
                    "Inconsistent mapped optical-flow upload count")
        if transfers:
            require(transfers == {"uploads": 12084, "downloads": 12084}, "Incomplete CUDA optical-flow batching")
        require(calls or pairs or rendered or transfers, "Candidate has no CUDA replacement coverage")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    mismatches = [a["ordinal"] for a, b in zip(reference, candidate)
                  if (a["pts"], a["sha256"]) != (b["pts"], b["sha256"])]
    if mismatches:
        first = mismatches[0]
        print(f"{len(mismatches)} of {len(reference)} frames differ; first at ordinal {first}")
        for label, row in (("SDK", reference[first]), ("CUDA", candidate[first])):
            print(f"{label} PTS {row['pts']}, NV12 SHA-256 {row['sha256']}")
        return 1
    ordered = hashlib.sha256()
    for row in reference:
        ordered.update(int(row["pts"]).to_bytes(8, "little", signed=True))
        ordered.update(bytes.fromhex(row["sha256"]))
    print(f"All {len(reference)} encoder frames match PTS and NV12 SHA-256")
    if calls:
        print(f"{calls[-1]} CUDA median calls")
    if pairs:
        print(f"{pairs[-1]} fused inverse-search pairs")
        if candidate[-1].get("cudaWaveLaunches"):
            print(f"{pairs[-1]} multi-warp inverse-search launches")
    if transfers:
        print(f"{transfers['uploads']} packed optical-flow uploads and {transfers['downloads']} packed downloads")
    if sphere_summary:
        print(sphere_summary)
    if mapped:
        print(f"{mapped} compact uploads read directly from mapped host memory")
    if rendered:
        print(f"{rendered['frames']} live CUDA renders, {rendered['submitted']} encoder submissions")
        if "decoderFrames" in rendered:
            print(f"{rendered['decoderFrames']} live renders sampled CUDA decoder surfaces")
        if "skippedUploads" in rendered:
            print(f"{rendered['skippedUploads']} original decoder texture uploads bypassed")
        if "hostMapUploads" in rendered:
            print(f"{rendered['hostMapUploads']} SDK host map inputs captured for CUDA rendering")
        if "skippedIntermediateUploads" in rendered:
            print(f"{rendered['skippedIntermediateUploads']} original intermediate texture uploads bypassed")
        if "footprintFrames" in rendered:
            print(f"{rendered['footprintFrames']} live renders used precomputed footprints")
        if "directEncoderFrames" in rendered:
            print(f"{rendered['directEncoderFrames']} encoder frames referenced CUDA render buffers directly")
        if input_waits:
            print(f"{input_waits} NVENC input stream waits on {rendered['asyncFrames']} CUDA draws")
        elif "asyncFrames" in rendered:
            print(f"{rendered['asyncFrames']} render completion events waited at encoder submission")
        if "seamLumaRemaps" in rendered:
            print(f"{rendered['seamLumaRemaps']} CUDA seam luma remaps, "
                  f"{rendered['skippedSeamLumaCopies']} full luma copies bypassed")
        if "seamPairDownloads" in rendered:
            print(f"{rendered['seamPairDownloads']} paired CUDA seam luma downloads")
        if "seamDecodeEventWaits" in rendered:
            print(f"{rendered['seamDecodeEventWaits']} seam waits on decoded frame events")
    print(f"Ordered PTS and NV12 digest manifest SHA-256 {ordered.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
