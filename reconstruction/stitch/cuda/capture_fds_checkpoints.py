#!/usr/bin/env python3
"""Produce sparse X5 FDS checkpoints without rendering or encoding output video."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from capture_merge_uv import (SAMPLE_SOURCE, SDK_LIBRARY, discard_unused_video_track_script,
                              run_capture, verify_discarded_video_tracks)
from capture_stitch_draw import cuda_render_script, stitch_draw_hooks
from capture_stitch_history import FDS_CHECKPOINT_ROLES, FDS_GOP_VERSION, fds_checkpoint_publisher, write_fds_manifest
from compare_encoder_hashes import verify_step_graph
from replay_stitch_shards import plan_shards, source_boundaries


def seam_producer_commands(args, source, boundaries, count, directory, tape):
    producer, left_map, right_map = (str(path.resolve(strict=True)) for path in args.stream_seam_luma)
    map_options = ["--overlap-map"] if args.seam_overlap_map else []
    devices = args.seam_producer_device or [os.environ.get("X5_CAPTURE_GPU")]
    if len(devices) == 1:
        pipes = [str(directory / f"{side}.fifo") for side in ("left", "right")]
        for path in pipes:
            os.mkfifo(path, 0o600)
        tape["pipes"] = pipes
        command = [producer, str(source), "seam-pipes", "0", str(count), left_map, right_map, *pipes]
        if args.seam_buffer_bytes:
            command.append(str(args.seam_buffer_bytes))
        return [(command + map_options, devices[0], directory / "producer.log")]

    devices_per_range = 2 if args.seam_split_lenses else 1
    ranges = plan_shards([frame for frame in boundaries if frame < count] + [count], len(devices) // devices_per_range)
    # Layout matches SeamFrameSlot in seam_luma_chunk.hpp.
    slot_bytes = 24 + 2 * 60 * 1080
    space = os.statvfs(directory)
    if space.f_bavail * space.f_frsize < count * slot_bytes:
        raise OSError(f"Seam chunk staging needs {count * slot_bytes:,} bytes in {directory.parent}")
    tape["chunks"] = []
    commands = []
    for index, (first, length) in enumerate(ranges):
        path = directory / f"seam-{first:05d}.bin"
        with path.open("xb") as file:
            file.truncate(length * slot_bytes)
        tape["chunks"].append({"path": str(path), "count": length})
        command = [producer, str(source), "seam-chunk", str(first), str(length), left_map, right_map, str(path)]
        if args.seam_split_lenses:
            for offset, lens in enumerate(("left", "right")):
                device = devices[2 * index + offset]
                commands.append((command + map_options + [f"--{lens}-only"], device,
                                 directory / f"producer-{first:05d}-{lens}.log"))
        else:
            commands.append((command + map_options, devices[index], directory / f"producer-{first:05d}.log"))
    return commands


def capture_with_stream(args, source, boundaries, count, script, seam_code, tape, publish):
    multiple = len(args.seam_producer_device or []) > 1
    staging = (args.seam_staging_dir or "/dev/shm") if multiple else None
    with TemporaryDirectory(prefix="x5-seam-stream-", dir=staging) as directory:
        commands = seam_producer_commands(args, source, boundaries, count, Path(directory).resolve(), tape)
        script += seam_code.replace("CHECKPOINT_SEAM_LUMA_CONFIG", json.dumps(tape))
        processes = []

        def check_producers():
            for process, log in processes:
                if process.poll():
                    raise RuntimeError(f"NVDEC seam producer exited with status {process.returncode}\n"
                                       + log.read_text(encoding="utf-8", errors="replace"))

        try:
            for command, gpu, log in commands:
                environment = dict(os.environ)
                if gpu is not None:
                    environment["CUDA_VISIBLE_DEVICES"] = gpu
                with log.open("wb") as output:
                    process = subprocess.Popen(command, env=environment, stdout=output, stderr=subprocess.STDOUT)
                processes.append((process, log))
            records = run_capture(args.output, script, video=True, cancellable=True,
                                  on_record=publish, check_running=check_producers)
            for process, _ in processes:
                process.wait(timeout=5)
            check_producers()
        finally:
            for process, _ in processes:
                if process.poll() is None:
                    process.terminate()
            for process, _ in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        report = "".join(log.read_text(encoding="utf-8") for _, log in processes)
        (args.output / "seam-producer.log").write_text(report, encoding="utf-8")
        print(report, end="")
        return records


def load_resume_checkpoint(directory, frame):
    summary = directory / "fds-checkpoints.json"
    if not summary.is_file():
        summary = directory / f"fds-checkpoints-{frame}.json"
    manifest = json.loads(summary.read_text(encoding="utf-8"))
    if manifest["version"] != FDS_GOP_VERSION or frame not in manifest["frames"]:
        raise ValueError("Expected a v4 checkpoint at the selected GOP")
    files = {}
    for role in FDS_CHECKPOINT_ROLES:
        name = f"fds-{frame * 1001}-{role}.bin"
        entry = manifest["files"][name]
        size = {"initial-flow": 9600, "motion": 194400, "-10": 303000, "10": 303000}[role]
        path = directory / name
        if (entry["file"] != name or entry["sourcePts"] != frame * 1001 or entry["bytes"] != size or
                path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
            raise ValueError(f"Corrupt FDS checkpoint {name}")
        files[name] = entry
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New checkpoint archive directory")
    parser.add_argument("--cuda-library", type=Path, required=True, help="CUDA stitch bridge library")
    parser.add_argument("--cuda-median-library", type=Path, required=True)
    parser.add_argument("--cuda-flow-transfer-library", type=Path, required=True)
    parser.add_argument("--cuda-inverse-pair", type=Path, nargs=2, metavar=("LIBRARY", "CUBIN"),
                        help="Use the validated CUDA forward/backward search pair")
    parser.add_argument("--cuda-weight-rows-library", type=Path, help="Propagate pyramid row masks on CUDA")
    parser.add_argument("--async-checkpoint-writer", type=Path, metavar="LIBRARY",
                        help="Write checkpoint files and compute their SHA-256 digests in the background")
    parser.add_argument("--publish-checkpoints", action="store_true",
                        help="Publish an individual manifest immediately after each checkpoint is ready")
    parser.add_argument("--cuda-seam-prefetch", action="store_true",
                        help="Overlap seam sampling with decoded frame delivery")
    parser.add_argument("--discard-unused-video-track", action="store_true",
                        help="Have each X5 reader demux only its selected lens and audio")
    parser.add_argument("--frames", nargs="+", type=int, help="Zero-based frames, defaulting to all later GOPs")
    parser.add_argument("--resume-fds-checkpoint", nargs=2, metavar=("DIRECTORY", "FRAME"),
                        help="Restore a v4 GOP in a saved luma replay and generate subsequent GOP checkpoints")
    seam_luma = parser.add_mutually_exclusive_group()
    seam_luma.add_argument("--capture-seam-luma", action="store_true", help="Also save both seam strips per source frame")
    seam_luma.add_argument("--replay-seam-luma", type=Path, help="Use a saved seam-luma.bin from the same source")
    seam_luma.add_argument("--stream-seam-luma", type=Path, nargs=3, metavar=("NVDEC_PROBE", "LEFT_MAP", "RIGHT_MAP"),
                           help="Produce and consume seam luma concurrently from the same X5 source")
    seam_luma.add_argument("--seam-luma-only", nargs=2, type=int, metavar=("FIRST", "COUNT"),
                           help="Capture only the seam strips in a GOP-aligned source range")
    parser.add_argument("--seam-replay-library", type=Path, help="Native library required for replay")
    parser.add_argument("--seam-producer-device", action="append", metavar="GPU_UUID",
                        help="NVDEC GPU for streamed seam luma. Repeat to split into independent GOP windows")
    parser.add_argument("--seam-staging-dir", type=Path, help="Temporary backing directory for multiple seam producers")
    parser.add_argument("--seam-buffer-bytes", type=int, help="Requested capacity of each seam FIFO")
    parser.add_argument("--seam-overlap-map", action="store_true",
                        help="Allow NVDEC packet submission to overlap frame mapping and CUDA seam sampling")
    parser.add_argument("--seam-split-lenses", action="store_true",
                        help="Assign each GOP window to a pair of NVDEC devices in left, right order")
    parser.add_argument("--reuse-discarded-maps", action="store_true",
                        help="Reuse the bootstrap maps for outputs discarded during seam-luma replay")
    parser.add_argument("--skip-line-sphere-maps", action="store_true",
                        help="Skip the CPU line-to-sphere mapping tasks for discarded replay outputs")
    parser.add_argument("--resident-flow", action="store_true",
                        help="Keep dense flows on CUDA between replay checkpoints and SDK classification frames")
    parser.add_argument("--compact-flow", nargs="?", const="bands", choices=("bands", "gop"),
                        help="Reconstruct dense flow on CUDA (bands), optionally omit transient GOP state (gop)")
    parser.add_argument("--cache-belt-mask", action="store_true",
                        help="Reuse unchanged SDK belt masks for identical replay geometry")
    parser.add_argument("--seam-intensity-workers", type=int, default=0,
                        help="Prepare seam-luma intensity matching in parallel during checkpoint replay")
    args = parser.parse_args()
    replay = bool(args.replay_seam_luma or args.stream_seam_luma)
    if replay != bool(args.seam_replay_library):
        parser.error("File or streamed seam replay requires --seam-replay-library")
    if args.seam_producer_device and not args.stream_seam_luma:
        parser.error("--seam-producer-device requires --stream-seam-luma")
    if args.seam_overlap_map and not args.stream_seam_luma:
        parser.error("--seam-overlap-map requires --stream-seam-luma")
    producer_count = len(args.seam_producer_device or [])
    if args.seam_split_lenses and (not args.stream_seam_luma or producer_count < 2 or producer_count % 2):
        parser.error("--seam-split-lenses requires --stream-seam-luma and pairs of --seam-producer-device")
    multiple_producers = producer_count > 1
    if args.seam_staging_dir and not multiple_producers:
        parser.error("--seam-staging-dir requires multiple seam producers")
    if args.seam_buffer_bytes is not None and (not args.stream_seam_luma or multiple_producers or args.seam_buffer_bytes < 1):
        parser.error("--seam-buffer-bytes requires a single streamed seam producer and a positive capacity")
    if args.reuse_discarded_maps and not replay:
        parser.error("--reuse-discarded-maps requires seam replay")
    if args.skip_line_sphere_maps and not args.reuse_discarded_maps:
        parser.error("--skip-line-sphere-maps requires --reuse-discarded-maps")
    if args.resident_flow and not args.skip_line_sphere_maps:
        parser.error("--resident-flow requires --skip-line-sphere-maps")
    if args.compact_flow and not args.resident_flow:
        parser.error("--compact-flow requires --resident-flow")
    if args.cache_belt_mask and not replay:
        parser.error("--cache-belt-mask requires seam replay")
    if args.seam_intensity_workers < 0 or (args.seam_intensity_workers and not replay):
        parser.error("--seam-intensity-workers requires a nonnegative worker count and seam replay")
    if args.cuda_seam_prefetch and replay:
        parser.error("--cuda-seam-prefetch requires live decoding")
    if args.discard_unused_video_track and replay:
        parser.error("--discard-unused-video-track requires live decoding")
    if args.seam_luma_only and args.frames:
        parser.error("--frames selects checkpoints and cannot be used with --seam-luma-only")
    if args.seam_luma_only and args.cuda_inverse_pair:
        parser.error("--cuda-inverse-pair requires a checkpoint run that executes optical flow")
    if args.async_checkpoint_writer and args.seam_luma_only:
        parser.error("--async-checkpoint-writer requires checkpoint capture")
    if args.publish_checkpoints and (args.seam_luma_only or args.async_checkpoint_writer):
        parser.error("--publish-checkpoints requires foreground checkpoint writes")

    source = Path(__file__).resolve().parent
    sdk = SDK_LIBRARY
    with sdk.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != (
                "e3d3702e14a94e46407571b35428efe6b49338d37209dd60a985f240ba3bf871"):
            parser.error("SDK build differs from the checkpoint producer's verified binary")
    sample = SAMPLE_SOURCE
    boundaries = source_boundaries(sample)
    resume = start = 0
    if args.resume_fds_checkpoint:
        if not args.replay_seam_luma or args.compact_flow != "gop":
            parser.error("--resume-fds-checkpoint requires --replay-seam-luma and --compact-flow gop")
        directory, index = args.resume_fds_checkpoint
        try:
            resume = int(index)
            if resume not in boundaries[1:-1] or resume % 120:
                raise ValueError("Resume requires a later X5 GOP boundary")
            resume_dir = Path(directory).resolve(strict=True)
            resume_files = load_resume_checkpoint(resume_dir, resume)
        except (KeyError, OSError, ValueError, TypeError) as error:
            parser.error(f"Invalid resume checkpoint: {error}")
        # Run one classification interval to allocate SDK history and align its local counter.
        start = resume - 30
    frames = sorted(args.frames if args.frames is not None else [f for f in boundaries[1:-1] if f > resume])
    if resume and (not frames or frames[0] <= resume):
        parser.error("Select output checkpoints strictly after the resume point")
    if args.compact_flow == "gop" and not set(frames).issubset(boundaries[1:-1]):
        parser.error("--compact-flow gop requires later X5 GOP boundaries")
    if args.seam_luma_only:
        first, count = args.seam_luma_only
        if first not in boundaries[:-1] or count < 1 or first + count > boundaries[-1]:
            parser.error("Select a shared GOP start and positive count inside the source sample")
        frames = []
    elif not frames or frames[0] <= 0 or frames[-1] >= boundaries[-1] or len(frames) != len(set(frames)):
        parser.error("Select unique source frames after startup and before the end of the sample")
    elif replay and frames[0] == 1:
        parser.error("The replay FDS pyramids are incomplete at frame 1. Select frame 2 or later")
    else:
        first, count = 0, frames[-1] + 1 - start
    strip_bytes = 60 * 1080
    replay_luma = None
    replay_library = str(args.seam_replay_library.resolve(strict=True)) if replay else None
    if args.replay_seam_luma:
        replay_luma = args.replay_seam_luma.resolve(strict=True)
        pairs, remainder = divmod(replay_luma.stat().st_size, 2 * strip_bytes)
        if (not replay_luma.is_file() or remainder or pairs < start + count or
                pairs > (boundaries[-1] if resume else count)):
            parser.error("Luma archive size must match two 60×1080 byte strips per source frame")

    def read(name):
        return (source / name).read_text(encoding="utf-8")

    script = stitch_draw_hooks()
    cut = read("capture_stitch_history.js").split("const historySources", maxsplit=1)[0]
    clip_frames = 1 if replay else count
    script += cut.replace("FIRST_SOURCE_FRAME", str(first)).replace("SOURCE_FRAME_COUNT", str(clip_frames))
    if args.discard_unused_video_track:
        script += discard_unused_video_track_script()
    median = args.cuda_median_library.resolve(strict=True)
    flow = args.cuda_flow_transfer_library.resolve(strict=True)
    script += read("install_sdk_median.js").replace("CUDA_MEDIAN_LIBRARY", json.dumps(str(median)))
    script += read("install_sdk_flow_transfer.js").replace("CUDA_FLOW_TRANSFER_LIBRARY", json.dumps(str(flow)))
    if args.cuda_inverse_pair:
        library, cubin = (json.dumps(str(path.resolve(strict=True))) for path in args.cuda_inverse_pair)
        script += read("install_sdk_inverse_pair.js").replace("CUDA_INVERSE_LIBRARY", library).replace(
            "CUDA_INVERSE_CUBIN", cubin)
    if args.cuda_weight_rows_library:
        weight_rows = args.cuda_weight_rows_library.resolve(strict=True)
        script += read("install_sdk_weight_rows.js").replace("CUDA_WEIGHT_ROWS_LIBRARY", json.dumps(str(weight_rows)))
    render = argparse.Namespace(
        cuda_render_discard_output=True, cuda_render_bypass=True, cuda_render_decoder_inputs=True,
        cuda_render_decoder_bypass=True, cuda_render_map_bypass=True,
        cuda_render_intermediate_bypass=True, cuda_seam_luma="bypass", cuda_seam_pair=True,
        cuda_seam_replay_library=replay_library, cuda_seam_decode_events=args.cuda_seam_prefetch,
        cuda_seam_prefetch=args.cuda_seam_prefetch,
    )
    script += cuda_render_script(args.cuda_library, None, render)
    checkpoint = {"mode": "record", "directory": str(args.output.resolve()), "frames": frames,
                  "motion": True, "bootstrap": False, "replaySeamLuma": replay,
                  "compact": bool(args.compact_flow), "gopState": args.compact_flow == "gop"}
    if args.async_checkpoint_writer:
        checkpoint["writer"] = str(args.async_checkpoint_writer.resolve(strict=True))
    if resume:
        checkpoint.update(restoreDirectory=str(resume_dir), files=resume_files)
    script += read("fds_checkpoint.js").replace("FDS_CHECKPOINT_CONFIG", json.dumps(checkpoint))
    script += read("discard_checkpoint_output.js")
    capture_luma = args.capture_seam_luma or bool(args.seam_luma_only)
    tape = {"input": str(replay_luma) if replay_luma else None, "captureOnly": bool(args.seam_luma_only),
            "reuseDiscardedMaps": args.reuse_discarded_maps, "skipLineSphereMaps": args.skip_line_sphere_maps,
            "intensityWorkers": args.seam_intensity_workers, "residentFlow": args.resident_flow,
            "cacheBeltMask": args.cache_belt_mask}
    if resume:
        tape.update(start=start, resumeFrame=resume)
    publish = fds_checkpoint_publisher(args.output, frames, compact=args.compact_flow) if args.publish_checkpoints else None
    if args.stream_seam_luma:
        records = capture_with_stream(args, sample, boundaries, count, script, read("checkpoint_seam_luma.js"), tape, publish)
    else:
        if capture_luma or replay:
            script += read("checkpoint_seam_luma.js").replace("CHECKPOINT_SEAM_LUMA_CONFIG", json.dumps(tape))
        records = run_capture(args.output, script, video=True, cancellable=args.publish_checkpoints, on_record=publish)
    if args.discard_unused_video_track:
        verify_discarded_video_tracks(row for row in records if row["record"] == "discard-unused-video")
    runs = [row for row in records if row["record"] == "checkpoint-source-complete"]
    seam_downloads = 0 if replay else count
    median_calls = 6 if args.seam_luma_only else 2 * (count + 2)
    totals = {"frames": count, "video": clip_frames, "medianCalls": median_calls,
              "seamDownloads": seam_downloads, "seamPairs": seam_downloads}
    if capture_luma or replay:
        totals["strips"] = 2 * count
    if args.reuse_discarded_maps:
        totals["reusedMaps"] = count - 1
    if args.seam_intensity_workers:
        totals["matchedIntensityPairs"] = count - 1
    if args.cache_belt_mask:
        totals["erosions"] = count - 1
    if args.resident_flow:
        full_frames = set(range(0, count, 30)) | {count - 1}
        if not args.compact_flow:
            full_frames.update(frame - 1 for frame in frames)
        if resume:
            full_frames.add(resume - start - 1)
        totals["compactUploads"] = count - (2 if resume else 1)
        totals["compactDownloads"] = count - len(full_frames)
    if args.seam_luma_only:
        totals["skippedFlow"] = count - 1
    if len(runs) != 1 or any(runs[0].get(field) != expected for field, expected in totals.items()):
        raise RuntimeError(f"Incomplete FDS checkpoint production: {runs}")
    if args.cache_belt_mask:
        hits = runs[0]["reusedErosions"]
        if not 0 <= hits < count - 1:
            raise RuntimeError(f"Invalid belt mask reuse count: {hits}")
        print(f"Reused {hits} of {count - 1} belt mask erosions")
    if args.resident_flow:
        print(f"Transferred only luma and blend bands for {runs[0]['compactUploads']} uploads "
              f"and {runs[0]['compactDownloads']} downloads")
    if args.cuda_inverse_pair:
        search = runs[0]["inverseSearch"]
        verify_step_graph(search.get("step"), median_calls)
        if search["paired"] != 2 * median_calls or search["split"] != 0 or not 0 <= search["specialized"] <= search["paired"]:
            raise RuntimeError(f"Incomplete checkpoint inverse search: {search}")
        print(f"Paired {search['paired']} inverse searches, {search['specialized']} specialized on the host")
    if args.cuda_seam_prefetch:
        reports = [row for row in records if row["record"] == "seam-prefetch"]
        if len(reports) != 1 or not 0 <= reports[0]["used"] <= min(count, reports[0]["submitted"]):
            raise RuntimeError(f"Invalid checkpoint seam prefetch report: {reports}")
        print(f"Used {reports[0]['used']} prefetched pairs of checkpoint seam strips")
    if args.cuda_weight_rows_library:
        weight_updates = [row["updates"] for row in records if row["record"] == "weight-rows"]
        if weight_updates != [median_calls]:
            raise RuntimeError(f"Incomplete CUDA FDS work-row coverage: {weight_updates}")
    if capture_luma and (args.output / "seam-luma.bin").stat().st_size != 2 * count * strip_bytes:
        raise RuntimeError("Truncated seam luma archive")
    if resume:
        restored = [(row["sourcePts"], row["file"]) for row in records if row["record"] == "fds-checkpoint-restored"]
        expanded = [row["sourcePts"] for row in records if row["record"] == "fds-expanded-flow"]
        if (sorted(restored) != [(resume * 1001, name) for name in sorted(resume_files)] or
                expanded != [resume * 1001]):
            raise RuntimeError(f"Incomplete FDS restore at {resume}: {restored}")
        print(f"Restored GOP {resume} after {resume - start} initialization frames")
    captures = [row for row in records if row["record"] == "fds-checkpoint"]
    files = {entry["file"]: entry for entry in sorted(captures, key=lambda entry: entry["file"])}
    expected = {f"fds-{frame * 1001}-{role}.bin" for frame in frames for role in FDS_CHECKPOINT_ROLES}
    if set(files) != expected or len(captures) != len(expected):
        raise RuntimeError("FDS checkpoint files were skipped or produced more than once")
    if args.async_checkpoint_writer:
        writers = [row for row in records if row["record"] == "fds-archive-writer"]
        if len(writers) != 1 or writers[0]["files"] != len(expected) or not 1 <= writers[0]["peak"] <= 8:
            raise RuntimeError(f"Incomplete asynchronous FDS checkpoint archive: {writers}")
        print(f"Wrote {writers[0]['files']} FDS states in the background (queue peak {writers[0]['peak']})")
    (args.output / "stitched.mp4").unlink()
    if args.seam_luma_only:
        print(f"Captured {2 * count} seam strips from source frames {first} through {first + count - 1}")
        return
    write_fds_manifest(args.output / "fds-checkpoints.json", frames, files, compact=args.compact_flow)
    if args.compact_flow:
        print(f"Stored {len(frames)} initial-flow band pairs in {9600 * len(frames)} bytes")
    print(f"Produced {len(frames)} checkpoints from {count} source frames without sending samples to an encoder")
    if args.stream_seam_luma:
        print(f"Replayed {2 * count} streamed strips in {runs[0]['replayMilliseconds'] / 1000:.3f} s "
              f"with {runs[0]['pipeReadMilliseconds'] / 1000:.3f} s spent reading the seam streams")
    elif replay:
        print(f"Replayed {2 * count} strips after decoding one full source frame pair "
              f"in {runs[0]['replayMilliseconds'] / 1000:.3f} s of native processing")
    if args.seam_intensity_workers:
        print(f"Prefetched {runs[0]['matchedIntensityPairs']} matched seam pairs, "
              f"with {runs[0]['intensityWaitMilliseconds'] / 1000:.3f} s of consumer wait")


if __name__ == "__main__":
    main()
