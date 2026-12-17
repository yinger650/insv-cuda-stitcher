#!/usr/bin/env python3
"""Reassemble verified X5 encoder input digests from independent CUDA replay shards."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import SimpleQueue
import signal
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from capture_merge_uv import REPLAY_SDK_IDENTITY, SAMPLE_SOURCE, verify_sdk
from capture_stitch_history import (FDS_MOTION_VERSIONS, load_map_archive,
                                    load_records, write_fds_manifest)


def atoms(file, begin, end):
    while begin < end:
        file.seek(begin)
        if end - begin < 8:
            raise ValueError("Incomplete INSV atom header")
        size, kind = struct.unpack(">I4s", file.read(8))
        header = 8
        if size == 1 and end - begin >= 16:
            size, = struct.unpack(">Q", file.read(8))
            header = 16
        elif size == 0:
            size = end - begin
        if size < header or size > end - begin:
            raise ValueError(f"Invalid INSV atom size for {kind!r}")
        yield kind, (begin + header, begin + size)
        begin += size


def read_atom(file, bounds, max_size):
    begin, end = bounds
    if end - begin > max_size:
        raise ValueError("Unexpected INSV metadata size")
    file.seek(begin)
    return file.read(end - begin)


def source_boundaries(source):
    # The verified X5 sample has one decode-time run and zero composition offsets
    # on both tracks. Sample indices therefore map directly to source PTS.
    count, timescale, interval = 12084, 60000, 1001
    sync_samples = []
    with source.open("rb") as file:
        movie = dict(atoms(file, 0, source.stat().st_size))[b"moov"]
        movie_fields = list(atoms(file, *movie))
        movie_header = read_atom(file, dict(movie_fields)[b"mvhd"], 128)
        if movie_header[:4] != bytes(4) or movie_header[12:16] != struct.pack(">I", timescale):
            raise ValueError("Unexpected X5 movie clock")
        for kind, track in movie_fields:
            if kind != b"trak":
                continue
            fields = dict(atoms(file, *track))
            media = dict(atoms(file, *fields[b"mdia"]))
            if read_atom(file, media[b"hdlr"], 256)[8:12] != b"vide":
                continue
            header = read_atom(file, media[b"mdhd"], 32)
            if header[:4] != bytes(4) or header[12:20] != struct.pack(">II", timescale, count * interval):
                raise ValueError("Unexpected X5 video clock or duration")
            if b"edts" in fields:
                edit = dict(atoms(file, *fields[b"edts"]))[b"elst"]
                # One version-0 edit at media time zero and playback rate 1.0.
                if read_atom(file, edit, 20) != struct.pack(">5I", 0, 1, count * interval, 0, 65536):
                    raise ValueError("Unexpected X5 video edit list")
            info = dict(atoms(file, *media[b"minf"]))
            table = dict(atoms(file, *info[b"stbl"]))
            for name, step in ((b"stts", interval), (b"ctts", 0)):
                if name == b"ctts" and name not in table:
                    continue
                if read_atom(file, table[name], 16) != struct.pack(">4I", 0, 1, count, step):
                    raise ValueError(f"Unexpected X5 timing table {name!r}")
            sync = read_atom(file, table[b"stss"], 8 + 4 * count)
            version, size = struct.unpack_from(">II", sync)
            if version != 0 or len(sync) != 8 + 4 * size:
                raise ValueError("Invalid X5 sync-sample table")
            indices = [sample - 1 for sample, in struct.iter_unpack(">I", sync[8:])]
            if (not indices or indices[0] < 0 or indices[-1] >= count or
                    any(previous >= current for previous, current in zip(indices, indices[1:]))):
                raise ValueError("Invalid X5 sync-sample indices")
            sync_samples.append(set(indices))
    if len(sync_samples) != 2:
        raise ValueError("Expected two X5 video tracks")
    common = sync_samples[0] & sync_samples[1]
    if 0 not in common:
        raise RuntimeError("Both video tracks must have a first-frame sync sample")
    return sorted(common) + [count]


def plan_shards(boundaries, count):
    """Minimize the longest worker's frame count, with starts restricted to shared sync samples."""
    if count < 1 or count >= len(boundaries):
        raise ValueError(f"Choose 1–{len(boundaries) - 1} shards")
    n = len(boundaries)
    unreachable = boundaries[-1] + 1
    costs = [[unreachable] * n for _ in range(count + 1)]
    starts = [[0] * n for _ in range(count + 1)]
    costs[0][0] = 0
    for parts in range(1, count + 1):
        for end in range(parts, n):
            candidates = ((max(costs[parts - 1][start], boundaries[end] - boundaries[start]), start)
                          for start in range(parts - 1, end) if boundaries[end] - boundaries[start] >= 2)
            costs[parts][end], starts[parts][end] = min(candidates, default=(unreachable, 0))
    if costs[count][-1] == unreachable:
        raise ValueError("Cannot partition X5 source into the requested number of shards")
    result = []
    end = n - 1
    for parts in reversed(range(1, count + 1)):
        start = starts[parts][end]
        result.append((boundaries[start], boundaries[end] - boundaries[start]))
        end = start
    return list(reversed(result))


def read_baseline(path, count):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) not in (count, count + 1):
        raise RuntimeError("Unexpected length of the original SDK encoder manifest")
    for index, frame in enumerate(rows):
        if (frame["ordinal"] != index or int(frame["pts"]) != index * 1001 or frame["sendStatus"] != 0 or
                (frame["width"], frame["height"], frame["hostFormat"]) != (1920, 960, "nv12")):
            raise RuntimeError(f"Invalid original SDK encoder frame {index}")
    if len(rows) > count and rows[-1]["sha256"] != rows[-2]["sha256"]:
        raise RuntimeError("Expected the original SDK export's repeated final frame")
    return rows[:count]


def worker_environment(gpu_uuid, sdk_identity):
    env = {**os.environ, REPLAY_SDK_IDENTITY: sdk_identity}
    if gpu_uuid is not None:
        env["X5_CAPTURE_GPU"] = gpu_uuid
    return env


def stream_shards(output, shards, devices, worker_command, verify_shard, library, baseline, ipc, encoder_device,
                  sdk_identity, nvenc_surfaces=None, ipc_direct=False, ipc_ahead=0, ipc_slots=32,
                  discard_unused_video_track=False, checkpoint_archive=None, checkpoint_command=None,
                  checkpoint_device=None, relay_prewarm=False):
    mux = Path(__file__).with_name("reencode_stitch_shards.py")
    commands = {}
    results = {}
    pending = deque(shards)
    idle = deque(devices)
    previous_shard = {current[0]: previous[0] for previous, current in zip(shards, shards[1:])}
    timing = []
    started = time.monotonic()
    with TemporaryDirectory(prefix="nv12-", dir=output) as temporary:
        pipes = Path(temporary)
        for first, _ in shards:
            os.mkfifo(pipes / f"{first:05d}.nv12", 0o600)
            if ipc:
                os.mkfifo(pipes / f"{first:05d}.nv12.ack", 0o600)

        def start(shard, command, gpu_uuid):
            process = subprocess.Popen(command, env=worker_environment(gpu_uuid, sdk_identity))
            commands[process] = (shard, gpu_uuid)
            return process

        def manifest_ready(first):
            return (checkpoint_archive is None or first == 0 or
                    (checkpoint_archive / f"fds-checkpoints-{first}.json").is_file())

        def can_dispatch(first):
            if relay_prewarm and first in previous_shard:
                return manifest_ready(previous_shard[first])
            return manifest_ready(first)

        def dispatch_ready_shards():
            while idle and pending and can_dispatch(pending[0][0]):
                shard = pending.popleft()
                first = shard[0]
                start(shard, worker_command(shard, pipes / f"{first:05d}.nv12"), idle.popleft())
                timing.append({"event": "shard-start", "first": first, "seconds": time.monotonic() - started})

        def cancel(_signum, _frame):
            raise InterruptedError("Streamed X5 export cancelled")

        previous = signal.signal(signal.SIGTERM, cancel)
        try:
            command = [sys.executable, str(mux), str(output / "mux"), str(output),
                       "--mux-nv12", str(library), "--skip-video-payload",
                       "--nv12-pipes", str(pipes), "--baseline", str(baseline)]
            if nvenc_surfaces is not None:
                command.extend(("--nvenc-surfaces", str(nvenc_surfaces)))
            if discard_unused_video_track:
                command.append("--discard-unused-video-track")
            if ipc:
                command.extend(("--cuda-ipc-nv12", str(ipc)))
                if ipc_direct:
                    command.append("--cuda-ipc-direct")
                    if ipc_ahead or ipc_slots != 32:
                        command.extend(("--cuda-ipc-ahead", str(ipc_ahead), "--cuda-ipc-slots", str(ipc_slots)))
            producer = start(None, checkpoint_command, checkpoint_device) if checkpoint_command else None
            start(None, command, encoder_device)
            while commands:
                done = [(process, process.poll()) for process in commands]
                for process, status in done:
                    if status:
                        raise subprocess.CalledProcessError(status, process.args)
                for process, status in done:
                    if status is None:
                        continue
                    shard, gpu_uuid = commands.pop(process)
                    if process is producer:
                        timing.append({"event": "producer-finished", "seconds": time.monotonic() - started})
                        missing = [first for first, _ in pending if not manifest_ready(first)]
                        if missing:
                            raise RuntimeError(f"Checkpoint producer finished without publishing frames {missing}")
                    elif shard is not None:
                        results[shard] = verify_shard(shard)
                        if relay_prewarm and shard[0]:
                            report = output / f"replay-{shard[0]:05d}" / "checkpoint-wait.json"
                            wait = json.loads(report.read_text(encoding="utf-8"))
                            timing.append({"event": "checkpoint-wait", "first": shard[0],
                                           "milliseconds": wait["milliseconds"]})
                        idle.append(gpu_uuid)
                dispatch_ready_shards()
                if commands:
                    time.sleep(0.05)
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                for process in commands:
                    if process.poll() is None:
                        process.terminate()
                for process in commands:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            finally:
                signal.signal(signal.SIGTERM, previous)
    if checkpoint_archive:
        (output / "checkpoint-timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    return [results[shard] for shard in shards]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for worker outputs and the merged manifest")
    parser.add_argument("archive", type=Path, help="Dense stitch maps or FDS checkpoints directory")
    parser.add_argument("--cuda-replay", type=Path, nargs=2, required=True, metavar=("LIBRARY", "PROJECTION"))
    parser.add_argument("--baseline", type=Path, required=True, help="Original SDK encoder-hashes.jsonl")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--jobs", type=int, help="Concurrent CUDA workers, defaulting to one per selected GPU")
    parser.add_argument("--cuda-devices", nargs="+", metavar="GPU_UUID",
                        help="Assign CUDA and EGL to these NVIDIA GPU UUIDs")
    parser.add_argument("--encoder-device", metavar="GPU_UUID",
                        help="GPU for the streamed encoder, defaulting to the first selected GPU")
    parser.add_argument("--direct-map-upload", action="store_true",
                        help="Skip GL map uploads and hash the map bytes used by CUDA")
    parser.add_argument("--direct-encoder", action="store_true", help="Share CUDA render buffers with the encoder")
    parser.add_argument("--async-render", action="store_true", help="Wait for GPU rendering in the encoder")
    parser.add_argument("--fds-median-library", type=Path, metavar="LIBRARY",
                        help="Use FDS checkpoints and the CUDA median library for independent GOPs")
    parser.add_argument("--cuda-seam-luma", choices=("bypass",),
                        help="Sample both seam bands from the decoded CUDA frames")
    parser.add_argument("--cuda-seam-decode-events", action="store_true",
                        help="Wait for decoder events in each shard's seam sampler")
    parser.add_argument("--cuda-seam-prefetch", action="store_true",
                        help="Sample a pair of seam strips immediately after decode in each shard")
    parser.add_argument("--cuda-flow-transfer-library", type=Path, metavar="LIBRARY",
                        help="Batch the live optical-flow buffer transfers in the CUDA workers")
    parser.add_argument("--cuda-weight-rows-library", type=Path, metavar="LIBRARY",
                        help="Propagate FDS row masks on the CUDA worker streams")
    parser.add_argument("--archive-nv12", action="store_true",
                        help="Write each worker's packed NV12 frames for continuous re-encoding")
    parser.add_argument("--nv12-only", action="store_true", help="Skip intermediate video encoding in the workers")
    parser.add_argument("--stream-mux", action="store_true",
                        help="Pipe shard pixels to one continuous encoder and verify the final MP4")
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument("--produce-fds-checkpoints", action="store_true",
                                 help="Produce checkpoints in a separate process while shards run")
    checkpoint_mode.add_argument("--relay-fds-checkpoints", action="store_true",
                                 help="Let each shard produce the next shard's checkpoint")
    parser.add_argument("--relay-after-frame", action="store_true",
                        help="Capture relay state at the end of each shard without a lookahead frame")
    parser.add_argument("--native-draw-dispatch", type=Path, metavar="LIBRARY",
                        help="Dispatch SDK draws and capture the submitted UV and alpha digests in native code")
    parser.add_argument("--cuda-inverse-pair", type=Path, nargs=2, metavar=("LIBRARY", "CUBIN"),
                        help="Pair CUDA FDS inverse searches in each render worker")
    parser.add_argument("--tbb-threads", type=int, metavar="N", help="Limit SDK TBB parallelism per render worker")
    parser.add_argument("--native-decode-dispatch", type=Path, metavar="LIBRARY",
                        help="Decode only the requested HEVC window in each render worker")
    parser.add_argument("--relay-prewarm", action="store_true",
                        help="Initialize the next shard before the current shard publishes its checkpoint")
    parser.add_argument("--checkpoint-device", metavar="GPU_UUID",
                        help="GPU for live checkpoint production, defaulting to the first shard device")
    parser.add_argument("--checkpoint-seam-stream", type=Path, nargs=4,
                        metavar=("NVDEC_PROBE", "LEFT_MAP", "RIGHT_MAP", "REPLAY_LIBRARY"),
                        help="Feed live checkpoint production from the independent NVDEC seam sampler")
    parser.add_argument("--checkpoint-decode-device", action="append", metavar="GPU_UUID",
                        help="NVDEC GPU for checkpoint seam luma. Repeat to partition into GOP windows")
    parser.add_argument("--checkpoint-seam-staging-dir", type=Path,
                        help="Temporary backing directory for multiple checkpoint seam producers")
    parser.add_argument("--checkpoint-skip-line-sphere-maps", action="store_true",
                        help="Skip the CPU line-to-sphere mapping tasks for discarded checkpoint replay outputs")
    parser.add_argument("--checkpoint-resident-flow", action="store_true",
                        help="Keep dense CUDA flows resident during streamed checkpoint replay")
    parser.add_argument("--checkpoint-compact-flow", nargs="?", const="bands", choices=("bands", "gop"),
                        help="Transfer only initial-flow blend bands and reconstruct dense flows on the shard GPU")
    parser.add_argument("--checkpoint-cache-belt-mask", action="store_true",
                        help="Reuse unchanged SDK belt masks for identical checkpoint replay geometry")
    parser.add_argument("--checkpoint-seam-intensity-workers", type=int, default=0,
                        help="Prepare seam intensity matching ahead of streamed checkpoint replay")
    parser.add_argument("--checkpoint-seam-overlap-map", action="store_true",
                        help="Overlap NVDEC packet submission with mapping and seam sampling")
    parser.add_argument("--checkpoint-seam-split-lenses", action="store_true",
                        help="Use left/right pairs of NVDEC devices for each checkpoint GOP window")
    parser.add_argument("--cuda-ipc-nv12", type=Path, metavar="LIBRARY",
                        help="Transfer NV12 in CUDA memory during streamed muxing")
    parser.add_argument("--cuda-ipc-direct", action="store_true",
                        help="Share the mux encoder's CUDA IPC rings with the stitch workers")
    parser.add_argument("--cuda-ipc-render", action="store_true",
                        help="Render the stitched pixels directly into the mux encoder's CUDA IPC rings")
    parser.add_argument("--cuda-ipc-render-readback", action="store_true",
                        help="Overlap CUDA IPC validation readbacks with subsequent renders")
    parser.add_argument("--cuda-ipc-async-hash", action="store_true",
                        help="Compute CUDA IPC validation digests on a background CPU thread")
    parser.add_argument("--cuda-ipc-peer", action="store_true",
                        help="Allow distinct rendering and encoder GPUs after an actual CUDA IPC render probe")
    parser.add_argument("--cuda-ipc-ahead", type=int, default=0,
                        help="Allow this many upcoming stitch shards to fill their CUDA IPC rings early")
    parser.add_argument("--cuda-ipc-slots", type=int, default=32,
                        help="Number of CUDA IPC NV12 slots in each encoder-owned ring")
    parser.add_argument("--nvenc-surfaces", type=int,
                        help="Adjust the number of surfaces for the continuous stream mux encoder")
    parser.add_argument("--discard-unused-video-track", action="store_true",
                        help="Have each X5 reader demux only its selected lens and audio in the workers and mux")
    args = parser.parse_args()
    devices = args.cuda_devices or [None]
    jobs = args.jobs if args.jobs is not None else len(devices)
    if not 1 <= jobs <= args.shards:
        parser.error("--jobs must be between one and the number of shards")
    if len(set(devices)) != len(devices) or jobs < len(devices):
        parser.error("--cuda-devices requires unique UUIDs and at least one worker per device")
    if args.encoder_device and not args.stream_mux:
        parser.error("--encoder-device requires --stream-mux")
    if args.produce_fds_checkpoints and not (args.stream_mux and args.fds_median_library and
                                             args.cuda_flow_transfer_library and args.shards > 1):
        parser.error("--produce-fds-checkpoints requires streamed FDS replay, a flow transfer library, and multiple shards")
    if args.relay_fds_checkpoints and not (args.stream_mux and args.fds_median_library and args.direct_map_upload
                                          and args.shards > 1):
        parser.error("--relay-fds-checkpoints requires streamed FDS replay, direct map upload, and multiple shards")
    if args.relay_prewarm and not (args.relay_fds_checkpoints and jobs >= 2):
        parser.error("--relay-prewarm requires --relay-fds-checkpoints and at least two worker slots")
    if args.tbb_threads is not None and args.tbb_threads < 1:
        parser.error("--tbb-threads requires a positive number")
    if args.native_draw_dispatch and not args.direct_map_upload:
        parser.error("--native-draw-dispatch requires --direct-map-upload")
    if args.cuda_inverse_pair and not args.fds_median_library:
        parser.error("--cuda-inverse-pair requires live FDS workers")
    if (args.native_draw_dispatch or args.cuda_inverse_pair) and args.relay_fds_checkpoints and not args.relay_after_frame:
        parser.error("Native draw and paired inverse search with relay require --relay-after-frame")
    if args.relay_after_frame and not args.relay_fds_checkpoints:
        parser.error("--relay-after-frame requires --relay-fds-checkpoints")
    if args.native_decode_dispatch:
        if not (args.discard_unused_video_track and args.cuda_seam_prefetch):
            parser.error("Window decoding requires --discard-unused-video-track and --cuda-seam-prefetch")
        if args.relay_fds_checkpoints and not args.relay_after_frame:
            parser.error("Window decoding with relay requires --relay-after-frame")
        args.native_decode_dispatch = args.native_decode_dispatch.resolve(strict=True)
    if args.checkpoint_device and not args.produce_fds_checkpoints:
        parser.error("--checkpoint-device requires --produce-fds-checkpoints")
    if args.checkpoint_seam_stream and not args.produce_fds_checkpoints:
        parser.error("--checkpoint-seam-stream requires --produce-fds-checkpoints")
    if args.checkpoint_decode_device and not args.checkpoint_seam_stream:
        parser.error("--checkpoint-decode-device requires --checkpoint-seam-stream")
    if args.checkpoint_seam_overlap_map and not args.checkpoint_seam_stream:
        parser.error("--checkpoint-seam-overlap-map requires --checkpoint-seam-stream")
    checkpoint_decode_devices = len(args.checkpoint_decode_device or [])
    if args.checkpoint_seam_split_lenses and (
            not args.checkpoint_seam_stream or checkpoint_decode_devices < 2 or checkpoint_decode_devices % 2):
        parser.error("--checkpoint-seam-split-lenses requires --checkpoint-seam-stream and pairs of --checkpoint-decode-device")
    if args.checkpoint_seam_staging_dir and len(args.checkpoint_decode_device or []) < 2:
        parser.error("--checkpoint-seam-staging-dir requires multiple checkpoint decode devices")
    if args.checkpoint_skip_line_sphere_maps and not args.checkpoint_seam_stream:
        parser.error("--checkpoint-skip-line-sphere-maps requires --checkpoint-seam-stream")
    if args.checkpoint_resident_flow and not args.checkpoint_skip_line_sphere_maps:
        parser.error("--checkpoint-resident-flow requires --checkpoint-skip-line-sphere-maps")
    if args.checkpoint_compact_flow and not args.checkpoint_resident_flow:
        parser.error("--checkpoint-compact-flow requires --checkpoint-resident-flow")
    if args.checkpoint_cache_belt_mask and not args.checkpoint_seam_stream:
        parser.error("--checkpoint-cache-belt-mask requires --checkpoint-seam-stream")
    if args.checkpoint_seam_intensity_workers < 0 or (
            args.checkpoint_seam_intensity_workers and not args.checkpoint_seam_stream):
        parser.error("--checkpoint-seam-intensity-workers requires a nonnegative count and --checkpoint-seam-stream")
    encoder_device = args.encoder_device or devices[0]
    checkpoint_device = args.checkpoint_device or devices[0]
    if args.cuda_ipc_peer and not (args.cuda_ipc_render and args.cuda_devices):
        parser.error("--cuda-ipc-peer requires --cuda-ipc-render and explicit --cuda-devices UUIDs")
    if args.cuda_ipc_nv12 and not args.cuda_ipc_peer and any(gpu_uuid != encoder_device for gpu_uuid in devices):
        parser.error("CUDA IPC across distinct GPUs requires --cuda-ipc-peer")
    selected = {gpu_uuid for gpu_uuid in (*devices, encoder_device, checkpoint_device, *(args.checkpoint_decode_device or []))
                if gpu_uuid is not None}
    if selected:
        try:
            inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                                text=True).splitlines()
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(f"Cannot enumerate NVIDIA GPU UUIDs: {error}")
        if missing := selected - {uuid.strip() for uuid in inventory}:
            parser.error(f"NVIDIA GPU UUIDs not found: {', '.join(sorted(missing))}")
    worker_devices = [devices[index % len(devices)] for index in range(jobs)]
    if args.async_render and not (args.direct_encoder and args.direct_map_upload):
        parser.error("--async-render requires --direct-map-upload and --direct-encoder")
    if args.nv12_only and not (args.archive_nv12 or args.stream_mux):
        parser.error("--nv12-only requires --archive-nv12")
    if args.stream_mux and not (args.baseline.resolve().parent / "stitched.mp4").is_file():
        parser.error("--stream-mux requires the original stitched.mp4 alongside --baseline")
    if args.cuda_ipc_nv12 and not args.stream_mux:
        parser.error("--cuda-ipc-nv12 requires --stream-mux")
    if args.cuda_ipc_direct and not args.cuda_ipc_nv12:
        parser.error("--cuda-ipc-direct requires --cuda-ipc-nv12")
    if args.nvenc_surfaces is not None:
        if not args.stream_mux or not 4 <= args.nvenc_surfaces <= 64:
            parser.error("--nvenc-surfaces requires --stream-mux and a surface count of 4–64")
        if args.cuda_ipc_direct and args.nvenc_surfaces >= args.cuda_ipc_slots:
            parser.error("--nvenc-surfaces must be smaller than the direct CUDA IPC ring depth")
    if (args.cuda_ipc_ahead or args.cuda_ipc_slots != 32) and not args.cuda_ipc_direct:
        parser.error("--cuda-ipc-ahead and --cuda-ipc-slots require --cuda-ipc-direct")
    if not 0 <= args.cuda_ipc_ahead < jobs or not 32 <= args.cuda_ipc_slots <= 1024:
        parser.error("CUDA IPC lookahead must fit the concurrent workers and its depth must be 32–1024 slots")
    if args.cuda_ipc_render and not (args.cuda_ipc_direct and args.direct_encoder):
        parser.error("--cuda-ipc-render requires --cuda-ipc-direct and --direct-encoder")
    if args.cuda_ipc_render_readback and not args.cuda_ipc_render:
        parser.error("--cuda-ipc-render-readback requires --cuda-ipc-render")
    if args.cuda_ipc_async_hash and not args.cuda_ipc_render_readback:
        parser.error("--cuda-ipc-async-hash requires --cuda-ipc-render-readback")
    if (args.cuda_seam_luma or args.cuda_flow_transfer_library or args.cuda_weight_rows_library) and (
            not args.fds_median_library):
        parser.error("CUDA seam sampling, flow transfers and row masks require live FDS checkpoints")
    if (args.cuda_seam_decode_events or args.cuda_seam_prefetch) and not args.cuda_seam_luma:
        parser.error("CUDA seam event waits and prefetch require --cuda-seam-luma")
    ipc = args.cuda_ipc_nv12.resolve(strict=True) if args.cuda_ipc_nv12 else None

    source = SAMPLE_SOURCE
    boundaries = source_boundaries(source)
    frame_count = boundaries[-1]
    live_checkpoints = args.produce_fds_checkpoints or args.relay_fds_checkpoints
    archive = args.archive.resolve(strict=not live_checkpoints)
    if live_checkpoints and (archive.exists() or archive == args.output.resolve()):
        parser.error("Live checkpoint production requires a new archive distinct from the replay output")
    baseline = read_baseline(args.baseline, frame_count)
    original_nv12 = {int(frame["pts"]): frame["sha256"] for frame in baseline}
    reference = None
    if args.fds_median_library:
        args.fds_median_library = args.fds_median_library.resolve(strict=True)
        if not live_checkpoints:
            manifest = json.loads((archive / "fds-checkpoints.json").read_text(encoding="utf-8"))
            if manifest["version"] not in FDS_MOTION_VERSIONS:
                raise RuntimeError("FDS replay shards require checkpoints with motion state")
            available = {0, frame_count, *manifest["frames"]}
            boundaries = [frame for frame in boundaries if frame in available]
    else:
        index = load_map_archive(archive, 0, frame_count)
        reference = load_records(archive / "history.jsonl")
        if index.keys() != reference.keys() or any(
                reference[pts]["nv12"] != sha256 for pts, sha256 in original_nv12.items()):
            raise RuntimeError("Continuous map archive does not match the original SDK encoder input")
    shards = plan_shards(boundaries, args.shards)

    library, projection = (path.resolve(strict=True) for path in args.cuda_replay)
    flow = args.cuda_flow_transfer_library.resolve(strict=True) if args.cuda_flow_transfer_library else None
    weights = args.cuda_weight_rows_library.resolve(strict=True) if args.cuda_weight_rows_library else None
    output = args.output.resolve()
    try:
        sdk_identity = verify_sdk()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    probe = None
    if args.cuda_ipc_peer:
        check = Path(__file__).with_name("probe_cuda_ipc.py")
        started = time.monotonic()
        trial = subprocess.run([sys.executable, str(check), "check", str(library), encoder_device, *worker_devices],
                               text=True, capture_output=True)
        if trial.returncode:
            parser.error(f"CUDA IPC device probe failed:\n{trial.stderr.strip()}")
        probe = json.loads(trial.stdout)
        probe["seconds"] = time.monotonic() - started
        print(f"Verified CUDA IPC writes and readback from {jobs} rendering contexts in {probe['seconds']:.3f} s",
              flush=True)
    output.mkdir()
    if args.relay_fds_checkpoints:
        archive.mkdir()
    if probe is not None:
        (output / "ipc-device-probe.json").write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    plan = [{"first": first, "count": count} for first, count in shards]
    (output / "shards.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    capture = Path(__file__).with_name("capture_stitch_history.py")
    checkpoint_command = None
    if args.produce_fds_checkpoints:
        producer = Path(__file__).with_name("capture_fds_checkpoints.py")
        checkpoint_command = [sys.executable, str(producer), str(archive), "--publish-checkpoints",
                              "--cuda-library", str(library), "--cuda-median-library", str(args.fds_median_library),
                              "--cuda-flow-transfer-library", str(flow), "--frames",
                              *(str(first) for first, _ in shards[1:])]
        if weights:
            checkpoint_command.extend(("--cuda-weight-rows-library", str(weights)))
        if args.checkpoint_seam_stream:
            probe, left, right, replay_library = (str(path.resolve(strict=True)) for path in args.checkpoint_seam_stream)
            checkpoint_command.extend(("--stream-seam-luma", probe, left, right,
                                       "--seam-replay-library", replay_library, "--reuse-discarded-maps"))
            if args.checkpoint_skip_line_sphere_maps:
                checkpoint_command.append("--skip-line-sphere-maps")
            if args.checkpoint_resident_flow:
                checkpoint_command.append("--resident-flow")
            if args.checkpoint_compact_flow:
                checkpoint_command.extend(("--compact-flow", args.checkpoint_compact_flow))
            if args.checkpoint_cache_belt_mask:
                checkpoint_command.append("--cache-belt-mask")
            if args.checkpoint_seam_intensity_workers:
                checkpoint_command.extend(("--seam-intensity-workers", str(args.checkpoint_seam_intensity_workers)))
            if args.checkpoint_seam_overlap_map:
                checkpoint_command.append("--seam-overlap-map")
            if args.checkpoint_seam_split_lenses:
                checkpoint_command.append("--seam-split-lenses")
            for gpu in args.checkpoint_decode_device or []:
                checkpoint_command.extend(("--seam-producer-device", gpu))
            if args.checkpoint_seam_staging_dir:
                checkpoint_command.extend(("--seam-staging-dir", str(args.checkpoint_seam_staging_dir)))
        else:
            if args.cuda_seam_prefetch:
                checkpoint_command.append("--cuda-seam-prefetch")
            if args.discard_unused_video_track:
                checkpoint_command.append("--discard-unused-video-track")

    def worker_command(shard, pipe=None):
        first, count = shard
        directory = output / f"replay-{first:05d}"
        command = [sys.executable, str(capture), str(directory), str(first), str(count),
                   "--cuda-replay", str(library), str(projection)]
        if args.fds_median_library:
            command.extend(("--cuda-median-library", str(args.fds_median_library)))
            if first:
                command.extend(("--restore-fds-checkpoint", str(archive), str(first)))
            if args.relay_fds_checkpoints and first + count < frame_count:
                command.extend(("--relay-fds-checkpoint", str(archive)))
                if args.relay_after_frame:
                    command.append("--relay-after-frame")
            if args.relay_prewarm:
                command.append("--prewarm-fds-relay")
        else:
            command.extend(("--replay-maps", str(archive)))
        if args.cuda_seam_luma:
            command.extend(("--cuda-seam-luma", args.cuda_seam_luma))
        if args.native_decode_dispatch:
            command.extend(("--native-decode-dispatch", str(args.native_decode_dispatch)))
        if args.native_draw_dispatch:
            command.extend(("--native-draw-dispatch", str(args.native_draw_dispatch.resolve(strict=True))))
        if args.cuda_inverse_pair:
            command.extend(("--cuda-inverse-pair", *(str(p.resolve(strict=True)) for p in args.cuda_inverse_pair)))
        if args.tbb_threads:
            command.extend(("--tbb-threads", str(args.tbb_threads)))
        if flow:
            command.extend(("--cuda-flow-transfer-library", str(flow)))
        if weights:
            command.extend(("--cuda-weight-rows-library", str(weights)))
        for enabled, option in ((args.direct_map_upload, "--direct-map-upload"),
                                (args.direct_encoder, "--direct-encoder"),
                                (args.async_render, "--async-render"),
                                (args.cuda_seam_decode_events, "--cuda-seam-decode-events"),
                                (args.cuda_seam_prefetch, "--cuda-seam-prefetch"),
                                (args.discard_unused_video_track, "--discard-unused-video-track"),
                                (args.archive_nv12 or pipe is not None, "--archive-nv12"),
                                (args.nv12_only or pipe is not None, "--nv12-only")):
            if enabled:
                command.append(option)
        if pipe is not None:
            command.extend(("--nv12-pipe", str(pipe)))
            if ipc:
                command.extend(("--cuda-ipc-nv12", str(ipc)))
                if args.cuda_ipc_direct:
                    command.append("--cuda-ipc-direct")
                if args.cuda_ipc_render:
                    command.append("--cuda-ipc-render")
                if args.cuda_ipc_render_readback:
                    command.append("--cuda-ipc-render-readback")
                if args.cuda_ipc_async_hash:
                    command.append("--cuda-ipc-async-hash")
        return command

    def verify_shard(shard):
        first, count = shard
        directory = output / f"replay-{first:05d}"
        frames = load_records(directory / "history.jsonl")
        if args.relay_fds_checkpoints and first + count < frame_count:
            if not (archive / f"fds-checkpoints-{first + count}.json").is_file():
                raise RuntimeError(f"Shard starting at frame {first} did not publish the next checkpoint")
        expected = list(range(first * 1001, (first + count) * 1001, 1001))
        if (list(frames) != expected or any(original_nv12[pts] != frames[pts]["nv12"] for pts in expected) or
                (reference is not None and any(reference[pts] != frames[pts] for pts in expected))):
            raise RuntimeError(f"Shard starting at frame {first} differs from continuous export")
        return frames.values()

    digest = hashlib.sha256()
    if args.stream_mux:
        results = stream_shards(output, shards, worker_devices, worker_command, verify_shard,
                                library, args.baseline.resolve().parent, ipc, encoder_device, sdk_identity,
                                args.nvenc_surfaces, args.cuda_ipc_direct, args.cuda_ipc_ahead, args.cuda_ipc_slots,
                                discard_unused_video_track=args.discard_unused_video_track,
                                checkpoint_archive=archive if live_checkpoints else None,
                                checkpoint_command=checkpoint_command, checkpoint_device=checkpoint_device,
                                relay_prewarm=args.relay_prewarm)
    else:
        available_devices = SimpleQueue()
        for gpu_uuid in worker_devices:
            available_devices.put(gpu_uuid)

        def replay(shard):
            gpu_uuid = available_devices.get()
            try:
                subprocess.run(worker_command(shard), check=True, env=worker_environment(gpu_uuid, sdk_identity))
                return verify_shard(shard)
            finally:
                available_devices.put(gpu_uuid)

        with ThreadPoolExecutor(max_workers=jobs) as workers:
            results = list(workers.map(replay, shards))
    with (output / "history.jsonl").open("w", encoding="utf-8") as manifest:
        for frames in results:
            for frame in frames:
                manifest.write(json.dumps(frame) + "\n")
                digest.update(frame["sourcePts"].to_bytes(8, "little", signed=True))
                digest.update(bytes.fromhex(frame["nv12"]))
    print(f"All {frame_count} PTS and NV12 digests match across {len(shards)} CUDA replay shards")
    print(f"Ordered source PTS and NV12 digest SHA-256 {digest.hexdigest()}")
    if args.native_decode_dispatch:
        windows = []
        for first, count in shards:
            report = output / f"replay-{first:05d}" / "native-decode.json"
            windows.append({"first": first, "count": count, "decoders": json.loads(report.read_text())})
        for track in (0, 1):
            for key in ("input", "output", "native"):
                if sum(w["decoders"][track][key] for w in windows) != frame_count:
                    raise RuntimeError(f"Incorrect total render decoder {key} for track {track}")
        (output / "native-decode.json").write_text(json.dumps(windows, indent=2) + "\n", encoding="utf-8")
        print(f"Render workers decoded exactly {frame_count} HEVC frames per lens")
    if args.relay_fds_checkpoints:
        checkpoint_frames = [first for first, _ in shards[1:]]
        files = {}
        for first in checkpoint_frames:
            manifest = json.loads((archive / f"fds-checkpoints-{first}.json").read_text(encoding="utf-8"))
            files.update(manifest["files"])
        write_fds_manifest(archive / "fds-checkpoints.json", checkpoint_frames, files)
    if args.stream_mux:
        final = output / "stitched.mp4"
        (output / "mux/stitched.mp4").replace(final)
        print(f"Verified streamed MP4 written to {final}")


if __name__ == "__main__":
    main()
