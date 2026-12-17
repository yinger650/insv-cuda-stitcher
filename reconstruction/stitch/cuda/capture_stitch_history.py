#!/usr/bin/env python3
"""Compare freshly initialized X5 video stitch history against a continuous export."""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from capture_merge_uv import (REPLAY_SDK_IDENTITY, discard_unused_video_track_script, run_capture,
                              verify_discarded_video_tracks, verify_sdk)
from capture_stitch_draw import cuda_render_script, stitch_draw_hooks, unpack_encoder_digests


ARCHIVE_FRAME_BYTES = 400020
NV12_FRAME_BYTES = 1920 * 960 * 3 // 2
FDS_CHECKPOINT_VERSION = 2
FDS_COMPACT_VERSION = 3
FDS_GOP_VERSION = 4
FDS_MOTION_VERSIONS = (FDS_CHECKPOINT_VERSION, FDS_COMPACT_VERSION, FDS_GOP_VERSION)
FDS_CHECKPOINT_ROLES = ("initial-flow", "-10", "10", "motion")


def load_records(path):
    with path.open(encoding="utf-8") as manifest:
        records = {}
        for row in map(json.loads, manifest):
            pts = row["sourcePts"]
            if pts in records:
                raise RuntimeError(f"Duplicate source PTS {pts} in {path}")
            records[pts] = row
        return records


def compare_history(reference, candidate):
    labels = ("uv", "alpha", "nv12")
    last_mismatch = {label: -1 for label in labels}
    matches = dict.fromkeys(labels, 0)
    for index, (pts, frame) in enumerate(candidate.items()):
        expected = reference.get(pts)
        if expected is None:
            raise RuntimeError(f"Reference is missing source PTS {pts}")
        for label in labels:
            if expected[label] == frame[label]:
                matches[label] += 1
            else:
                last_mismatch[label] = index
    for label in labels:
        suffix = len(candidate) - last_mismatch[label] - 1
        print(f"{label} {matches[label]}/{len(candidate)} match, final matching run {suffix} frames")


def load_map_archive(directory, first, count):
    records = load_records(directory / "map-archive.jsonl")
    if (directory / "map-archive.bin").stat().st_size != len(records) * ARCHIVE_FRAME_BYTES:
        raise RuntimeError("Stitch map archive has an unexpected size")
    for index, record in enumerate(records.values()):
        if (record["offset"] != index * ARCHIVE_FRAME_BYTES or
                not re.fullmatch("[0-9a-f]{64}", record["sha256"])):
            raise RuntimeError(f"Invalid stitch map archive entry {index}")
    expected = [(first + index) * 1001 for index in range(count)]
    if any(pts not in records for pts in expected):
        raise RuntimeError("Stitch map archive is missing source timestamps")
    return {pts: records[pts] for pts in expected}


def fds_checkpoint_config(args, parser):
    if not (args.save_fds_checkpoints or args.restore_fds_checkpoint or args.relay_fds_checkpoint):
        return None
    if args.replay_maps:
        parser.error("FDS checkpoint capture requires the live stitch flow")
    if not args.cuda_median_library:
        parser.error("FDS checkpoints require --cuda-median-library")
    relay = args.relay_fds_checkpoint
    version = FDS_CHECKPOINT_VERSION
    if relay and (not args.nv12_only or not args.direct_map_upload or args.archive_maps or
                  args.first + args.count >= 12084):
        parser.error("Checkpoint relay requires CUDA map upload, NV12-only output and one more source frame")
    if args.restore_fds_checkpoint:
        directory, frame = args.restore_fds_checkpoint
        try:
            first = int(frame)
        except ValueError:
            parser.error("The checkpoint frame must be a zero-based frame number")
        directory = Path(directory).resolve(strict=True)
        frames, mode = [first], "restore"
        if args.relay_after_frame and first == args.first + args.count - 1:
            parser.error("Post-frame relay needs the restore to precede the shard's final frame")
        if args.prewarm_fds_relay:
            if first != args.first:
                parser.error("Prewarming requires a checkpoint at the first frame of the clip")
            files, motion = {}, True
        else:
            summary = directory / "fds-checkpoints.json"
            if not summary.is_file():
                summary = directory / f"fds-checkpoints-{first}.json"
            manifest = json.loads(summary.read_text(encoding="utf-8"))
            if manifest["version"] not in (1, *FDS_MOTION_VERSIONS) or first not in manifest["frames"]:
                parser.error("The requested FDS checkpoint is absent or uses a different layout")
            version = manifest["version"]
            if version == FDS_GOP_VERSION and (first != args.first or first <= 0 or first % 120):
                parser.error("Compact GOP checkpoints require cold start at a later X5 synchronization frame")
            files, motion = manifest["files"], manifest["version"] >= 2
        if relay and not motion:
            parser.error("Checkpoint relay requires motion state in the restored checkpoint")
    elif relay:
        directory = relay.resolve(strict=True)
        frames, mode, files = [args.first + args.count], "record", {}
        motion = True
    else:
        directory = args.output.resolve()
        frames, mode, files = sorted(args.save_fds_checkpoints), "record", {}
        motion = True
    end = args.first + args.count + int(bool(relay and mode == "record"))
    if len(frames) != len(set(frames)) or not all(args.first <= i < end for i in frames):
        parser.error("FDS checkpoint frames must be unique and within the selected clip")
    config = {"directory": str(directory), "mode": mode, "frames": frames, "files": files, "motion": motion,
              "bootstrap": mode == "restore" and motion and frames[0] == args.first,
              "compact": version >= FDS_COMPACT_VERSION, "gopState": version == FDS_GOP_VERSION}
    if relay and mode == "restore":
        config.update(recordDirectory=str(relay.resolve(strict=True)), recordNext=args.first + args.count)
    if args.relay_after_frame:
        config["afterFrame"] = args.first + args.count - 1
    if args.prewarm_fds_relay and mode == "restore":
        config.update(waitManifest=str(directory / f"fds-checkpoints-{first}.json"),
                      versions=FDS_MOTION_VERSIONS, compactVersion=FDS_COMPACT_VERSION, gopVersion=FDS_GOP_VERSION)
    return config


def write_fds_manifest(path, frames, files, *, compact=None):
    version = {None: FDS_CHECKPOINT_VERSION, "bands": FDS_COMPACT_VERSION, "gop": FDS_GOP_VERSION}[compact]
    for frame in frames:
        flow = files[f"fds-{frame * 1001}-initial-flow.bin"]
        if flow["bytes"] != (9600 if compact else 1036800):
            raise RuntimeError(f"Unexpected initial flow size at frame {frame} for checkpoint version {version}")
        for scale in (-10, 10):
            side = files[f"fds-{frame * 1001}-{scale}.bin"]
            if side["bytes"] != (303000 if version == FDS_GOP_VERSION else 532050):
                raise RuntimeError(f"Unexpected side state at frame {frame} for checkpoint version {version}")
    manifest = {"version": version, "frames": frames, "files": dict(sorted(files.items()))}
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def fds_checkpoint_publisher(directory, frames, *, compact=None):
    expected = {frame * 1001: {f"fds-{frame * 1001}-{role}.bin" for role in FDS_CHECKPOINT_ROLES}
                for frame in frames}
    snapshots = {pts: {} for pts in expected}

    def publish(record):
        if record["record"] != "fds-checkpoint":
            return
        pts, name = record["sourcePts"], record["file"]
        if pts not in expected or name not in expected[pts] or name in snapshots[pts]:
            raise RuntimeError(f"Unexpected checkpoint state file {name}")
        files = snapshots[pts]
        files[name] = record
        if files.keys() == expected[pts]:
            frame = pts // 1001
            write_fds_manifest(directory / f"fds-checkpoints-{frame}.json", [frame], files, compact=compact)

    return publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("first", type=int, help="First source frame, zero-based")
    parser.add_argument("count", type=int, help="Number of source frames")
    parser.add_argument("--reference", type=Path, help="A previous history.jsonl covering the same source PTS")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--archive-maps", action="store_true", help="Save exact stitch maps from a continuous export")
    maps.add_argument("--replay-maps", type=Path, metavar="ARCHIVE_DIR",
                      help="Reuse archived maps for a separate export and compare its encoder input")
    parser.add_argument("--cuda-replay", type=Path, nargs=2, metavar=("LIBRARY", "PROJECTION"),
                        help="Decode and render a map or FDS checkpoint test through the CUDA renderer")
    parser.add_argument("--direct-map-upload", action="store_true",
                        help="Verify the same stitch maps before their direct host-to-CUDA upload")
    parser.add_argument("--direct-encoder", action="store_true",
                        help="Share the CUDA NV12 output with the original encoder without copying")
    parser.add_argument("--async-render", action="store_true",
                        help="Wait for asynchronous GPU rendering at encoder submission")
    parser.add_argument("--archive-nv12", action="store_true",
                        help="Save each encoder input as packed Y then UV in encoder.nv12")
    parser.add_argument("--nv12-only", action="store_true", help="Archive NV12 without encoding a shard video")
    parser.add_argument("--nv12-pipe", type=Path, metavar="FIFO", help="Send the packed NV12 frames through a FIFO")
    parser.add_argument("--cuda-ipc-nv12", type=Path, metavar="LIBRARY", help="Export CUDA NV12 frames to the mux process")
    parser.add_argument("--cuda-ipc-direct", action="store_true", help="Publish into the encoder's CUDA IPC ring")
    parser.add_argument("--cuda-ipc-render", action="store_true", help="Render directly into the encoder's CUDA IPC ring")
    parser.add_argument("--cuda-ipc-render-readback", action="store_true",
                        help="Schedule the validation readback as part of CUDA IPC rendering")
    parser.add_argument("--cuda-ipc-async-hash", action="store_true",
                        help="Compute NV12 validation digests on a background CPU thread")
    fds = parser.add_mutually_exclusive_group()
    fds.add_argument("--save-fds-checkpoints", type=int, nargs="+", metavar="FRAME",
                     help="Capture the live FDS history and flow seeds at source frames")
    fds.add_argument("--restore-fds-checkpoint", nargs=2, metavar=("DIRECTORY", "FRAME"),
                     help="Restore one source frame's FDS state, bootstrapping on that frame for a cold clip")
    parser.add_argument("--relay-fds-checkpoint", type=Path, metavar="DIRECTORY",
                        help="Capture FDS state at the frame immediately after this shard's output")
    parser.add_argument("--relay-after-frame", action="store_true",
                        help="Save the next FDS state after processing the shard's last frame")
    parser.add_argument("--prewarm-fds-relay", action="store_true",
                        help="Initialize before the restore manifest is ready and publish captured state immediately")
    parser.add_argument("--cuda-median-library", type=Path, metavar="LIBRARY",
                        help="Use the CUDA temporal median, including its checkpointable history")
    parser.add_argument("--cuda-seam-luma", choices=("bypass",),
                        help="Sample both seam bands from device-resident fish-eye frames")
    parser.add_argument("--cuda-seam-decode-events", action="store_true",
                        help="Wait on the decoder events before sampling a seam")
    parser.add_argument("--cuda-seam-prefetch", action="store_true",
                        help="Sample the seam immediately after both decoded frames become available")
    parser.add_argument("--native-draw-dispatch", type=Path, metavar="LIBRARY",
                        help="Dispatch SDK draws and capture the submitted UV and alpha digests in native code")
    parser.add_argument("--cuda-inverse-pair", type=Path, nargs=2, metavar=("LIBRARY", "CUBIN"),
                        help="Pair CUDA FDS inverse searches in each render worker")
    parser.add_argument("--tbb-threads", type=int, metavar="N", help="Limit SDK TBB parallelism per render worker")
    parser.add_argument("--native-decode-dispatch", type=Path, metavar="LIBRARY",
                        help="Limit HEVC decoding to this IDR-aligned source window")
    parser.add_argument("--discard-unused-video-track", action="store_true",
                        help="Have each X5 reader demux only its selected lens and audio")
    parser.add_argument("--cuda-flow-transfer-library", type=Path, metavar="LIBRARY",
                        help="Batch the SDK's optical-flow buffer transfers")
    parser.add_argument("--cuda-weight-rows-library", type=Path, metavar="LIBRARY",
                        help="Propagate FDS row masks on the CUDA worker streams")
    args = parser.parse_args()
    if args.first < 0 or args.count < 2 or args.first + args.count > 12084:
        parser.error("Select at least two source frames within the X5 sample")
    if args.prewarm_fds_relay and not (args.relay_fds_checkpoint or args.restore_fds_checkpoint):
        parser.error("--prewarm-fds-relay requires a capture or restore at a relay boundary")
    if args.tbb_threads is not None and args.tbb_threads < 1:
        parser.error("--tbb-threads requires a positive number")
    if args.native_draw_dispatch and not args.direct_map_upload:
        parser.error("--native-draw-dispatch requires --direct-map-upload")
    if args.cuda_inverse_pair and (not args.cuda_median_library or args.replay_maps):
        parser.error("--cuda-inverse-pair requires live FDS workers")
    if (args.native_draw_dispatch or args.cuda_inverse_pair) and args.relay_fds_checkpoint and not args.relay_after_frame:
        parser.error("Native draw and paired inverse search with relay require --relay-after-frame")
    if args.relay_after_frame and not args.relay_fds_checkpoint:
        parser.error("--relay-after-frame requires --relay-fds-checkpoint")
    use_lookahead = bool(args.relay_fds_checkpoint and not args.relay_after_frame)
    if args.native_decode_dispatch and use_lookahead:
        parser.error("Window decoding with relay requires --relay-after-frame")
    checkpoint = fds_checkpoint_config(args, parser)
    if args.native_decode_dispatch and (not args.discard_unused_video_track or args.first % 120 or
                                        not args.cuda_seam_prefetch or not args.cuda_replay):
        parser.error("Native window decoding requires --discard-unused-video-track, IDR start, CUDA replay and seam prefetch")
    if args.relay_fds_checkpoint and args.save_fds_checkpoints:
        parser.error("Select either explicit checkpoint capture or checkpoint relay")
    if args.cuda_replay and not (args.replay_maps or args.cuda_median_library):
        parser.error("--cuda-replay requires archived maps or the live CUDA median path")
    if args.direct_map_upload and not args.cuda_replay:
        parser.error("--direct-map-upload requires --cuda-replay")
    if args.direct_encoder and not args.cuda_replay:
        parser.error("--direct-encoder requires --cuda-replay")
    if args.async_render and not (args.direct_encoder and args.direct_map_upload):
        parser.error("--async-render requires --direct-encoder and --direct-map-upload")
    if args.nv12_only and not args.archive_nv12:
        parser.error("--nv12-only requires --archive-nv12")
    if args.nv12_pipe and (not args.nv12_only or not args.nv12_pipe.is_fifo()):
        parser.error("--nv12-pipe requires an existing FIFO and --nv12-only")
    if args.cuda_ipc_nv12 and (not args.nv12_pipe or not args.cuda_replay):
        parser.error("--cuda-ipc-nv12 requires a CUDA replay and the mux control FIFO")
    if args.cuda_ipc_direct and not args.cuda_ipc_nv12:
        parser.error("--cuda-ipc-direct requires --cuda-ipc-nv12")
    if args.cuda_ipc_render and not (args.cuda_ipc_direct and args.direct_encoder):
        parser.error("--cuda-ipc-render requires --cuda-ipc-direct and --direct-encoder")
    if args.cuda_ipc_render_readback and not args.cuda_ipc_render:
        parser.error("--cuda-ipc-render-readback requires --cuda-ipc-render")
    if args.cuda_ipc_async_hash and not args.cuda_ipc_render_readback:
        parser.error("--cuda-ipc-async-hash requires --cuda-ipc-render-readback")
    if args.cuda_seam_luma and (not args.cuda_replay or args.replay_maps):
        parser.error("--cuda-seam-luma requires CUDA replay with live optical flow")
    if (args.cuda_seam_decode_events or args.cuda_seam_prefetch) and not args.cuda_seam_luma:
        parser.error("CUDA seam event waits and prefetch require --cuda-seam-luma")
    if args.cuda_flow_transfer_library and args.replay_maps:
        parser.error("--cuda-flow-transfer-library requires live optical flow")
    if args.cuda_weight_rows_library and not args.cuda_median_library:
        parser.error("--cuda-weight-rows-library requires live CUDA optical flow")
    source = Path(__file__).resolve().parent
    try:
        verify_sdk(os.environ.get(REPLAY_SDK_IDENTITY))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    core = stitch_draw_hooks()
    if use_lookahead:
        core += f"\nconst fdsLookaheadFrame = {args.first + args.count};\n"
    encoder = (source / "capture_encoder.js").read_text(encoding="utf-8")
    encoder = encoder.replace("CAPTURE_ENCODER", "false").replace("HASH_ENCODER", "true")
    if args.archive_nv12:
        encoder = "const ARCHIVE_ENCODER_NV12 = true;\n" + encoder
    if args.nv12_pipe:
        encoder = f"const ARCHIVE_ENCODER_PATH = {json.dumps(str(args.nv12_pipe.resolve(strict=True)))};\n" + encoder
    if args.cuda_ipc_nv12:
        ipc = json.dumps(str(args.cuda_ipc_nv12.resolve(strict=True)))
        encoder = f"const ARCHIVE_ENCODER_IPC_LIBRARY = {ipc};\n" + encoder
        if args.cuda_ipc_direct:
            encoder = "const ARCHIVE_ENCODER_IPC_DIRECT = true;\n" + encoder
        if args.cuda_ipc_render:
            encoder = "const ARCHIVE_ENCODER_IPC_RENDER = true;\n" + encoder
        if args.cuda_ipc_render_readback:
            encoder = "const ARCHIVE_ENCODER_IPC_RENDER_READBACK = true;\n" + encoder
        if args.cuda_ipc_async_hash:
            encoder = "const ARCHIVE_ENCODER_IPC_ASYNC_HASH = true;\n" + encoder
    history = (source / "capture_stitch_history.js").read_text(encoding="utf-8")
    if args.direct_map_upload:
        history = history.split("const historySources", maxsplit=1)[0]
    script = core + encoder + history.replace("FIRST_SOURCE_FRAME", str(args.first)).replace(
        "SOURCE_FRAME_COUNT", str(args.count))
    if args.discard_unused_video_track:
        script += discard_unused_video_track_script()
    if args.tbb_threads:
        install = (source / "install_tbb_limit.js").read_text(encoding="utf-8")
        script += install.replace("X5_TBB_THREADS", str(args.tbb_threads))
    if args.cuda_median_library:
        library = str(args.cuda_median_library.resolve(strict=True))
        median = (source / "install_sdk_median.js").read_text(encoding="utf-8")
        script += median.replace("CUDA_MEDIAN_LIBRARY", json.dumps(library))
    if args.cuda_inverse_pair:
        library, cubin = (json.dumps(str(path.resolve(strict=True))) for path in args.cuda_inverse_pair)
        install = (source / "install_sdk_inverse_pair.js").read_text(encoding="utf-8")
        script += install.replace("CUDA_INVERSE_LIBRARY", library).replace("CUDA_INVERSE_CUBIN", cubin)
    if args.cuda_flow_transfer_library:
        library = json.dumps(str(args.cuda_flow_transfer_library.resolve(strict=True)))
        transfers = (source / "install_sdk_flow_transfer.js").read_text(encoding="utf-8")
        script += transfers.replace("CUDA_FLOW_TRANSFER_LIBRARY", library)
    if args.cuda_weight_rows_library:
        library = json.dumps(str(args.cuda_weight_rows_library.resolve(strict=True)))
        install = (source / "install_sdk_weight_rows.js").read_text(encoding="utf-8")
        script += install.replace("CUDA_WEIGHT_ROWS_LIBRARY", library)
    if checkpoint:
        fds_script = (source / "fds_checkpoint.js").read_text(encoding="utf-8")
        script += fds_script.replace("FDS_CHECKPOINT_CONFIG", json.dumps(checkpoint))
    archived = args.replay_maps.resolve(strict=True) if args.replay_maps else None
    if args.archive_maps and args.first:
        parser.error("--archive-maps requires a continuous export from the first source frame")
    if args.archive_maps or archived:
        archive = (source / "archive_stitch_maps.js").read_text(encoding="utf-8")
        index = load_map_archive(archived, args.first, args.count) if archived else {}
        archive_path = (archived or args.output.resolve()) / "map-archive.bin"
        script += archive.replace("MAP_ARCHIVE_MODE", json.dumps("replay" if archived else "record")).replace(
            "MAP_ARCHIVE_INDEX", json.dumps(index)).replace("MAP_ARCHIVE_PATH", json.dumps(str(archive_path)))
    if args.cuda_replay:
        render = argparse.Namespace(cuda_render_bypass=True, cuda_render_decoder_inputs=True,
                                    cuda_render_decoder_bypass=True, cuda_render_intermediate_bypass=True,
                                    cuda_render_footprints=True, cuda_render_map_bypass=args.direct_map_upload,
                                    cuda_render_host_history=args.direct_map_upload,
                                    cuda_render_direct_encoder=args.direct_encoder, cuda_render_async=args.async_render,
                                    cuda_seam_luma=args.cuda_seam_luma, cuda_seam_pair=bool(args.cuda_seam_luma),
                                    cuda_seam_decode_events=args.cuda_seam_decode_events,
                                    cuda_seam_prefetch=args.cuda_seam_prefetch)
        try:
            script += cuda_render_script(*args.cuda_replay, render, encoder_offset=args.first * 1001)
            if args.native_draw_dispatch:
                library = json.dumps(str(args.native_draw_dispatch.resolve(strict=True)))
                install = (source / "install_draw_dispatch.js").read_text(encoding="utf-8")
                script += install.replace("X5_NATIVE_DRAW_LIBRARY", library)
            if args.native_decode_dispatch:
                dispatch = {"dispatch": str(args.native_decode_dispatch.resolve(strict=True)),
                            "window": [args.first, args.count]}
                script += (source / "install_decode_dispatch.js").read_text(encoding="utf-8").replace(
                    "X5_DISPATCH_CONFIG", json.dumps(dispatch))
        except ValueError as error:
            parser.error(str(error))
    if args.nv12_only:
        script += (source / "discard_shard_video_packets.js").read_text(encoding="utf-8")
    captures = defaultdict(list)
    publish = None
    if args.prewarm_fds_relay and args.relay_fds_checkpoint:
        publish = fds_checkpoint_publisher(args.relay_fds_checkpoint, [args.first + args.count])
    records = run_capture(args.output, script, video=True, cancellable=bool(args.nv12_pipe or args.prewarm_fds_relay),
                          on_record=publish)
    if args.cuda_ipc_async_hash:
        records = unpack_encoder_digests(records, args.count)
    for record in records:
        captures[record["record"]].append(record)

    cuts = captures["history-cut"]
    if args.tbb_threads:
        limits = captures["tbb-limit"]
        if (len(limits) != 1 or limits[0]["start"] != args.tbb_threads or limits[0]["end"] != args.tbb_threads
                or limits[0]["restored"] != limits[0]["original"]):
            raise RuntimeError(f"Invalid TBB parallelism during shard: {limits}")
        (args.output / "tbb-limit.json").write_text(json.dumps(limits[0]) + "\n", encoding="utf-8")
    if args.native_decode_dispatch:
        reports = captures["native-decode"]
        if len(reports) != 1 or [r["track"] for r in reports[0]["decoders"]] != [0, 1]:
            raise RuntimeError("Missing native HEVC track counts")
        decoders = reports[0]["decoders"]
        for row in decoders:
            if (any(row[k] != args.count for k in ("input", "output", "native")) or
                    any(row[k] for k in ("cpu", "forwarded", "discarded")) or
                    row["cut"] != int(args.first + args.count < 12084)):
                raise RuntimeError(f"Unexpected window decode counts: {row}")
        (args.output / "native-decode.json").write_text(json.dumps(decoders) + "\n", encoding="utf-8")
    if args.discard_unused_video_track:
        verify_discarded_video_tracks(captures["discard-unused-video"])
    maps = captures["stitch-history"]
    if args.native_draw_dispatch:
        draws = captures["native-draw"]
        if len(draws) != 1 or draws[0]["hostFills"] != args.count or not 0 <= draws[0]["reused"] < args.count:
            raise RuntimeError(f"Incomplete native draw coverage: {draws}")
        packed = (args.output / "native-maps.bin").read_bytes()
        if maps or len(packed) != 64 * args.count:
            raise RuntimeError("Duplicate or incomplete native map history")
        maps = [{"sourcePts": (args.first + i) * 1001, "uv": packed[offset:offset + 32].hex(),
                 "alpha": packed[offset + 32:offset + 64].hex()}
                for i, offset in enumerate(range(0, len(packed), 64))]
        (args.output / "native-draw.json").write_text(json.dumps(draws[0]) + "\n", encoding="utf-8")
    encoded = captures["encoder-hash"]
    if len(cuts) != 1 or len(maps) != args.count or len(encoded) != args.count:
        raise RuntimeError(f"Expected one cut and {args.count} frames, got {len(cuts)} cuts, "
                           f"{len(maps)} stitches and {len(encoded)} encoder frames")
    if args.archive_nv12 and not args.nv12_pipe and (
            args.output / "encoder.nv12").stat().st_size != args.count * NV12_FRAME_BYTES:
        raise RuntimeError("Packed encoder NV12 archive has an unexpected length")
    if args.nv12_only:
        expected = {"record": "nv12-only", "frames": args.count, "flushed": True}
        if use_lookahead:
            expected["lookahead"] = 1
        if captures["nv12-only"] != [expected]:
            raise RuntimeError(f"Incomplete NV12-only video submission: {captures['nv12-only']}")
        (args.output / "stitched.mp4").unlink()
    flow_frames = args.count + (2 if checkpoint and checkpoint["bootstrap"] else 0) + use_lookahead
    last = encoded[-1]
    # SDK initialization launches two additional sets of four inverse pairs,
    # independently of the two explicit bootstrap passes on a cold restore.
    if args.cuda_inverse_pair and (last.get("cudaInversePairs") != 4 * (flow_frames + 2) or last["cudaInverseSplits"]):
        raise RuntimeError(f"Incomplete paired inverse search: {last.get('cudaInversePairs')} for {flow_frames} passes")
    if use_lookahead:
        lookahead = captures["fds-lookahead-output"]
        if len(lookahead) != 1 or lookahead[0]["pts"] != args.count * 1001:
            raise RuntimeError("Incomplete checkpoint-only frame processing")
        last = lookahead[0]
    if args.cuda_flow_transfer_library and (
            last.get("cudaFlowTransfers") != {"uploads": flow_frames, "downloads": flow_frames}):
        raise RuntimeError("Incomplete batched optical-flow transfers in CUDA shard")
    if args.cuda_weight_rows_library:
        calls = last["cudaMedianCalls"]
        if captures["weight-rows"] != [{"record": "weight-rows", "updates": calls}]:
            raise RuntimeError("Incomplete CUDA FDS work-row propagation")
    if args.cuda_seam_prefetch:
        reports = captures["seam-prefetch"]
        if len(reports) != 1 or not 0 < reports[0]["used"] <= min(reports[0]["submitted"], flow_frames):
            raise RuntimeError("Incomplete CUDA seam prefetch in shard")
        print(f"Used {reports[0]['used']} prefetched pairs of seam strips")
    if args.cuda_replay:
        expected = {"frames": args.count, "submitted": args.count, "decoderFrames": args.count,
                    "skippedUploads": 2 * args.count, "skippedIntermediateUploads": args.count,
                    "footprintFrames": args.count}
        if args.direct_map_upload:
            expected.update(hostMapFrames=args.count, hostMapUploads=2 * args.count)
        if args.direct_encoder:
            expected["directEncoderFrames"] = args.count
        if args.async_render:
            expected["asyncFrames"] = args.count
        if args.cuda_seam_luma:
            expected.update(seamLumaRemaps=2 * flow_frames, skippedSeamLumaCopies=2 * flow_frames,
                            seamLumaDownloads=flow_frames, seamPairDownloads=flow_frames)
        if args.cuda_seam_decode_events:
            expected["seamDecodeEventWaits"] = 2 * flow_frames
        actual = dict(encoded[-1].get("cudaRender", {}))
        if use_lookahead:
            actual.update(last["lookaheadCounters"])
            expected.update(skippedUploads=2 * (args.count + 1), skippedIntermediateUploads=args.count + 1)
        if actual != expected:
            raise RuntimeError(f"Incomplete CUDA replay coverage: {actual}")
    combined = {}
    for index, (stitch, frame) in enumerate(zip(maps, encoded, strict=True)):
        source_pts = (args.first + index) * 1001
        if (stitch["sourcePts"] != source_pts or int(frame["pts"]) != index * 1001 or
                frame["ordinal"] != index or frame["sendStatus"] != 0 or
                (frame["width"], frame["height"], frame["hostFormat"]) != (1920, 960, "nv12")):
            raise RuntimeError(f"Unexpected source-to-encoder alignment for ordinal {index}")
        combined[source_pts] = {"sourcePts": source_pts, "uv": stitch["uv"], "alpha": stitch["alpha"],
                                "nv12": frame["sha256"]}
    with (args.output / "history.jsonl").open("w", encoding="utf-8") as manifest:
        for frame in combined.values():
            manifest.write(json.dumps(frame) + "\n")
    print(f"Recorded {len(combined)} frames at source PTS {min(combined)}–{max(combined)}")
    if checkpoint:
        if checkpoint["bootstrap"]:
            expected = {"record": "fds-checkpoint-bootstrap", "sourcePts": args.first * 1001, "passes": 2}
            if captures["fds-checkpoint-bootstrap"] != [expected]:
                raise RuntimeError("Incomplete FDS checkpoint bootstrap")
        if "waitManifest" in checkpoint:
            waits = captures["fds-checkpoint-wait"]
            if len(waits) != 1 or waits[0]["sourcePts"] != args.first * 1001 or waits[0]["milliseconds"] < 0:
                raise RuntimeError("Incomplete FDS checkpoint wait")
            (args.output / "checkpoint-wait.json").write_text(json.dumps(waits[0], indent=2) + "\n", encoding="utf-8")
            checkpoint["compact"] = waits[0]["compact"]
        if checkpoint["mode"] == "restore" and checkpoint["compact"]:
            expanded = captures["fds-expanded-flow"]
            if (len(expanded) != 1 or expanded[0]["sourcePts"] != checkpoint["frames"][0] * 1001 or
                    not re.fullmatch(r"[0-9a-f]{64}", expanded[0]["sha256"])):
                raise RuntimeError("Incomplete CUDA expansion of the FDS initial flow")
            (args.output / "fds-expanded-flow.json").write_text(json.dumps(expanded[0], indent=2) + "\n", encoding="utf-8")
        operations = [(checkpoint["mode"], checkpoint["frames"])]
        if "recordNext" in checkpoint:
            operations.append(("record", [checkpoint["recordNext"]]))
        for mode, frames in operations:
            roles = FDS_CHECKPOINT_ROLES if checkpoint["motion"] else FDS_CHECKPOINT_ROLES[:-1]
            paths = {f"fds-{frame * 1001}-{role}.bin" for frame in frames for role in roles}
            record = "fds-checkpoint" if mode == "record" else "fds-checkpoint-restored"
            saved = {entry["file"]: entry for entry in captures[record]}
            if saved.keys() != paths or len(captures[record]) != len(paths):
                raise RuntimeError("Incomplete or repeated FDS checkpoint operation")
            if mode == "record" and publish is None:
                path = (args.relay_fds_checkpoint / f"fds-checkpoints-{frames[0]}.json" if args.relay_fds_checkpoint
                        else args.output / "fds-checkpoints.json")
                write_fds_manifest(path, frames, saved)
    if args.archive_maps:
        archive = captures["map-archive"]
        if [entry["sourcePts"] for entry in archive] != list(combined):
            raise RuntimeError("Incomplete stitch map archive")
        with (args.output / "map-archive.jsonl").open("w", encoding="utf-8") as manifest:
            for entry in archive:
                manifest.write(json.dumps(entry) + "\n")
        load_map_archive(args.output, args.first, args.count)
    if archived:
        if (captures["unexpected-temporal-stitch"] or
                [entry["sourcePts"] for entry in captures["map-replay"]] != list(combined)):
            raise RuntimeError("Incomplete stitch map replay or unexpected optical-flow calculation")
        reference = load_records(archived / "history.jsonl")
        compare_history(reference, combined)
        if any(reference[pts] != frame for pts, frame in combined.items()):
            raise RuntimeError("Replayed stitch maps or encoder pixels differ from continuous export")
    if args.reference:
        reference = load_records(args.reference)
        if args.restore_fds_checkpoint:
            restored_pts = checkpoint["frames"][0] * 1001
            verified = {pts: frame for pts, frame in combined.items() if pts >= restored_pts}
            compare_history(reference, verified)
            if any(reference[pts]["nv12"] != frame["nv12"] for pts, frame in verified.items()):
                raise RuntimeError("Restored FDS checkpoint produced different encoder pixels")
        else:
            compare_history(reference, combined)


if __name__ == "__main__":
    main()
