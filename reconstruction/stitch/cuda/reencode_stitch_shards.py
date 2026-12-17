#!/usr/bin/env python3
"""Feed X5 CUDA replay shards into one original SDK encoder and verify its MP4."""

import argparse
import filecmp
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from capture_merge_uv import (REPLAY_SDK_IDENTITY, SAMPLE_SOURCE, discard_unused_video_track_script,
                              run_capture, verify_discarded_video_tracks, verify_sdk)
from capture_stitch_draw import cuda_render_script, nvenc_queue_script, stitch_draw_hooks, verify_nvenc_queue
from capture_stitch_history import NV12_FRAME_BYTES, load_map_archive, load_records
from compare_encoder_hashes import read_frames
from replay_stitch_shards import atoms, read_atom, source_boundaries


FRAME_COUNT = 12084
ANNEX_B_START = re.compile(rb"\x00\x00(?:\x00)?\x01")


def load_parts(shards, baseline, pipes=None):
    with (shards / "shards.json").open(encoding="utf-8") as file:
        plan = json.load(file)
    start = 0
    parts = []
    for shard in plan:
        first, count = shard["first"], shard["count"]
        if first != start or count < 2 or start + count > FRAME_COUNT:
            raise ValueError("Invalid NV12 shard coverage")
        if pipes is None:
            path = shards / f"replay-{first:05d}" / "encoder.nv12"
            if path.stat().st_size != count * NV12_FRAME_BYTES:
                raise ValueError(f"Unexpected packed NV12 size for {path}")
        else:
            path = pipes / f"{first:05d}.nv12"
            if not path.is_fifo():
                raise ValueError(f"Expected an NV12 FIFO at {path}")
        parts.append({"first": first, "count": count, "path": str(path), "pipe": pipes is not None})
        start += count
    if start != FRAME_COUNT:
        raise ValueError("Incomplete NV12 shard coverage")
    if pipes is not None:
        # The supervisor checks the producers' frame manifests before it
        # publishes success. The mux also checks the full MP4 independently.
        return parts
    history = load_records(shards / "history.jsonl")
    expected = baseline[:FRAME_COUNT]
    if list(history) != [int(frame["pts"]) for frame in expected] or any(
            history[int(frame["pts"])]["nv12"] != frame["sha256"] for frame in expected):
        raise ValueError("Packed NV12 manifest differs from the original SDK")
    return parts


def slice_parts(parts, first, end):
    selected = []
    for part in parts:
        start = max(first, part["first"])
        stop = min(end, part["first"] + part["count"])
        if start < stop:
            selected.append({**part, "first": start - first, "count": stop - start,
                             "offset": (start - part["first"]) * NV12_FRAME_BYTES})
    if sum(part["count"] for part in selected) != end - first:
        raise ValueError("Incomplete NV12 encoder window")
    return selected


def indexed_hevc_packets(source, *, include_bootstrap=False):
    # Check the fixed decode/display timeline before substituting packet payloads.
    source_boundaries(source)
    packets, templates = [], []
    with source.open("rb") as file:
        root = dict(atoms(file, 0, source.stat().st_size))
        data_start, data_end = root[b"mdat"]
        for kind, bounds in atoms(file, *root[b"moov"]):
            if kind != b"trak":
                continue
            track = dict(atoms(file, *bounds))
            media = dict(atoms(file, *track[b"mdia"]))
            if read_atom(file, media[b"hdlr"], 256)[8:12] != b"vide":
                continue
            info = dict(atoms(file, *media[b"minf"]))
            table = dict(atoms(file, *info[b"stbl"]))
            size_data = read_atom(file, table[b"stsz"], 12 + 4 * FRAME_COUNT)
            if len(size_data) != 12 + 4 * FRAME_COUNT or struct.unpack_from(">III", size_data) != (0, 0, FRAME_COUNT):
                raise ValueError("Unexpected X5 video packet size table")
            sizes = [value for value, in struct.iter_unpack(">I", size_data[12:])]
            name, fmt = (b"co64", ">Q") if b"co64" in table else (b"stco", ">I")
            width = struct.calcsize(fmt)
            chunk_data = read_atom(file, table[name], 8 + width * FRAME_COUNT)
            chunk_map = read_atom(file, table[b"stsc"], 8 + 12 * FRAME_COUNT)
            if (len(chunk_data) < 8 or len(chunk_map) < 20 or
                    struct.unpack_from(">II", chunk_data) != (0, (len(chunk_data) - 8) // width) or
                    struct.unpack_from(">II", chunk_map) != (0, (len(chunk_map) - 8) // 12)):
                raise ValueError("Unexpected X5 video chunk table")
            offsets = [offset for offset, in struct.iter_unpack(fmt, chunk_data[8:])]
            runs = list(struct.iter_unpack(">III", chunk_map[8:]))
            if runs[0][0] != 1 or any(not samples or desc != 1 for _, samples, desc in runs):
                raise ValueError("Unsupported X5 track chunk layout")
            sync_data = read_atom(file, table[b"stss"], 8 + 4 * FRAME_COUNT)
            sync = {sample - 1 for sample, in struct.iter_unpack(">I", sync_data[8:])}
            if 0 not in sync:
                raise ValueError("Expected a sync sample for the HEVC setup packet")

            extents = []
            index, run = 0, 0
            for chunk, offset in enumerate(offsets, 1):
                if run + 1 < len(runs) and chunk == runs[run + 1][0]:
                    run += 1
                for _ in range(runs[run][1]):
                    if index == FRAME_COUNT or not data_start <= offset < offset + sizes[index] <= data_end:
                        raise ValueError("Invalid X5 video sample extent")
                    size = sizes[index]
                    extents.append((offset, size))
                    offset += size
                    index += 1
            if index != FRAME_COUNT or run + 1 != len(runs):
                raise ValueError("Incomplete X5 video sample extents")

            # The mux-only path keeps five native packets and substitutes
            # later samples. NVDEC can also verify the initial SDK IDR.
            predicted = [extents[i] for i in range(1, 5) if i not in sync]
            if not predicted:
                raise ValueError("Missing an initial predicted HEVC packet")
            template = len(templates)
            templates.extend((min(predicted, key=lambda extent: extent[1]), extents[0]))
            leading_packets = 0 if include_bootstrap else 5
            packets.extend((offset, size, template + (index in sync))
                           for index, (offset, size) in enumerate(extents[leading_packets:], leading_packets))
    expected = FRAME_COUNT if include_bootstrap else FRAME_COUNT - 5
    if len(templates) != 4 or len(packets) != 2 * expected or len({entry[0] for entry in packets}) != len(packets):
        raise ValueError("Expected two independent X5 HEVC packet indexes")
    return {"source": str(source), "templates": templates, "packets": packets}


def avcc_units(payload):
    units = []
    offset = 0
    while offset < len(payload):
        if offset + 4 > len(payload):
            raise RuntimeError("Truncated original H.264 length prefix")
        size, = struct.unpack_from(">I", payload, offset)
        offset += 4
        if size == 0 or offset + size > len(payload):
            raise RuntimeError("Invalid original H.264 NAL unit size")
        units.append(payload[offset:offset + size])
        offset += size
    return units


def verify_encoder_packets(original_mp4, directory, first=0, count=FRAME_COUNT + 1, preroll=0):
    with (directory / "encoder-timing.json").open(encoding="utf-8") as file:
        timing = json.load(file)
    source = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pos,size,pts,dts",
         "-of", "json", str(original_mp4)], stdout=subprocess.PIPE, check=True, text=True,
    )
    packets = json.loads(source.stdout)["packets"]
    if (len(packets) != FRAME_COUNT + 1 or timing["packets"] != count or
            timing["encodedPackets"] != count + preroll):
        raise RuntimeError("Incomplete H.264 packet archive")
    archive = directory / "avpackets.bin"
    if archive.stat().st_size != timing["totalBytes"] + 4 * count:
        raise RuntimeError("Unexpected H.264 packet archive size")
    first_mismatch = None
    matched = 0
    idrs = matched_idrs = 0
    matched_picture = 0
    with original_mp4.open("rb") as original, archive.open("rb") as measured:
        for ordinal, packet in enumerate(packets[first:first + count], start=first):
            if packet["pts"] != ordinal * 1001 or packet["dts"] != packet["pts"]:
                raise RuntimeError(f"Unexpected original H.264 timing at packet {ordinal}")
            size, = struct.unpack("<I", measured.read(4))
            payload = measured.read(size)
            units = ANNEX_B_START.split(payload)
            if len(payload) != size or len(units) < 2 or units[0] or not all(units[1:]):
                raise RuntimeError(f"Invalid Annex B payload at packet {ordinal}")
            avcc = b"".join(struct.pack(">I", len(unit)) + unit for unit in units[1:])
            original.seek(int(packet["pos"]))
            expected = original.read(int(packet["size"]))
            is_idr = any((unit[0] & 31) == 5 for unit in avcc_units(expected))
            idrs += is_idr
            if avcc == expected:
                matched += 1
                matched_idrs += is_idr
                matched_picture += 1
            else:
                if first_mismatch is None:
                    first_mismatch = ordinal
                expected_picture = [unit for unit in avcc_units(expected) if 1 <= (unit[0] & 31) <= 5]
                measured_picture = [unit for unit in units[1:] if 1 <= (unit[0] & 31) <= 5]
                matched_picture += expected_picture == measured_picture
        if measured.read(1):
            raise RuntimeError("Unexpected bytes after the final benchmark packet")
    timing.update(first=first, preroll=preroll, matchingPackets=matched, matchingPictures=matched_picture,
                  firstMismatch=first_mismatch, idrPackets=idrs, matchingIdrPackets=matched_idrs,
                  matchingNonIdrPackets=matched - matched_idrs)
    (directory / "encoder-comparison.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", type=Path, help="Completed replay_stitch_shards.py --archive-nv12 output")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--maps", type=Path, help="Continuous original stitch maps for full MP4 re-encoding")
    mode.add_argument("--mux-nv12", type=Path, metavar="CUDA_BRIDGE",
                      help="Re-encode to MP4 from NV12 shards with the original audio and muxer")
    mode.add_argument("--measure-encoder", action="store_true",
                      help="Measure the original video encoder in isolation and compare its H.264 packets")
    mode.add_argument("--native-nvenc", type=Path, metavar="PROGRAM",
                      help="Encode archived NV12 directly with the CUDA NVENC driver and verify each packet")
    parser.add_argument("--nvenc-events", action="store_true",
                        help="Queue the upload dependency on the NVENC input stream")
    parser.add_argument("--nvenc-tuning", choices=("hq", "ll", "ull"),
                        help="Select native NVENC tuning while keeping the X5 P4 configuration")
    parser.add_argument("--async-upload", type=Path, metavar="LIBRARY",
                        help="Use pinned, pipelined NV12 uploads through the CUDA driver")
    parser.add_argument("--skip-video-payload", action="store_true",
                        help="Seek over indexed HEVC payloads after the setup packets during MP4 mux replay")
    parser.add_argument("--discard-unused-video-track", action="store_true",
                        help="Have each X5 mux reader demux only its selected lens and audio")
    parser.add_argument("--nv12-pipes", type=Path, metavar="DIRECTORY",
                        help="Read NV12 through ordered FIFOs managed by the stitch supervisor")
    parser.add_argument("--cuda-ipc-nv12", type=Path, metavar="LIBRARY",
                        help="Import device-resident shard frames over CUDA IPC")
    parser.add_argument("--cuda-ipc-direct", action="store_true",
                        help="Feed NVENC from its own CUDA IPC rings")
    parser.add_argument("--cuda-ipc-ahead", type=int, default=0,
                        help="Preconnect this many upcoming shard producers before encoding reaches them")
    parser.add_argument("--cuda-ipc-slots", type=int, default=32,
                        help="Number of CUDA IPC NV12 slots in each encoder-owned ring")
    parser.add_argument("--nvenc-surfaces", type=int,
                        help="Configure 4–64 surfaces and the matching delay in the SDK H.264 encoder")
    parser.add_argument("--encoder-window", nargs=2, type=int, metavar=("FIRST", "COUNT"),
                        help="Measure an independently initialized encoder over an X5 source-frame window")
    parser.add_argument("--probe-encoder-history", nargs=3, type=int, metavar=("FIRST", "COUNT", "REPLACE_FROM"),
                        help="Replace only a preroll interval with other archived NV12 frames, retaining every PTS")
    parser.add_argument("--encoder-preroll", type=int, default=0,
                        help="Feed this many preceding frames before comparing the encoder window")
    parser.add_argument("--resident-encoder", action="store_true",
                        help="Preload NV12 into SDK CUDA surfaces and defer packet writes until after encoding")
    parser.add_argument("--resident-copy-library", type=Path, metavar="LIBRARY",
                        help="Copy resident frames to the reusable SDK encoder pool on the device")
    parser.add_argument("--baseline", type=Path, required=True, help="Original SDK full encoder capture directory")
    args = parser.parse_args()
    if args.nvenc_events and not args.native_nvenc:
        parser.error("--nvenc-events requires --native-nvenc")
    if args.nvenc_tuning and not args.native_nvenc:
        parser.error("--nvenc-tuning requires --native-nvenc")
    if args.native_nvenc and args.nvenc_surfaces is not None:
        parser.error("The standalone NVENC program has its own 24-surface queue")
    if args.async_upload and not (args.measure_encoder or args.mux_nv12):
        parser.error("--async-upload requires --measure-encoder or --mux-nv12")
    if args.skip_video_payload and not args.mux_nv12:
        parser.error("--skip-video-payload requires --mux-nv12")
    if args.discard_unused_video_track and not args.mux_nv12:
        parser.error("--discard-unused-video-track requires --mux-nv12")
    if args.nv12_pipes and not args.mux_nv12:
        parser.error("--nv12-pipes requires --mux-nv12")
    if args.cuda_ipc_nv12 and (not args.nv12_pipes or args.async_upload):
        parser.error("--cuda-ipc-nv12 requires the mux control FIFOs and cannot use host uploads")
    if args.cuda_ipc_direct and not args.cuda_ipc_nv12:
        parser.error("--cuda-ipc-direct requires --cuda-ipc-nv12")
    ipc_tuning = args.cuda_ipc_ahead != 0 or args.cuda_ipc_slots != 32
    if ipc_tuning and not args.cuda_ipc_direct:
        parser.error("--cuda-ipc-ahead and --cuda-ipc-slots require --cuda-ipc-direct")
    if args.cuda_ipc_ahead < 0 or not 32 <= args.cuda_ipc_slots <= 1024:
        parser.error("CUDA IPC lookahead must be nonnegative and its depth must be 32–1024 slots")
    if args.cuda_ipc_direct and args.nvenc_surfaces is not None and args.nvenc_surfaces >= args.cuda_ipc_slots:
        parser.error("--cuda-ipc-direct requires fewer NVENC surfaces than its ring depth")
    if args.nvenc_surfaces is not None and not 4 <= args.nvenc_surfaces <= 64:
        parser.error("--nvenc-surfaces must be between 4 and 64")
    if args.encoder_preroll and not args.encoder_window:
        parser.error("--encoder-preroll requires --encoder-window")
    if args.probe_encoder_history and not args.encoder_preroll:
        parser.error("--probe-encoder-history requires a nonempty --encoder-preroll")
    if args.resident_encoder and (not args.measure_encoder or not args.encoder_window or args.async_upload):
        parser.error("--resident-encoder requires --measure-encoder and --encoder-window without --async-upload")
    if args.resident_copy_library and not args.resident_encoder:
        parser.error("--resident-copy-library requires --resident-encoder")
    first, count = args.encoder_window or (0, FRAME_COUNT)
    end = first + count
    if args.encoder_window:
        if not args.measure_encoder or args.async_upload:
            parser.error("--encoder-window requires --measure-encoder with ordinary NV12 upload")
        if not 0 <= args.encoder_preroll <= first or count < 1 or end > FRAME_COUNT:
            parser.error("The encoder window and preroll must fit the original X5 source timeline")
    directory = Path(__file__).resolve().parent
    if not args.native_nvenc:
        try:
            verify_sdk(os.environ.get(REPLAY_SDK_IDENTITY))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    args.baseline = args.baseline.resolve(strict=True)
    baseline = read_frames(args.baseline)
    pipes = args.nv12_pipes.resolve(strict=True) if args.nv12_pipes else None
    parts = load_parts(args.shards.resolve(strict=True), baseline, pipes)
    if args.native_nvenc:
        options = ["--nvenc-events"] if args.nvenc_events else []
        if args.nvenc_tuning:
            options.extend(["--nvenc-tuning", args.nvenc_tuning])
        subprocess.run([args.native_nvenc.resolve(strict=True), *options, args.output, str(FRAME_COUNT),
                        *(part["path"] for part in parts)], check=True)
        timing = verify_encoder_packets(args.baseline / "stitched.mp4", args.output)
        if args.nvenc_tuning and timing.get("tuning") != args.nvenc_tuning:
            raise RuntimeError("Unexpected native NVENC tuning mode")
        if timing.get("inputWaits", 0) != (FRAME_COUNT + 1 if args.nvenc_events else 0):
            raise RuntimeError("Incomplete native NVENC event coverage")
        if timing["firstMismatch"] is not None:
            raise RuntimeError(f"Native NVENC first differs at source packet {timing['firstMismatch']}")
        print(f"All {timing['packets']} native NVENC H.264 packets match the original")
        return
    if args.cuda_ipc_ahead >= len(parts):
        parser.error("--cuda-ipc-ahead must be smaller than the shard count")
    if args.probe_encoder_history:
        at, length, replacement = args.probe_encoder_history
        start = first - args.encoder_preroll
        if (length <= 0 or at < start or at + length > first or
                replacement < 0 or replacement + length > FRAME_COUNT):
            parser.error("The replacement must fit the X5 source and affect only the preroll")
        # Keep the length and local timestamps of the original session, including
        # the unmodified suffix. All emitted packets still face the normal checks.
        prefix = slice_parts(parts, start, at)
        probe = slice_parts(parts, replacement, replacement + length)
        suffix = slice_parts(parts, at + length, end)
        for row in probe:
            row["first"] += at - start
        for row in suffix:
            row["first"] += at + length - start
        parts = prefix + probe + suffix
    elif args.encoder_window:
        parts = slice_parts(parts, first - args.encoder_preroll, end)
    if args.mux_nv12:
        render = argparse.Namespace(
            cuda_render_discard_output=True, cuda_render_bypass=True, cuda_render_decoder_inputs=True,
            cuda_render_decoder_bypass=True, cuda_render_map_bypass=True, cuda_render_intermediate_bypass=True,
        )
        script = stitch_draw_hooks() + cuda_render_script(args.mux_nv12, None, render)
    else:
        script = """
const sdk = Process.getModuleByName('libMediaSDK.so');
const output = OUTPUT_DIR;
const firstDraw = 0, drawLimit = 0, firstSourceFrame = 0, sourceFrameCount = 12084;
"""
    if args.cuda_ipc_nv12:
        ipc = json.dumps(str(args.cuda_ipc_nv12.resolve(strict=True)))
        script += f"const NV12_REPLAY_IPC_LIBRARY = {ipc};\n"
        if args.cuda_ipc_direct:
            script += "const NV12_REPLAY_IPC_DIRECT = true;\n"
        if ipc_tuning:
            tuning = {"ahead": args.cuda_ipc_ahead, "slots": args.cuda_ipc_slots}
            script += f"const NV12_REPLAY_IPC_TUNING = {json.dumps(tuning)};\n"
    feed = (directory / "replay_encoder_nv12.js").read_text(encoding="utf-8")
    script += feed.replace("NV12_REPLAY_PARTS", json.dumps(parts))
    if args.nvenc_surfaces:
        script += nvenc_queue_script(args.nvenc_surfaces)
    if args.mux_nv12:
        upload = str(args.async_upload.resolve(strict=True)) if args.async_upload else None
        mux = (directory / "mux_stitch_shards.js").read_text(encoding="utf-8")
        script += mux.replace("NV12_MUX_UPLOAD_LIBRARY", json.dumps(upload))
        if args.discard_unused_video_track:
            script += discard_unused_video_track_script()
        if args.skip_video_payload:
            index = indexed_hevc_packets(SAMPLE_SOURCE)
            skip = (directory / "mux_skip_video_payload.js").read_text(encoding="utf-8")
            script += skip.replace("MUX_HEVC_PACKET_INDEX", json.dumps(index))
        captures = run_capture(args.output, script, video=True, cancellable=pipes is not None)
        if args.discard_unused_video_track:
            verify_discarded_video_tracks(row for row in captures if row["record"] == "discard-unused-video")
        if args.nvenc_surfaces:
            verify_nvenc_queue(captures, args.nvenc_surfaces)
        if args.cuda_ipc_direct:
            direct = [record for record in captures if record.get("record") == "nv12-ipc-direct"]
            if len(direct) != 1 or (direct[0]["attached"], direct[0]["parts"]) != (FRAME_COUNT + 1, len(parts)):
                raise RuntimeError(f"Incomplete direct CUDA IPC delivery: {direct}")
            if args.cuda_ipc_ahead:
                queued = direct[0].get("prebuffered", [])
                if len(queued) != len(parts) or any(
                        not 0 <= frames <= min(part["count"], args.cuda_ipc_slots)
                        for frames, part in zip(queued, parts, strict=True)):
                    raise RuntimeError(f"Invalid CUDA IPC prebuffer counts: {queued}")
                (args.output / "ipc-prefetch.json").write_text(json.dumps({
                    "ahead": args.cuda_ipc_ahead, "slots": args.cuda_ipc_slots, "queuedFrames": queued,
                }, indent=2) + "\n", encoding="utf-8")
                print(f"Frames queued before each CUDA IPC shard was read: {queued}")
        reports = [record for record in captures if record.get("record") == "nv12-mux"]
        if len(reports) != 1 or reports[0]["submitted"] != FRAME_COUNT + 1 or reports[0]["mapCalls"] != FRAME_COUNT:
            raise RuntimeError(f"Incomplete SDK mux replay: {reports}")
        decoders = reports[0]["decoders"]
        if len(decoders) != 2 or any(
                entry["input"] != FRAME_COUNT or entry["output"] != FRAME_COUNT or
                not 0 < entry["realPackets"] < FRAME_COUNT for entry in decoders):
            raise RuntimeError(f"Incomplete HEVC setup or timeline: {decoders}")
        if not filecmp.cmp(args.baseline / "stitched.mp4", args.output / "stitched.mp4", shallow=False):
            raise RuntimeError("MP4 muxed from NV12 shards differs from the original")
        setup_packets = ", ".join(str(entry["realPackets"]) for entry in decoders)
        print(f"Verified the exact MP4 from {FRAME_COUNT + 1} encoder inputs. HEVC setup packets: {setup_packets}")
        if args.skip_video_payload:
            reads = [record for record in captures if record.get("record") == "mux-hevc-payload"]
            if len(reads) != 1 or reads[0]["offsets"] != len(index["packets"]):
                raise RuntimeError(f"Incomplete indexed HEVC payload skipping: {reads}")
            print(f"Skipped {reads[0]['bytes']:,} bytes across {reads[0]['packets']:,} HEVC packet reads")
        return
    if args.measure_encoder:
        if args.async_upload:
            script += f"const NV12_UPLOAD_LIBRARY = {json.dumps(str(args.async_upload.resolve(strict=True)))};\n"
        if args.resident_encoder:
            script += "const NV12_ENCODER_RESIDENT = true;\n"
        if args.resident_copy_library:
            copier = json.dumps(str(args.resident_copy_library.resolve(strict=True)))
            script += f"const NV12_RESIDENT_COPY_LIBRARY = {copier};\n"
        append_tail = end == FRAME_COUNT
        window = {"preroll": args.encoder_preroll, "appendTail": append_tail}
        script += f"const NV12_ENCODER_WINDOW = {json.dumps(window)};\n"
        script += (directory / "measure_stitch_encoder.js").read_text(encoding="utf-8")
        captures = run_capture(args.output, script, video=True, cancellable=args.resident_encoder)
        if args.nvenc_surfaces:
            verify_nvenc_queue(captures, args.nvenc_surfaces)
        timing = verify_encoder_packets(args.baseline / "stitched.mp4", args.output, first,
                                        count + append_tail, args.encoder_preroll)
        if args.probe_encoder_history:
            timing["historyProbe"] = dict(first=at, count=length, replacement=replacement)
            (args.output / "encoder-comparison.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        # The original SDK opened its output before the benchmark took over.
        (args.output / "stitched.mp4").unlink()
        if timing["firstMismatch"] is not None:
            print(f"{timing['matchingPackets']}/{timing['packets']} exact H.264 packets, "
                  f"{timing['matchingPictures']}/{timing['packets']} exact picture payloads", flush=True)
            raise RuntimeError(f"H.264 bytes differ starting at source packet {timing['firstMismatch']}")
        print(f"All {timing['packets']} H.264 packets match the original")
        print(f"Measured {timing['seconds']:.3f} s, "
              f"{(count + args.encoder_preroll) / timing['seconds']:.2f} submitted source frames/s")
        if args.resident_encoder:
            print(f"Preloaded CUDA frames in {timing['preloadSeconds']:.3f} s "
                  f"and wrote the packet archive in {timing['writeSeconds']:.3f} s")
        return

    archive = args.maps.resolve(strict=True)
    index = load_map_archive(archive, 0, FRAME_COUNT)
    encoder = (directory / "capture_encoder.js").read_text(encoding="utf-8")
    script += encoder.replace("CAPTURE_ENCODER", "false").replace("HASH_ENCODER", "true")
    maps = (directory / "archive_stitch_maps.js").read_text(encoding="utf-8")
    script += maps.replace("MAP_ARCHIVE_MODE", '"replay"').replace("MAP_ARCHIVE_INDEX", json.dumps(index)).replace(
        "MAP_ARCHIVE_PATH", json.dumps(str(archive / "map-archive.bin")))

    captures = run_capture(args.output, script, video=True)
    if args.nvenc_surfaces:
        verify_nvenc_queue(captures, args.nvenc_surfaces)
    if [record["sourcePts"] for record in captures if record["record"] == "map-replay"] != list(index) or any(
            record["record"] == "unexpected-temporal-stitch" for record in captures):
        raise RuntimeError("Incomplete continuous stitch-map replay")
    rows = [record for record in captures if record["record"] == "encoder-hash"]
    with (args.output / "encoder-hashes.jsonl").open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    rows = read_frames(args.output)
    for ordinal, (reference, candidate) in enumerate(zip(baseline, rows, strict=True)):
        if (reference["pts"], reference["sha256"]) != (candidate["pts"], candidate["sha256"]):
            raise RuntimeError(f"Re-encoded NV12 input differs from source at frame {ordinal}")
    print(f"All {len(rows)} NV12 frames and PTS match in the continuous encoder, including the repeated tail")
    if not filecmp.cmp(args.baseline / "stitched.mp4", args.output / "stitched.mp4", shallow=False):
        raise RuntimeError("Continuous re-encoded MP4 bytes differ from the original")
    print("Continuous re-encoded MP4 matches the original byte for byte")


if __name__ == "__main__":
    main()
