#!/usr/bin/env python3
"""Capture the input textures, parameters and RGBA pixels of X5 SDK stitch draws."""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from time import perf_counter

from capture_merge_uv import (DEFAULT_FRAMES, SDK_LIBRARY, discard_unused_video_track_script, run_capture,
                              verify_discarded_video_tracks)
from x5_output import DEFAULT_SIZE, SOURCE_SIZE


def nvenc_queue_script(surfaces):
    script = Path(__file__).with_name("install_sdk_nvenc_queue.js").read_text(encoding="utf-8")
    return script.replace("NVENC_SURFACES", str(surfaces))


def stitch_draw_hooks():
    script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    settings = {
        "DISABLE_DITHER": False,
        "PROBE_MODE": None,
        "DRAW_LIMIT": 0,
        "FIRST_DRAW": 0,
        "CAPTURE_PLANE": False,
    }
    for token, value in settings.items():
        script = script.replace(token, json.dumps(value))
    return script


def verify_nvenc_queue(captures, surfaces):
    expected = {"record": "nvenc-queue", "surfaces": surfaces, "delay": surfaces - 1}
    if [record for record in captures if record["record"] == "nvenc-queue"] != [expected]:
        raise RuntimeError("Expected one NVENC encoder with the requested queue")


def unpack_native_encoder(captures, count):
    """Decode sdk_encoder_dispatch.hpp samples and the matching SHA-256 array."""
    reports = [row for row in captures if row["record"] == "native-encoder"]
    sample = struct.Struct("<qI3i23Ii")
    if (len(reports) != 1 or reports[0]["count"] != count or
            len(reports[0].get("data") or b"") != count * (sample.size + 32) or
            not 1 <= reports[0]["peak"] <= 4 or
            any(row["record"] in ("encoder-hash", "encoder-hash-batch", "encoder-digests") for row in captures)):
        raise RuntimeError("Incomplete or mixed native encoder report")
    report = reports[0]
    data = memoryview(report["data"])
    render_keys = ("frames", "submitted", "decoderFrames", "hostMapFrames", "hostMapUploads", "footprintFrames",
                   "directEncoderFrames", "asyncFrames", "skippedUploads", "skippedIntermediateUploads",
                   "seamLumaRemaps", "skippedSeamLumaCopies", "seamLumaDownloads", "seamPairDownloads",
                   "seamDecodeEventWaits")
    offset = count * sample.size
    frames = []
    for i, row in enumerate(sample.iter_unpack(data[:offset])):
        pts, ordinal, width, height, fmt = row[:5]
        if (pts, ordinal, width, height, fmt, row[-1]) != (i * 1001, i, 1920, 960, 117, 0):
            raise RuntimeError(f"Unexpected native encoder input or send status at {i}")
        frames.append(dict(record="encoder-hash", ordinal=ordinal, pts=str(pts), width=width, height=height,
                           nativeFormat="cuda", hostFormat="nv12", cudaRender=dict(zip(render_keys, row[5:20])),
                           cudaRenderBypass=dict(zip(("stitch", "plane", "draws"), row[20:23])),
                           cudaMedianCalls=row[23], cudaFlowTransfers=dict(uploads=row[24], downloads=row[25]),
                           cudaInversePairs=row[26], cudaInverseSplits=row[27], sendStatus=row[28],
                           sha256=data[offset:offset + 32].hex()))
        offset += 32
    if report["tail"].keys() - {"cudaCompactFlowTransfers", "cudaWaveLaunches", "cudaStepGraph"}:
        raise RuntimeError("Unexpected native encoder counters")
    frames[-1].update(report["tail"])
    return [row for row in captures if row["record"] != "native-encoder"] + frames


def unpack_encoder_digests(captures, count):
    """Join the metadata batches to the ordered SHA-256 stream after the encoder flush."""
    frames, reports, others = [], [], []
    for record in captures:
        kind = record["record"]
        if kind == "encoder-hash-batch":
            frames.extend(record["frames"])
        elif kind == "encoder-digests":
            reports.append(record)
        elif kind == "encoder-hash":
            raise RuntimeError("Mixed synchronous and asynchronous encoder hashes")
        else:
            others.append(record)
    if len(reports) != 1 or len(frames) != count or not 1 <= reports[0]["peak"] <= 4:
        raise RuntimeError("Incomplete asynchronous encoder digest report")
    digests = reports[0]["sha256s"]
    if len(digests) != 64 * count or any(c not in "0123456789abcdef" for c in digests):
        raise RuntimeError("Invalid NV12 SHA-256 stream")
    for ordinal, frame in enumerate(frames):
        if frame["record"] != "encoder-hash" or frame["ordinal"] != ordinal:
            raise RuntimeError("Out-of-order encoder metadata")
        frame["sha256"] = digests[64 * ordinal:64 * (ordinal + 1)]
    print(f"Validated {count} NV12 frames with a background hash queue (peak {reports[0]['peak']})")
    return others + frames


def cuda_render_script(library, projection, args, *, encoder_offset=0, timings=None):
    library = library.resolve(strict=True)
    size = SOURCE_SIZE if getattr(args, "source_quality", False) else DEFAULT_SIZE
    discard_output = getattr(args, "cuda_render_discard_output", False)
    if not discard_output:
        projection = projection.resolve(strict=True)
        start = perf_counter()
        projection_hashes = {
            DEFAULT_SIZE: "b374bd8ba7781c17f2c266e0e5ea58748237b77d9cda10eac72bee7cf25dc609",
            SOURCE_SIZE: "4c0d7e50f164c19a181ebdec1a75d7aa66f41f803e9ecbdf89d6829bc2b7a307",
        }
        with projection.open("rb") as geometry:
            if hashlib.file_digest(geometry, "sha256").hexdigest() != projection_hashes[size]:
                raise ValueError(f"Projection does not match the verified {size[0]}x{size[1]} geometry")
        if timings is not None:
            timings["projectionHash"] = perf_counter() - start
    script = Path(__file__).with_name("install_sdk_render.js").read_text(encoding="utf-8")
    settings = {
        "CUDA_RENDER_LIBRARY": str(library),
        "CUDA_RENDER_WIDTH": size[0],
        "CUDA_RENDER_HEIGHT": size[1],
        "CUDA_RENDER_PROJECTION": str(projection) if projection else None,
        "CUDA_RENDER_ENCODER_OFFSET": encoder_offset,
        "CUDA_RENDER_DISCARD_OUTPUT": discard_output,
        "CUDA_RENDER_FLOWSTATE": getattr(args, "flowstate", False),
        "CUDA_SEAM_REPLAY_LIBRARY": getattr(args, "cuda_seam_replay_library", None),
    }
    for name in ("cuda_render_bypass", "cuda_render_decoder_inputs", "cuda_render_decoder_bypass",
                 "cuda_render_map_bypass", "cuda_render_footprints", "cuda_render_intermediate_bypass",
                 "cuda_render_host_history", "cuda_render_direct_encoder", "cuda_render_async",
                 "cuda_seam_luma", "cuda_seam_pair", "cuda_seam_decode_events", "cuda_seam_prefetch"):
        settings[name.upper()] = getattr(args, name, None)
    for name, value in settings.items():
        script = script.replace(name, json.dumps(value))
    return script


def compare_decoder_textures(output, capture):
    """Verify that the uploaded Y and UV textures preserve the visible NV12 bytes."""
    lenses = ("samplerImage", "samplerImageRight")
    decoder = capture["decoderInputs"]
    if len(decoder) != len(lenses):
        raise RuntimeError(f"Expected two decoder inputs for {capture['prefix']}")
    for lens, frame in zip(lenses, decoder, strict=True):
        for name, plane in zip((lens, f"{lens}_sub0"), frame["planes"], strict=True):
            width, rows, pitch = frame["width"], plane["rows"], plane["pitch"]
            source = memoryview((output / plane["path"]).read_bytes())
            reference = memoryview((output / capture["textures"][name]["path"]).read_bytes())
            if len(source) != pitch * (rows - 1) + width or len(reference) != rows * width:
                raise RuntimeError(f"Unexpected plane size for {capture['prefix']} {name}")
            for row in range(rows):
                start, offset = row * pitch, row * width
                if source[start:start + width] != reference[offset:offset + width]:
                    raise RuntimeError(f"Decoder and GL pixels differ for {capture['prefix']} {name} row {row}")


def main():
    started = perf_counter()
    timings = {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for fixtures and SDK output")
    parser.add_argument("--accel", choices=("auto", "cpu"), default="cpu")
    parser.add_argument("--flowstate", action="store_true",
                        help="Enable the SDK's gyro stabilization without direction lock")
    parser.add_argument("--source-quality", action="store_true",
                        help="Export 5760x2880 HEVC with the combined bitrate of both X5 video tracks")
    parser.add_argument("--cuda-flowstate-map", type=Path, metavar="LIBRARY",
                        help="Generate each lens's rolling-shutter map in CUDA with SDK pose samples")
    parser.add_argument("--verify-flowstate-maps", action="store_true",
                        help="Also run the CPU mapper and compare every FP32 coordinate before blending")
    parser.add_argument("--diagnostic-no-dither", action="store_true",
                        help="Turn off dithering for the three captured draws as a diagnostic")
    parser.add_argument("--probe", choices=("geometry", "uv", "color", "left-yuv", "right-yuv"),
                        help="Replace the selected draws with a float-output diagnostic shader")
    parser.add_argument("--range", nargs=2, type=int, metavar=("FIRST", "COUNT"),
                        help="Capture a run of adjacent zero-based sample indices (up to 32)")
    parser.add_argument("--video", action="store_true",
                        help="Run a full SDK video export and capture the requested draw ordinals")
    parser.add_argument("--encoder", action="store_true",
                        help="Also snapshot pre-encode video AVFrames and their PTS")
    parser.add_argument("--encoder-hashes", action="store_true",
                        help="Record SHA-256 and PTS for every pre-encode frame")
    parser.add_argument("--async-encoder-hashes", type=Path, metavar="LIBRARY",
                        help="Hash pinned CUDA readbacks on a background CPU worker using sdk_nv12_ipc.so")
    parser.add_argument("--native-encoder-dispatch", action="store_true",
                        help="Deliver CUDA frames to the SDK encoder and collect full hash metadata in C++")
    parser.add_argument("--nvenc-surfaces", type=int,
                        help="Configure 4–64 surfaces and the matching delay in the SDK H.264 encoder")
    parser.add_argument("--decoder-inputs", action="store_true",
                        help="Capture video decoder device planes and compare them with the GL textures")
    parser.add_argument("--cuda-median-library", type=Path,
                        help="Replace the verified FDS RunC2 block in this SDK process")
    parser.add_argument("--cuda-inverse-pair", type=Path, nargs=2, metavar=("LIBRARY", "CUBIN"),
                        help="Use paired FDS inverse search in this SDK process")
    parser.add_argument("--cuda-fds-graph-library", type=Path,
                        help="Use CUDA Graph for two original FDS kernel batches")
    parser.add_argument("--cuda-weight-rows-library", type=Path,
                        help="Propagate FDS work-row masks between pyramid levels on CUDA")
    parser.add_argument("--cuda-render", type=Path, nargs=2, metavar=("LIBRARY", "PROJECTION"),
                        help="Feed NV12 from the live CUDA stitch renderer to the encoder")
    parser.add_argument("--cuda-render-bypass", action="store_true",
                        help="Bypass the original render passes when CUDA provides the encoder frame")
    parser.add_argument("--cuda-render-decoder-inputs", action="store_true",
                        help="Sample the decoder's CUDA NV12 surfaces in the live renderer")
    parser.add_argument("--cuda-render-decoder-bypass", action="store_true",
                        help="Skip copying the decoder surfaces into the original GL lens textures")
    parser.add_argument("--cuda-render-map-bypass", action="store_true",
                        help="Upload the SDK stitch maps directly to CUDA and skip their GL updates")
    parser.add_argument("--cuda-render-footprints", action="store_true",
                        help="Precompute the static map footprints and specialize the 3x3 sampling box")
    parser.add_argument("--cuda-render-intermediate-bypass", action="store_true",
                        help="Keep the SDK intermediate sample metadata and skip its GL plane uploads")
    parser.add_argument("--cuda-render-direct-encoder", action="store_true",
                        help="Share the rendered device NV12 buffer with the SDK encoder without copying")
    parser.add_argument("--cuda-render-async", action="store_true",
                        help="Defer the CUDA render completion wait until the encoder consumes each frame")
    parser.add_argument("--cuda-seam-luma", choices=("verify", "bypass"),
                        help="Sample the seam luma from CUDA, comparing with the SDK or skipping its full downloads")
    parser.add_argument("--cuda-seam-pair", action="store_true",
                        help="Sample both seam luma belts in one CUDA launch and download")
    parser.add_argument("--cuda-seam-decode-events", action="store_true",
                        help="Wait for the source NV12 frame events in the seam sampler")
    parser.add_argument("--cuda-seam-prefetch", action="store_true",
                        help="Sample seam luma immediately after both decoded frames become available")
    parser.add_argument("--cuda-seam-match", type=Path, metavar="LIBRARY",
                        help="Run SDK intensity matching on prefetched seam pairs and reuse unchanged masks")
    parser.add_argument("--cuda-flow-ahead", type=Path, metavar="LIBRARY",
                        help="Overlap the next SDK DIS solve with the current sphere mapping")
    parser.add_argument("--discard-unused-video-track", action="store_true",
                        help="Have each X5 reader demux only its selected lens and audio")
    parser.add_argument("--cuda-flow-transfer-library", type=Path,
                        help="Batch the four SDK optical-flow transfers in each direction")
    parser.add_argument("--cuda-sphere-maps", choices=("verify", "apply"),
                        help="Check GPU line-to-sphere maps against both SDK tasks, or use them directly")
    parser.add_argument("--native-draw-dispatch", type=Path, metavar="LIBRARY",
                        help="Dispatch verified SDK stitch and plane draws on the native render thread")
    parser.add_argument("--native-decode-dispatch", type=Path, metavar="LIBRARY",
                        help="Dispatch HEVC and seam prefetch on the native X5 reader threads")
    parser.add_argument("--nvenc-events", action="store_true",
                        help="Wait for rendered frames on the native NVENC input stream")
    parser.add_argument("--nvenc-tuning", choices=("hq", "ll", "ull"),
                        help="Select native NVENC tuning while keeping the X5 P4 configuration")
    parser.add_argument("--native-nvenc", type=Path, metavar="LIBRARY",
                        help="Submit CUDA render buffers to one native H.264 session for the X5 SDK muxer")
    parser.add_argument("--tbb-threads", type=int, metavar="N",
                        help="Limit SDK TBB parallelism during a full video export")
    parser.add_argument("--decode-ahead", type=int, default=0, metavar="FRAMES",
                        help="Frames per decoder queue, up to 128 or 192 with --nvdec-early")
    parser.add_argument("--nvdec-devices", nargs=2, metavar=("TRACK0", "TRACK1"),
                        help="Comma-separated CUDA ordinals for round-robin HEVC GOPs on each track")
    parser.add_argument("--nvdec-early", action="store_true",
                        help="Start the NVDEC lanes on the first SDK frame while it decodes the initial GOP")
    parser.add_argument("--nvdec-overlap-copy", action="store_true",
                        help="Keep a local fallback copy in flight until mapping the next NVDEC picture")
    parser.add_argument("--nvdec-mapped", type=int, default=0, metavar="SURFACES",
                        help="Keep up to this many local CUVID outputs per decoder in SDK frame references")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--hybrid-stagger", action="store_true",
                       help="Start CPU windows for the second lens half a GOP interval earlier")
    phase.add_argument("--hybrid-advance", type=int, metavar="GOPS",
                       help="Start CPU windows for the second lens this many GOPs earlier")
    parser.add_argument("--hybrid-parallel-gops", action="store_true",
                        help="Decode alternate CPU windows with two independent workers per lens")
    parser.add_argument("--hybrid-secondary-interval", type=int, metavar="N",
                        help="Select every Nth GOP for the second CPU worker instead of alternating")
    parser.add_argument("--hybrid-secondary-delay", type=int, default=0, metavar="GOPS",
                        help="Delay the secondary worker's first and subsequent windows on both tracks")
    parser.add_argument("--hybrid-decode", type=Path, nargs=2, metavar=("CPU_DECODER", "CUDA_UPLOAD"),
                        help="Decode selected GOPs on CPU and upload them to the SDK decoder pool")
    cadence = parser.add_mutually_exclusive_group()
    cadence.add_argument("--hybrid-gop-interval", type=int, default=6,
                         help="Decode every Nth GOP on CPU after the initial NVDEC GOP")
    cadence.add_argument("--hybrid-windows", type=int, nargs=2, metavar=("FIRST", "COUNT"),
                         help="Space COUNT CPU GOPs from FIRST through the last, before the lens advance")
    parser.add_argument("--hybrid-track1-interval", type=int, metavar="N",
                        help="Override the CPU GOP interval on the second HEVC track")
    parser.add_argument("--hybrid-worker-cpus", nargs=2, metavar=("TRACK_0", "TRACK_1"),
                        help="Linux taskset CPU lists for the two software HEVC workers")
    parser.add_argument("--hybrid-secondary-cpus", nargs=2, metavar=("TRACK_0", "TRACK_1"),
                        help="Override the CPU lists for the second pair of parallel GOP workers")
    parser.add_argument("--hybrid-staged-upload", action="store_true",
                        help="Copy CPU-decoded frames through pinned staging buffers")
    parser.add_argument("--hybrid-upload-ahead", type=int, default=0, metavar="FRAMES",
                        help="Queue CPU-decoded CUDA frames ahead of each SDK reader")
    parser.add_argument("--plane", action="store_true",
                        help="Also snapshot the downstream plane-render draw")
    parser.add_argument("--flow", action="store_true",
                        help="Capture source/encoder timing and the selected RunC2 calls per filter")
    parser.add_argument("--flow-count", type=int,
                        help="Number of RunC2 calls to capture per filter, starting at --range FIRST")
    parser.add_argument("--inverse-search", action="store_true",
                        help="Trace parameters of the first FDS patch search launches")
    parser.add_argument("--inverse-buffers", action="store_true",
                        help="Snapshot device allocations before and after the traced search launches")
    args = parser.parse_args()
    if args.video and (not args.range or args.probe or args.diagnostic_no_dither):
        parser.error("--video requires --range and an unmodified SDK shader")
    if (args.encoder or args.encoder_hashes or args.plane or args.flow) and not args.video:
        parser.error("--encoder, --encoder-hashes, --plane and --flow require --video")
    if args.source_quality and (args.native_nvenc or args.native_encoder_dispatch):
        parser.error("The native H.264-only encoder path cannot export 5760x2880 HEVC")
    if args.nvenc_surfaces is not None and (not args.video or not 4 <= args.nvenc_surfaces <= 64):
        parser.error("--nvenc-surfaces requires --video and must be between 4 and 64")
    if args.decoder_inputs and (not args.video or args.accel != "cpu"):
        parser.error("--decoder-inputs requires a CPU-blend video export")
    if args.flow_count is not None and (not args.flow or not 1 <= args.flow_count <= 256):
        parser.error("--flow-count requires --flow and accepts 1–256 calls")
    if args.inverse_buffers and not args.inverse_search:
        parser.error("--inverse-buffers requires --inverse-search")
    if args.cuda_render_bypass and (not args.cuda_render or args.plane):
        parser.error("--cuda-render-bypass requires --cuda-render without --plane")
    if args.cuda_render_decoder_inputs and not args.cuda_render:
        parser.error("--cuda-render-decoder-inputs requires --cuda-render")
    if args.cuda_render_decoder_bypass:
        if not args.cuda_render_decoder_inputs or not args.cuda_render_bypass:
            parser.error("--cuda-render-decoder-bypass requires direct decoder inputs and render bypass")
        if args.decoder_inputs:
            parser.error("--decoder-inputs compares textures produced by the original uploads")
    if args.cuda_render_map_bypass and not args.cuda_render_decoder_bypass:
        parser.error("--cuda-render-map-bypass requires --cuda-render-decoder-bypass")
    if args.cuda_render_intermediate_bypass and not args.cuda_render_map_bypass:
        parser.error("--cuda-render-intermediate-bypass requires --cuda-render-map-bypass")
    if args.cuda_render_direct_encoder and not (args.cuda_render_decoder_inputs and args.cuda_render_bypass):
        parser.error("--cuda-render-direct-encoder requires CUDA render bypass and direct decoder inputs")
    if args.cuda_render_async and not (args.cuda_render_direct_encoder and args.cuda_render_map_bypass):
        parser.error("--cuda-render-async requires direct encoder buffers and direct map uploads")
    if args.cuda_seam_luma and not args.cuda_render:
        parser.error("--cuda-seam-luma requires --cuda-render")
    if args.cuda_seam_pair and not args.cuda_seam_luma:
        parser.error("--cuda-seam-pair requires --cuda-seam-luma")
    if args.cuda_seam_decode_events and not args.cuda_seam_luma:
        parser.error("--cuda-seam-decode-events requires --cuda-seam-luma")
    if args.cuda_seam_prefetch and not (args.video and args.cuda_seam_pair):
        parser.error("--cuda-seam-prefetch requires video mode and --cuda-seam-pair")
    if args.cuda_seam_match and not (args.cuda_seam_prefetch and args.cuda_seam_luma == "bypass"):
        parser.error("--cuda-seam-match requires --cuda-seam-prefetch and --cuda-seam-luma bypass")
    if args.cuda_flow_ahead and not (args.cuda_seam_match and args.cuda_flow_transfer_library):
        parser.error("--cuda-flow-ahead requires --cuda-seam-match and --cuda-flow-transfer-library")
    if args.cuda_sphere_maps and (not args.cuda_flow_transfer_library or args.cuda_flow_ahead):
        parser.error("--cuda-sphere-maps requires synchronous --cuda-flow-transfer-library without --cuda-flow-ahead")
    if args.cuda_render_footprints and not args.cuda_render:
        parser.error("--cuda-render-footprints requires --cuda-render")
    if args.flowstate and (args.cuda_render_footprints or args.cuda_seam_prefetch):
        parser.error("FlowState needs per-frame projection and seam maps. Disable static footprints and seam prefetch.")
    if args.cuda_flowstate_map and not (args.flowstate and args.cuda_render):
        parser.error("--cuda-flowstate-map needs --flowstate and --cuda-render")
    if args.verify_flowstate_maps and not args.cuda_flowstate_map:
        parser.error("--verify-flowstate-maps needs --cuda-flowstate-map")
    if args.hybrid_staged_upload and not args.hybrid_decode:
        parser.error("--hybrid-staged-upload requires --hybrid-decode")
    if args.async_encoder_hashes and not (args.encoder_hashes and args.cuda_render_async and
                                          args.cuda_render_direct_encoder):
        parser.error("--async-encoder-hashes requires --encoder-hashes and direct asynchronous CUDA rendering")
    if args.native_encoder_dispatch and (args.encoder or args.native_nvenc or not all((
            args.async_encoder_hashes, args.native_draw_dispatch, args.cuda_median_library, args.cuda_inverse_pair,
            args.cuda_flow_transfer_library, args.cuda_render_footprints, args.cuda_render_decoder_bypass,
            args.cuda_render_map_bypass, args.cuda_seam_pair, args.cuda_seam_decode_events))):
        parser.error("--native-encoder-dispatch requires full CUDA rendering, native draw, paired flow and "
                     "asynchronous hashes with the SDK encoder and no --encoder snapshots")
    if args.hybrid_worker_cpus and not args.hybrid_decode:
        parser.error("--hybrid-worker-cpus requires --hybrid-decode")
    if args.hybrid_secondary_cpus and not args.hybrid_parallel_gops:
        parser.error("--hybrid-secondary-cpus requires --hybrid-parallel-gops")
    if args.native_draw_dispatch and not args.cuda_render_intermediate_bypass:
        parser.error("--native-draw-dispatch requires --cuda-render-intermediate-bypass")
    if args.native_nvenc and not (args.cuda_render_direct_encoder and args.nvenc_surfaces == 24):
        parser.error("--native-nvenc requires --cuda-render-direct-encoder and --nvenc-surfaces 24")
    if args.nvenc_events and not (args.native_nvenc and args.async_encoder_hashes):
        parser.error("--nvenc-events requires --native-nvenc and --async-encoder-hashes")
    if args.nvenc_tuning and not args.native_nvenc:
        parser.error("--nvenc-tuning requires --native-nvenc")
    if args.native_decode_dispatch and not (args.cuda_render_decoder_bypass and
                                           (args.cuda_seam_prefetch or (args.flowstate and args.cuda_seam_pair))):
        parser.error("--native-decode-dispatch needs direct decoder inputs and seam prefetch or FlowState seam pairs")
    max_depth = 192 if args.nvdec_early else 128
    if args.decode_ahead and not (args.native_decode_dispatch and 1 <= args.decode_ahead <= max_depth):
        parser.error(f"--decode-ahead requires --native-decode-dispatch and 1 to {max_depth} frames per lane")
    if args.nvdec_early and not args.nvdec_devices:
        parser.error("--nvdec-early requires --nvdec-devices")
    if args.nvdec_overlap_copy and not 1 <= args.nvdec_mapped <= 62:
        parser.error("--nvdec-overlap-copy requires --nvdec-mapped between 1 and 62")
    if args.nvdec_mapped:
        if not (args.nvdec_devices and args.cuda_render_async and 1 <= args.nvdec_mapped <= 63):
            parser.error("--nvdec-mapped requires --nvdec-devices, async render and 1 to 63 surfaces")
        args.cuda_seam_decode_events = True
    if args.nvdec_devices:
        if not args.decode_ahead:
            parser.error("--nvdec-devices requires --decode-ahead")
        try:
            args.nvdec_devices = [[int(device) for device in group.split(",")] for group in args.nvdec_devices]
        except ValueError:
            parser.error("--nvdec-devices requires two comma-separated lists of CUDA ordinals")
        if any(len(group) > 100 or any(not 0 <= device < 2**31 for device in group)
               for group in args.nvdec_devices):
            parser.error("Each track needs 1 to 100 nonnegative CUDA ordinals")
    if args.hybrid_windows:
        first, count = args.hybrid_windows
        if not (args.hybrid_decode and args.decode_ahead and 1 <= first < 100 and 2 <= count <= 101 - first):
            parser.error("--hybrid-windows requires hybrid read-ahead, 1 <= FIRST < 100 and 2 <= COUNT <= 101 - FIRST")
        if args.hybrid_track1_interval is not None or args.hybrid_secondary_interval is not None or args.hybrid_stagger:
            parser.error("--hybrid-windows supports --hybrid-advance instead of interval or stagger options")
        if not 0 <= (args.hybrid_advance or 0) < first:
            parser.error("--hybrid-advance must be nonnegative and smaller than FIRST")
    if args.hybrid_track1_interval is not None and not (
            args.native_decode_dispatch and args.hybrid_decode and args.hybrid_track1_interval >= 2):
        parser.error("--hybrid-track1-interval requires native dispatch, hybrid decoding and N >= 2")
    if args.hybrid_stagger and not (args.native_decode_dispatch and args.hybrid_decode and args.hybrid_gop_interval >= 2):
        parser.error("--hybrid-stagger requires native dispatch, hybrid decoding and an interval of at least two")
    if not args.hybrid_windows and args.hybrid_advance is not None and not (
            args.native_decode_dispatch and args.hybrid_decode and
            0 <= args.hybrid_advance < (args.hybrid_track1_interval or args.hybrid_gop_interval)):
        parser.error("--hybrid-advance requires native hybrid decoding and 0 <= GOPS < the track 1 interval")
    if args.hybrid_parallel_gops and not (args.decode_ahead and args.hybrid_decode and args.hybrid_gop_interval >= 2):
        parser.error("--hybrid-parallel-gops requires read-ahead, hybrid decoding and at least two GOPs per interval")
    if args.hybrid_secondary_delay and not (args.hybrid_secondary_interval and
                                            0 < args.hybrid_secondary_delay < args.hybrid_secondary_interval):
        parser.error("--hybrid-secondary-delay needs a longer --hybrid-secondary-interval and a nonnegative delay")
    if args.hybrid_secondary_interval is not None:
        shift = ((args.hybrid_track1_interval or args.hybrid_gop_interval) // 2
                 if args.hybrid_stagger else (args.hybrid_advance or 0))
        if not args.hybrid_parallel_gops or args.hybrid_secondary_interval < 2 or shift >= args.hybrid_secondary_interval:
            parser.error("--hybrid-secondary-interval requires --hybrid-parallel-gops, N >= 2 and advance < N")
    if args.hybrid_upload_ahead and not (args.decode_ahead and args.hybrid_decode and 1 <= args.hybrid_upload_ahead <= 120):
        parser.error("--hybrid-upload-ahead requires read-ahead, hybrid decoding and 1 to 120 frames per track")
    if args.hybrid_decode:
        if not (args.cuda_render_decoder_bypass and args.cuda_render_async and args.cuda_seam_luma == "bypass"):
            parser.error("--hybrid-decode requires direct CUDA decoder inputs, asynchronous rendering and seam bypass")
        if args.hybrid_gop_interval < 1:
            parser.error("--hybrid-gop-interval must be positive")
        # Host uploads run on separate streams, so the seam fallback also needs decoder events.
        args.cuda_seam_decode_events = True
    expected_render = {"frames": 12084, "submitted": 12085}
    if args.cuda_render_decoder_inputs:
        expected_render["decoderFrames"] = 12084
    if args.cuda_render_decoder_bypass:
        expected_render["skippedUploads"] = 2 * 12084
    if args.cuda_render_map_bypass:
        expected_render.update(hostMapFrames=12084, hostMapUploads=2 * 12084)
    if args.cuda_render_footprints:
        expected_render["footprintFrames"] = 12084
    if args.cuda_render_intermediate_bypass:
        expected_render["skippedIntermediateUploads"] = 12085
    if args.cuda_render_direct_encoder:
        expected_render["directEncoderFrames"] = 12085
    if args.cuda_render_async:
        expected_render["asyncFrames"] = 12084
    if args.cuda_seam_luma:
        expected_render.update(seamLumaRemaps=2 * 12084,
                               skippedSeamLumaCopies=2 * 12084 if args.cuda_seam_luma == "bypass" else 0)
    if args.cuda_seam_pair:
        expected_render.update(seamLumaDownloads=12084, seamPairDownloads=12084)
    if args.cuda_seam_decode_events:
        expected_render["seamDecodeEventWaits"] = 2 * 12084
    if args.cuda_fds_graph_library and args.cuda_inverse_pair:
        parser.error("CUDA FDS graphs and paired inverse search both replace the SDK launch import")
    live_replacement = any((args.cuda_median_library, args.cuda_inverse_pair, args.cuda_fds_graph_library,
                            args.cuda_weight_rows_library,
                            args.cuda_render, args.cuda_flow_transfer_library, args.discard_unused_video_track))
    full_encoder_capture = args.encoder_hashes or (args.encoder and args.range and sum(args.range) + 4 > 12084)
    if live_replacement:
        if not args.video or args.flow or args.inverse_search or args.accel != "cpu":
            parser.error("Use live CUDA replacement with a CPU-blend video export and encoder capture")
        if not full_encoder_capture:
            parser.error("Use --encoder-hashes or include the final encoder submission in --encoder")
    if args.tbb_threads is not None and not (args.video and args.tbb_threads > 0 and full_encoder_capture):
        parser.error("--tbb-threads requires N > 0 and a full video export with encoder capture")
    if live_replacement or args.decoder_inputs or args.nvenc_surfaces or args.tbb_threads:
        sdk = SDK_LIBRARY
        start = perf_counter()
        with sdk.open("rb") as binary:
            sdk_hash = hashlib.file_digest(binary, "sha256").hexdigest()
        timings["sdkHash"] = perf_counter() - start
        if sdk_hash != "e3d3702e14a94e46407571b35428efe6b49338d37209dd60a985f240ba3bf871":
            parser.error("SDK build differs from the binary used to verify the selected hook")
    frame_indices = DEFAULT_FRAMES
    if args.range:
        first, count = args.range
        if first < 0 or not 1 <= count <= 32 or first + count > 12084:
            parser.error("Range must contain 1–32 frames within the X5 sample")
        frame_indices = tuple(range(first, first + count))
    script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    output = args.output.resolve()
    script = script.replace("DISABLE_DITHER", json.dumps(args.diagnostic_no_dither))
    script = script.replace("PROBE_MODE", json.dumps(args.probe))
    script = script.replace("DRAW_LIMIT", str(len(frame_indices)))
    script = script.replace("FIRST_DRAW", str(frame_indices[0] if args.video else 0))
    script = script.replace("CAPTURE_PLANE", json.dumps(args.plane))
    if args.discard_unused_video_track:
        script += discard_unused_video_track_script()
    if args.cuda_flowstate_map:
        install = Path(__file__).with_name("install_flowstate_map.js").read_text(encoding="utf-8")
        library = str(args.cuda_flowstate_map.resolve(strict=True))
        script += "\n" + install.replace("X5_FLOWSTATE_LIBRARY", json.dumps(library)).replace(
            "X5_FLOWSTATE_VERIFY", json.dumps(args.verify_flowstate_maps))
    if args.cuda_median_library:
        install = Path(__file__).with_name("install_sdk_median.js").read_text(encoding="utf-8")
        script += install.replace("CUDA_MEDIAN_LIBRARY", json.dumps(str(args.cuda_median_library.resolve(strict=True))))
    if args.cuda_inverse_pair:
        library, cubin = (json.dumps(str(path.resolve(strict=True))) for path in args.cuda_inverse_pair)
        install = Path(__file__).with_name("install_sdk_inverse_pair.js").read_text(encoding="utf-8")
        script += install.replace("CUDA_INVERSE_LIBRARY", library).replace("CUDA_INVERSE_CUBIN", cubin)
    if args.cuda_fds_graph_library:
        library = json.dumps(str(args.cuda_fds_graph_library.resolve(strict=True)))
        install = Path(__file__).with_name("install_sdk_fds_graph.js").read_text(encoding="utf-8")
        script += install.replace("CUDA_FDS_GRAPH_LIBRARY", library)
    if args.cuda_weight_rows_library:
        library = json.dumps(str(args.cuda_weight_rows_library.resolve(strict=True)))
        install = Path(__file__).with_name("install_sdk_weight_rows.js").read_text(encoding="utf-8")
        script += install.replace("CUDA_WEIGHT_ROWS_LIBRARY", library)
    if args.cuda_flow_transfer_library:
        library = json.dumps(str(args.cuda_flow_transfer_library.resolve(strict=True)))
        install = Path(__file__).with_name("install_sdk_flow_transfer.js").read_text(encoding="utf-8")
        script += f"\nconst x5SphereMode = {json.dumps(args.cuda_sphere_maps)};\n"
        script += install.replace("CUDA_FLOW_TRANSFER_LIBRARY", library)
    if (args.encoder or args.encoder_hashes) and not args.native_encoder_dispatch:
        encoder_script = Path(__file__).with_name("capture_encoder.js").read_text(encoding="utf-8")
        if args.async_encoder_hashes:
            library = json.dumps(str(args.async_encoder_hashes.resolve(strict=True)))
            script += f"\nconst LIVE_NV12_DIGEST_LIBRARY = {library};\n"
            size = SOURCE_SIZE if args.source_quality else DEFAULT_SIZE
            script += f"const LIVE_NV12_SIZE = {json.dumps(size)};\n"
        script += encoder_script.replace("CAPTURE_ENCODER", json.dumps(args.encoder)).replace(
            "HASH_ENCODER", json.dumps(args.encoder_hashes))
    if args.cuda_render:
        try:
            script += cuda_render_script(*args.cuda_render, args, timings=timings)
            if args.native_draw_dispatch:
                install = Path(__file__).with_name("install_draw_dispatch.js").read_text(encoding="utf-8")
                library = str(args.native_draw_dispatch.resolve(strict=True))
                script += install.replace("X5_NATIVE_DRAW_LIBRARY", json.dumps(library))
            if args.cuda_seam_match:
                install = Path(__file__).with_name("install_live_matching.js").read_text(encoding="utf-8")
                script += install.replace("CUDA_LIVE_MATCH_LIBRARY", json.dumps(str(args.cuda_seam_match.resolve(strict=True))))
            if args.cuda_flow_ahead:
                install = Path(__file__).with_name("install_flow_lookahead.js").read_text(encoding="utf-8")
                script += install.replace("X5_FLOW_AHEAD_LIBRARY", json.dumps(str(args.cuda_flow_ahead.resolve(strict=True))))
        except ValueError as error:
            parser.error(str(error))
    if args.flow:
        flow_script = Path(__file__).with_name("capture_flow.js").read_text(encoding="utf-8")
        script += flow_script.replace("CAPTURE_FLOW", "true").replace("FLOW_COUNT", str(args.flow_count or len(frame_indices)))
    if args.inverse_search:
        inverse_script = Path(__file__).with_name("capture_inverse_search.js").read_text(encoding="utf-8")
        script += inverse_script.replace("INVERSE_BUFFERS", json.dumps(args.inverse_buffers))
    if args.decoder_inputs:
        script += Path(__file__).with_name("capture_decoder_inputs.js").read_text(encoding="utf-8")
    if args.native_encoder_dispatch:
        install = Path(__file__).with_name("install_encoder_dispatch.js").read_text(encoding="utf-8")
        install = install.replace("X5_ENCODER_LIBRARY", json.dumps(str(args.async_encoder_hashes.resolve(strict=True))))
        script += install.replace("X5_ENCODER_DRAW", json.dumps(str(args.native_draw_dispatch.resolve(strict=True))))
    if args.nvenc_surfaces:
        script += nvenc_queue_script(args.nvenc_surfaces)
    if args.native_nvenc:
        install = Path(__file__).with_name("install_native_nvenc.js").read_text(encoding="utf-8")
        install = install.replace("X5_NVENC_EVENTS", json.dumps(args.nvenc_events))
        install = install.replace("X5_NVENC_TUNING", json.dumps(args.nvenc_tuning))
        script += install.replace("X5_NVENC_LIBRARY", json.dumps(str(args.native_nvenc.resolve(strict=True))))
    if args.tbb_threads:
        install = Path(__file__).with_name("install_tbb_limit.js").read_text(encoding="utf-8")
        script += install.replace("X5_TBB_THREADS", str(args.tbb_threads))
    capture_start = perf_counter()
    if args.hybrid_decode:
        from hybrid_decode import capture_hybrid

        captures = capture_hybrid(output, script, args, frame_indices)
        capture_end = perf_counter()
    else:
        if args.native_decode_dispatch:
            from hybrid_decode import dispatch_config

            install = Path(__file__).with_name("install_decode_dispatch.js").read_text(encoding="utf-8")
            script += install.replace("X5_DISPATCH_CONFIG", json.dumps(dispatch_config(args)))
        captures = run_capture(output, script, args.accel, frame_indices, args.video, flowstate=args.flowstate,
                               source_quality=args.source_quality)
        capture_end = perf_counter()
        if args.native_decode_dispatch:
            decoded = [row["decoders"] for row in captures if row["record"] == "native-decode"]
            expected = [{"track": track, "input": 12084, "output": 12084, "cpu": 0, "native": 12084,
                         "forwarded": 0, "discarded": 0, "upload": None} for track in (0, 1)]
            if decoded != [expected]:
                raise RuntimeError(f"Incomplete X5 native decoder coverage: {decoded}")
            print("Dispatched 12084 HEVC frames per lens on native reader threads")
    if args.flowstate and args.cuda_render:
        states = [row for row in captures if row["record"] == "flowstate"]
        if len(states) != 1 or states[0]["frames"] != 12084 or not 0 < states[0]["changes"] < 12084:
            raise RuntimeError(f"Missing or static FlowState projection on the X5 sample: {states}")
        state = dict(states[0], mapper="sdk")
        if args.cuda_flowstate_map:
            stats = [row for row in captures if row["record"] == "flowstate-maps"]
            compared = 24168 if args.verify_flowstate_maps else 0
            if stats != [dict(record="flowstate-maps", maps=24168, compared=compared)]:
                raise RuntimeError(f"Incomplete CUDA FlowState map generation: {stats}")
            state.update(mapper="verify" if compared else "cuda", maps=24168, compared=compared)
            print(f"Computed 24168 CUDA FlowState maps, compared {compared} with SDK")
        (output / "flowstate.json").write_text(json.dumps(state) + "\n", encoding="utf-8")
        print(f"FlowState projected 12084 frames with {states[0]['changes']} rotation changes")
    if args.async_encoder_hashes:
        unpack = unpack_native_encoder if args.native_encoder_dispatch else unpack_encoder_digests
        captures = unpack(captures, 12085)
        workers = [row for row in captures if row["record"] == "encoder-hash-worker"]
        dumps = sum(row["record"] == "encoder" for row in captures)
        if (len(workers) != 1 or workers[0]["count"] != 12085 or workers[0]["waits"] != 12085 - dumps
                or workers[0]["hashNs"] <= 0 or workers[0]["waitNs"] < 0):
            raise RuntimeError(f"Incomplete background readbacks: {workers}")
        (output / "encoder-hash-worker.json").write_text(json.dumps(workers[0], indent=2) + "\n", encoding="utf-8")
    deltas = [row for row in captures if row["record"] == "map-deltas"]
    if deltas:
        full, partial, unchanged, chunks = (deltas[0][k] for k in ("full", "partial", "unchanged", "chunks"))
        if (len(deltas) != 1 or full < 1 or min(partial, unchanged) < 0 or full + partial + unchanged != 12084
                or not partial <= chunks <= partial * (399999 // 132)):
            raise RuntimeError(f"Incomplete stitch map delta coverage: {deltas}")
        transferred = full * 400000 + chunks * 132
        report = dict(deltas[0], uploadBytes=transferred, originalBytes=12084 * 400000)
        (output / "map-deltas.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Stitch maps uploaded {transferred} bytes with {partial} partial updates and {full} full uploads")
    if args.tbb_threads:
        limits = [row for row in captures if row["record"] == "tbb-limit"]
        if (len(limits) != 1 or limits[0]["start"] != args.tbb_threads or limits[0]["end"] != args.tbb_threads
                or limits[0]["restored"] != limits[0]["original"]):
            raise RuntimeError(f"Invalid TBB parallelism during export: {limits}")
        (output / "tbb-limit.json").write_text(json.dumps(limits[0], indent=2) + "\n", encoding="utf-8")
        print(f"SDK TBB parallelism limited to {args.tbb_threads}, restored to {limits[0]['restored']}")
    if args.native_draw_dispatch:
        draws = [row for row in captures if row["record"] == "native-draw"]
        if len(draws) != 1 or draws[0]["hostFills"] != 12084 or not 0 <= draws[0]["reused"] < 12084:
            raise RuntimeError(f"Incomplete native intermediate readback bypass: {draws}")
        (output / "native-draw.json").write_text(json.dumps(draws[0], indent=2) + "\n", encoding="utf-8")
        print(f"Filled {draws[0]['hostFills']} intermediate frames without CUDA readback, "
              f"reused {draws[0]['reused']} sets of host planes")
    if args.decode_ahead:
        ahead = [row for row in captures if row["record"] == "decoder-ahead"]
        if sorted(row["track"] for row in ahead) != [0, 1] or any(
                not 1 <= row["peak"] <= args.decode_ahead for row in ahead):
            raise RuntimeError(f"Incomplete read-ahead coverage: {ahead}")
        for row in ahead:
            print(f"NVDEC track {row['track']} queued up to {row['peak']} frames, "
                  f"reader waited {row['waitNs'] / 1e9:.3f} s")
    if args.nvdec_devices:
        from hybrid_decode import verify_nvdec_lanes
        verify_nvdec_lanes(args, captures, output)
    if args.discard_unused_video_track:
        verify_discarded_video_tracks(row for row in captures if row["record"] == "discard-unused-video")
    if args.nvenc_surfaces:
        verify_nvenc_queue(captures, args.nvenc_surfaces)
    if args.native_nvenc:
        reports = [row for row in captures if row["record"] == "native-nvenc"]
        if (len(reports) != 1 or reports[0]["submitted"] != 12085 or reports[0]["packets"] != 12085
                or reports[0]["bytes"] <= 0 or reports[0]["closed"] != 1
                or reports[0]["inputWaits"] != (12085 if args.nvenc_events else 0)
                or (args.nvenc_tuning and reports[0].get("tuning") != args.nvenc_tuning)
                or not 24 <= reports[0]["buffers"] <= 12084):
            raise RuntimeError(f"Incomplete native CUDA encoder coverage: {reports}")
        (output / "native-nvenc.json").write_text(json.dumps(reports[0], indent=2) + "\n", encoding="utf-8")
        print(f"Native NVENC encoded 12085 pictures using {reports[0]['buffers']} CUDA addresses")
    if args.cuda_fds_graph_library:
        stats = [record for record in captures if record["record"] == "fds-graph"]
        if len(stats) != 1 or stats[0]["graphs"] <= 0 or stats[0]["graphErrors"]:
            raise RuntimeError(f"CUDA FDS graph replay failed: {stats}")
        stats = stats[0]
        print(f"Replayed {stats['kernels']} FDS kernels in {stats['graphs']} CUDA graphs "
              f"with {stats['updates']} node updates and {stats['fallbackKernels']} fallback kernels")
    if args.cuda_weight_rows_library:
        stats = [record for record in captures if record["record"] == "weight-rows"]
        if stats != [{"record": "weight-rows", "updates": 24172}]:
            raise RuntimeError(f"Incomplete CUDA FDS work-row coverage: {stats}")
        print(f"Propagated {stats[0]['updates']} FDS work-row masks on CUDA")
    if args.cuda_seam_prefetch:
        stats = [record for record in captures if record["record"] == "seam-prefetch"]
        if len(stats) != 1 or not 0 < stats[0]["used"] <= stats[0]["submitted"]:
            raise RuntimeError(f"CUDA seam prefetch did not supply any frames: {stats}")
        print(f"Prefetched {stats[0]['submitted']} seam pairs, consumed {stats[0]['used']}")
        if args.cuda_seam_match:
            matches = [row for row in captures if row["record"] == "live-intensity"]
            if len(matches) != 1:
                raise RuntimeError(f"Missing live seam matching report: {matches}")
            match = matches[0]
            if (match["calls"] != 12084 or not 0 < match["used"] <= stats[0]["used"] or
                    match["erosions"] != 12083 or not 0 <= match["maskHits"] < match["erosions"]):
                raise RuntimeError(f"Unexpected live seam matching coverage: {match}")
            print(f"Matched {match['used']} of {match['calls']} seam pairs ahead, "
                  f"reused {match['maskHits']} of {match['erosions']} belt masks")
    if args.cuda_flow_ahead:
        reports = [row for row in captures if row["record"] == "flow-ahead"]
        if len(reports) != 1:
            raise RuntimeError(f"Missing flow lookahead report: {reports}")
        report = reports[0]
        if (report["calls"] != 12084 or report["blends"] != 12084 or
                not 0 < report["ahead"] <= 12082 or not 0 <= report["ready"] <= report["ahead"]):
            raise RuntimeError(f"Unexpected flow lookahead coverage: {report}")
        (output / "flow-ahead.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
        print(f"Flow started early on {report['ahead']} frames, ready on {report['ready']}, "
              f"waited {report['waitNs'] / 1e9:.3f} s")
    if args.inverse_search:
        inverse = [record for record in captures if record["record"] == "inverse-search"]
        if not inverse or any(record["status"] != 0 for record in inverse):
            raise RuntimeError("No successful inverse-search trace")
        with (output / "inverse-search.jsonl").open("w", encoding="utf-8") as trace:
            for record in inverse:
                trace.write(json.dumps(record) + "\n")
    native_median = [record for record in captures if record["record"] == "native-median-in-cuda-run"]
    if native_median:
        raise RuntimeError(f"Unreplaced median calls: {len(native_median)}; first {native_median[0]}")
    if args.cuda_flow_transfer_library:
        kind = "encoder-hash" if args.encoder_hashes else "encoder"
        last = next((row for row in reversed(captures) if row["record"] == kind), {})
        if last.get("ordinal") != 12084 or last.get("cudaFlowTransfers") != {"uploads": 12084, "downloads": 12084}:
            raise RuntimeError(f"Incomplete CUDA optical-flow transfer coverage: {last}")
        compact = last.get("cudaCompactFlowTransfers")
        expected_downloads = 12084 - len(range(0, 12084, 30)) if args.cuda_sphere_maps == "apply" else 0
        if args.cuda_sphere_maps:
            reports = [row for row in captures if row["record"] == "line-sphere"]
            if reports != [dict(record="line-sphere", left=12084, right=12084,
                                verify=args.cuda_sphere_maps == "verify")] or not compact:
                raise RuntimeError(f"Incomplete CUDA line-to-sphere coverage: {reports}")
            (output / "line-sphere.json").write_text(json.dumps(reports[0]) + "\n", encoding="utf-8")
            print(f"CUDA line-to-sphere maps ({args.cuda_sphere_maps}), 12084 pairs, "
                  f"{compact['downloads']} compact downloads")
        if compact:
            if compact.get("mappedUploads", 0) not in (0, compact["uploads"]):
                raise RuntimeError(f"Inconsistent CUDA mapped upload count: {compact}")
            if compact["downloads"] != expected_downloads or not 0 <= compact["uploads"] < 12084:
                raise RuntimeError(f"Invalid compact flow transfers in continuous export: {compact}")
            print(f"Used luma and blend bands for {compact['uploads']} of 12084 flow uploads")
    if args.encoder_hashes:
        hashes = [record for record in captures if record["record"] == "encoder-hash"]
        if (not hashes or any(entry["ordinal"] != ordinal or entry["sendStatus"] != 0
                              for ordinal, entry in enumerate(hashes))):
            raise RuntimeError("Encoder hash trace is empty or discontinuous")
        if args.cuda_median_library and hashes[-1].get("cudaMedianCalls") != 2 * (len(hashes) + 1):
            raise RuntimeError(f"Incomplete CUDA RunC2 coverage: {hashes[-1]}")
        if args.cuda_inverse_pair and (hashes[-1].get("cudaInversePairs") != 4 * (len(hashes) + 1)
                                       or hashes[-1]["cudaInverseSplits"]):
            raise RuntimeError(f"Unexpected CUDA inverse search coverage: {hashes[-1]}")
        if args.cuda_render and hashes[-1]["cudaRender"] != expected_render:
            raise RuntimeError(f"Incomplete CUDA render coverage: {hashes[-1]}")
        if args.cuda_render_bypass and hashes[-1].get("cudaRenderBypass") != {
                "stitch": 12084, "plane": 12085, "draws": 24169}:
            raise RuntimeError(f"Incomplete original render bypass: {hashes[-1]}")
        with (output / "encoder-hashes.jsonl").open("w", encoding="utf-8") as manifest:
            for record in hashes:
                manifest.write(json.dumps(record) + "\n")
    if args.flow:
        kinds = {"texture-frame", "stitch-frame", "encoder-time", "median-init", "median"}
        flow = [record for record in captures if record["record"] in kinds | {"median-inactive-rows"}]
        if not kinds.issubset(record["record"] for record in flow):
            raise RuntimeError("Missing one or more flow timeline boundaries")
        with (output / "flow.jsonl").open("w", encoding="utf-8") as timeline:
            for record in flow:
                timeline.write(json.dumps(record) + "\n")
    encoder = [capture for capture in captures if capture.get("record") == "encoder"]
    plane = [capture for capture in captures if capture.get("record") == "plane"]
    captures = [capture for capture in captures if capture.get("record") == "draw"]
    if args.encoder:
        if not encoder:
            raise RuntimeError("No encoder inputs captured")
        for record in encoder:
            destination = output / f"{record['prefix']}.json"
            destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            if record["sendStatus"] < 0 or any(
                    (output / plane["name"]).stat().st_size != plane["bytes"] for plane in record["planes"]):
                raise RuntimeError(f"Incomplete encoder input; see {destination}")
            print(destination)
        if args.cuda_median_library and not args.encoder_hashes:
            if encoder[-1]["ordinal"] != 12084 or encoder[-1].get("cudaMedianCalls") != 24172:
                raise RuntimeError(f"Incomplete CUDA RunC2 coverage: {encoder[-1]}")
        if args.cuda_inverse_pair and not args.encoder_hashes:
            if (encoder[-1]["ordinal"] != 12084 or encoder[-1].get("cudaInversePairs") != 48344
                    or encoder[-1]["cudaInverseSplits"]):
                raise RuntimeError(f"Unexpected CUDA inverse search coverage: {encoder[-1]}")
        if args.cuda_render and not args.encoder_hashes:
            if encoder[-1]["ordinal"] != 12084 or encoder[-1]["cudaRender"] != expected_render:
                raise RuntimeError(f"Incomplete CUDA render coverage: {encoder[-1]}")
            if args.cuda_render_bypass and encoder[-1].get("cudaRenderBypass") != {
                    "stitch": 12084, "plane": 12085, "draws": 24169}:
                raise RuntimeError(f"Incomplete original render bypass: {encoder[-1]}")
    if len(captures) != len(frame_indices):
        raise RuntimeError(f"Expected {len(frame_indices)} stitch draws, got {len(captures)}")
    if args.video:
        if not (output / "stitched.mp4").stat().st_size:
            raise RuntimeError("Missing SDK video output")
        if [capture["drawOrdinal"] for capture in captures] != list(frame_indices):
            raise RuntimeError("Nonconsecutive SDK draws in the capture")
    else:
        found = {path.name for path in (output / "frames").glob("*.png") if path.stat().st_size}
        if found != {f"{index}.png" for index in frame_indices}:
            raise RuntimeError(f"Unexpected exported frame indices: {sorted(found)}")
    if args.plane and [capture["drawOrdinal"] for capture in plane] != list(frame_indices):
        raise RuntimeError(f"Unexpected downstream draw ordinals: {[capture['drawOrdinal'] for capture in plane]}")
    for capture in captures + plane:
        destination = output / f"{capture['prefix']}.json"
        destination.write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")
        suffix = f"{args.probe}.float4" if args.probe else "output.rgba"
        pixels = output / f"{capture['prefix']}-{suffix}"
        _, _, width, height = capture["viewport"]
        status = capture["probeStatus"] if args.probe else capture
        for name, texture in capture["textures"].items():
            if texture.get("error"):
                raise RuntimeError(f"Incomplete texture capture for {name}; see {destination}")
        if (capture["drawError"] or status.get("framebufferStatus") != 0x8cd5
                or status.get("readError") != 0 or not pixels.is_file()
                or pixels.stat().st_size != width * height * (16 if args.probe else 4)):
            raise RuntimeError(f"Incomplete pixel capture; see {destination}")
        if args.decoder_inputs and capture["record"] == "draw":
            compare_decoder_textures(output, capture)
        print(destination)

    if live_replacement:
        finished = perf_counter()
        phases = dict(prepare=capture_start - started, capture=capture_end - capture_start,
                      verifyAndWrite=finished - capture_end, total=finished - started)
        report = {"seconds": phases, "includedInPrepare": timings}
        (output / "capture-phases.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
