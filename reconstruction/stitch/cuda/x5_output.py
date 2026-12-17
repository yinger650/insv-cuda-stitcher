"""The two export profiles supported by the fixed X5 fixture."""
import json
from pathlib import Path
import subprocess


DEFAULT_SIZE = (1920, 960)
SOURCE_SIZE = (5760, 2880)


def source_bitrate(source: Path) -> int:
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=width,height,codec_name,avg_frame_rate,bit_rate", "-of", "json", str(source),
    ]))
    streams = info["streams"]
    if len(streams) != 2 or any(
            (s["width"], s["height"], s["codec_name"], s["avg_frame_rate"]) !=
            (2880, 2880, "hevc", "60000/1001") or int(s.get("bit_rate", 0)) <= 0
            for s in streams):
        raise ValueError("Expected two X5 HEVC 2880x2880/59.94 tracks with known bitrates")
    return sum(int(s["bit_rate"]) for s in streams)


def source_options(source: Path, video: bool) -> list[str]:
    width, height = SOURCE_SIZE
    args = ["-output_size", f"{width}x{height}"]
    if video:
        # MediaSDKTest's implicit bitrate only accounts for the first lens.
        args.extend(["-enable_h265_encoder", "-bitrate", str(source_bitrate(source))])
    return args


def verify_source_output(directory: Path, source: Path) -> None:
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=width,height,codec_name,avg_frame_rate,nb_frames,bit_rate",
        "-of", "json", str(directory / "stitched.mp4"),
    ]))
    stream, = info["streams"]
    target = source_bitrate(source)
    log = (directory / "sdk.log").read_text(encoding="utf-8", errors="replace")
    if ((stream["width"], stream["height"]) != SOURCE_SIZE
            or stream["codec_name"] != "hevc" or stream["avg_frame_rate"] != "60000/1001"
            or int(stream["nb_frames"]) != 12085 or "Open FFmpegEncoder:hevc_nvenc" not in log
            or f"width 5760 height 2880 bitrate {target} " not in log):
        raise ValueError(f"Unexpected X5 output configuration in {directory}")
    actual = int(stream["bit_rate"])
    print(f"{directory.name} HEVC 5760x2880, 60000/1001 fps, target {target} bps, "
          f"measured {actual} bps ({actual / target - 1:+.3%})")
    console = directory / "sdk-output.log"
    if console.is_file():
        with console.open("rb") as trace:
            trace.seek(max(0, console.stat().st_size - 4096))
            tail = trace.read().decode(errors="replace")
        for message in ("free(): invalid pointer", "corrupted double-linked list"):
            if message in tail:
                print(f"Warning: {directory.name} SDK process reported {message} during shutdown.")
