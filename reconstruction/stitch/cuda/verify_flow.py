#!/usr/bin/env python3
"""Verify X5 stitch and encoder timing or replay the native RunC2 fixtures."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import subprocess


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def video_pts(path):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_packets", "-show_streams",
        "-show_entries", "packet=stream_index,pts:stream=index,time_base", "-of", "json", str(path),
    ]))
    tracks = {track["index"]: (Fraction(track["time_base"]), []) for track in data["streams"]}
    for packet in data["packets"]:
        tracks[packet["stream_index"]][1].append(int(packet["pts"]))
    return [(scale, sorted(pts)) for scale, pts in tracks.values()]


def verify_timeline(root, records, source):
    source_tracks = video_pts(source)
    require(len(source_tracks) == 2, "Expected two source video tracks")
    primary, secondary = ([base * pts for pts in track] for base, track in source_tracks)
    require(primary == secondary, "Source tracks have different presentation timestamps")
    for kind in ("texture-frame", "stitch-frame"):
        rows = sorted(records[kind], key=lambda row: row["ordinal"])
        require(len(rows) == len(primary), f"Unexpected number of {kind} records")
        for i, (row, expected) in enumerate(zip(rows, primary)):
            time = row["source"]
            actual = Fraction(str(time["ticks"])) / int(time["timebase"])
            require(row["accepted"] and row["ordinal"] == i and actual == expected,
                    f"{kind} source mismatch at ordinal {i}")
    outputs = video_pts(root / "stitched.mp4")
    require(len(outputs) == 1, "Expected one output video track")
    output_base, output_pts = outputs[0]
    encoder = sorted(records["encoder-time"], key=lambda row: row["ordinal"])
    require(len(encoder) == len(output_pts), "Unexpected number of encoder frames")
    for i, (row, pts) in enumerate(zip(encoder, output_pts)):
        require(row["sendStatus"] == 0 and row["ordinal"] == i and int(row["pts"]) == pts,
                f"Encoder to mux PTS mismatch at ordinal {i}")
    output = [output_base * pts for pts in output_pts]
    require(output[:len(primary)] == primary, "Encoder to source PTS mismatch")
    trailing = output[len(primary):]
    require(len(trailing) == 1 and trailing[0] == primary[-1] + (primary[-1] - primary[-2]),
            "Expected one extra encoder frame, one frame interval after the last source frame")
    print(f"{len(primary)} source frame pairs match both SDK stages and encoder PTS; "
          f"tail encoder PTS {output_pts[-1]} at {float(trailing[0]):.6f}s, without a stitch call")


def verify_median(root, records, executable):
    configurations = sorted(records["median-init"], key=lambda row: row["id"])
    require([entry["id"] for entry in configurations] == [0, 1], "Expected two median filters")
    histories = [sorted((entry for entry in records["median"] if entry["id"] == band),
                        key=lambda entry: entry["call"]) for band in (0, 1)]
    calls = len(histories[0])
    require(calls > 0 and len(histories[1]) == calls, "The two median bands have different fixture counts")
    require([entry["ordinal"] for entry in histories[0]] == [entry["ordinal"] for entry in histories[1]],
            "The two median bands refer to different stitch frames")
    dimensions = ("width", "height", "stride")
    shape = [histories[0][0][key] for key in dimensions]
    for config, history in zip(configurations, histories):
        require(config["window"] == 3 and config["dimensions"] == shape[:2],
                "Unsupported median configuration")
        for step, entry in enumerate(history):
            name = f"median-{config['id']}-{step}"
            require(entry["call"] == step and entry["prefix"] == name and entry["source"] is not None
                    and entry["caller"] == "0x6abab67"
                    and [entry[key] for key in dimensions] == shape, f"Invalid or missing fixture {name}")
            mask = (root / f"{name}-rows.bin").read_bytes()
            require(len(mask) == shape[1] and all(mask), f"Inactive rows in {name}")
    args = [*shape, calls]
    for config in configurations:
        args.extend(config[key] for key in ("origin", "scale", "bins"))
    return subprocess.run([str(executable.resolve()), str(root), *map(str, args)], check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--source", type=Path, help="Verify the whole SDK timeline against this INSV")
    parser.add_argument("--median-verifier", type=Path,
                        help="Replay the all-active three-sample filter on CUDA")
    args = parser.parse_args()
    if not (args.source or args.median_verifier):
        parser.error("Select --source, --median-verifier or both")
    try:
        data = defaultdict(list)
        with (args.capture / "flow.jsonl").open(encoding="utf-8") as timeline:
            for line in timeline:
                record = json.loads(line)
                data[record["record"]].append(record)
        if args.source:
            verify_timeline(args.capture, data, args.source)
        if args.median_verifier:
            return verify_median(args.capture, data, args.median_verifier)
    except (IndexError, KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
