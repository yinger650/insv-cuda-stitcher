#!/usr/bin/env python3
"""Validate X5 compact CUDA checkpoints against dense v2 snapshots."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def load_archive(directory, versions):
    data = json.loads((directory / "fds-checkpoints.json").read_text(encoding="utf-8"))
    frames = data["frames"]
    if (data["version"] not in versions or not frames or frames != sorted(set(frames))
            or not all(isinstance(f, int) and 2 <= f < 12084 for f in frames)):
        raise ValueError(f"Invalid checkpoint manifest in {directory}")
    names = {f"fds-{f * 1001}-{role}.bin" for f in frames for role in ("-10", "10", "motion", "initial-flow")}
    if data["files"].keys() != names:
        raise ValueError(f"Incomplete checkpoint coverage in {directory}")

    def read(frame, role, size):
        name = f"fds-{frame * 1001}-{role}.bin"
        entry = data["files"][name]
        contents = (directory / name).read_bytes()
        if (entry["sourcePts"] != frame * 1001 or entry["file"] != name or
                entry["bytes"] != size or len(contents) != size or
                entry["sha256"] != hashlib.sha256(contents).hexdigest()):
            raise ValueError(f"Invalid checkpoint {directory / name}")
        return contents

    return frames, data["version"], read


def verify_restart(directory, frame, dense_digest, after, baseline):
    with (directory / f"cold-{frame}/fds-expanded-flow.json").open() as file:
        flow = json.load(file)
    if flow["sourcePts"] != frame * 1001 or flow["sha256"] != dense_digest:
        raise ValueError(f"Incorrect cold-start initial flow at frame {frame}")
    size = 1920 * 960 * 3 // 2
    raw = (directory / f"cold-{frame}/encoder.nv12").read_bytes()
    history = (directory / f"cold-{frame}/history.jsonl").read_text().splitlines()
    if len(raw) != 2 * size or len(history) != 2:
        raise ValueError(f"Expected two frames after restoring {frame}")
    for i, line in enumerate(history):
        row = json.loads(line)
        digest = hashlib.sha256(raw[i * size:(i + 1) * size]).hexdigest()
        if (row["sourcePts"] != (frame + i) * 1001 or digest != row["nv12"] or
                digest != baseline[frame + i]["sha256"]):
            raise ValueError(f"Different encoder input at frame {frame + i}")
    for role, size in (("-10", 532050), ("10", 532050), ("motion", 194400), ("initial-flow", 1036800)):
        path = directory / f"next-{frame}/fds-{(frame + 2) * 1001}-{role}.bin"
        if path.read_bytes() != after(frame + 2, role, size):
            raise ValueError(f"Different {role} state two frames after restoring {frame}")


def restart(args, directory, frame):
    render, geometry, flow, weights = args.restart
    relay = directory / f"next-{frame}"
    relay.mkdir()
    command = [
        sys.executable, Path(__file__).with_name("capture_stitch_history.py"), directory / f"cold-{frame}",
        str(frame), "2", "--cuda-replay", render, geometry, "--cuda-median-library", args.median_library,
        "--restore-fds-checkpoint", args.compact, str(frame), "--cuda-seam-luma", "bypass",
        "--cuda-seam-decode-events", "--cuda-flow-transfer-library", flow, "--cuda-weight-rows-library", weights,
        "--direct-map-upload", "--direct-encoder", "--async-render", "--discard-unused-video-track",
        "--relay-fds-checkpoint", relay, "--nv12-only", "--archive-nv12",
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("median_library", type=Path)
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--restart", nargs=4, type=Path, metavar=("RENDER", "GEOMETRY", "TRANSFER", "WEIGHTS"),
                       help="Start a fresh SDK process at each GOP and check its first two frames and next state")
    check.add_argument("--captures", type=Path, help="Verify existing cold-FRAME and next-FRAME data instead")
    parser.add_argument("--after-two", type=Path, help="Continuous v2 checkpoints two frames after each GOP")
    parser.add_argument("--encoder-hashes", type=Path, help="Continuous original SDK encoder-hashes.jsonl")
    args = parser.parse_args()
    frames, _, reference = load_archive(args.reference, (2,))
    actual, version, compact = load_archive(args.compact, (3, 4))
    if actual != frames:
        parser.error("Archive timelines differ")
    check_restart = bool(args.restart or args.captures)
    if version == 4 and not check_restart:
        parser.error("v4 drops transient data. Provide --restart or --captures to verify the next state")
    if check_restart:
        if not args.after_two or not args.encoder_hashes or any(f % 120 for f in frames):
            parser.error("Restart checks require GOP boundaries, --after-two and --encoder-hashes")
        from replay_stitch_shards import read_baseline
        schedule, _, after = load_archive(args.after_two, (2,))
        if schedule != [f + 2 for f in frames]:
            parser.error("After-two checkpoint timeline differs")
        baseline = read_baseline(args.encoder_hashes, 12084)
    expand = ctypes.CDLL(str(args.median_library.resolve(strict=True))).x5_expand_checkpoint_flow
    expand.argtypes = [ctypes.c_void_p] * 4
    expand.restype = None
    output = ctypes.create_string_buffer(1036800)
    for frame in frames:
        sides = []
        for role, size in (("-10", 532050), ("10", 532050), ("motion", 194400)):
            expected = reference(frame, role, size)
            if version == 4 and role != "motion":
                expected = expected[:129608] + expected[324008:486008] + expected[520658:]
            snapshot = compact(frame, role, len(expected))
            if snapshot != expected:
                raise ValueError(f"Changed {role} state at frame {frame}")
            if role != "motion":
                if struct.unpack_from("<f", snapshot, 4)[0] != float(role):
                    raise ValueError(f"Wrong flow direction at frame {frame}")
                sides.append(snapshot[8:8 + 30 * 540 * 8])
        dense = reference(frame, "initial-flow", 1036800)
        patches = compact(frame, "initial-flow", 9600)
        expected = b"".join(dense[row * 480:(row + 5) * 480] for row in (51, 1022, 1080 + 51, 1080 + 1022))
        if patches != expected:
            raise ValueError(f"Changed blend bands at frame {frame}")
        expand(*sides, patches, output)
        if output.raw != dense:
            raise ValueError(f"CUDA expansion differs at frame {frame}")
        if check_restart:
            digest = hashlib.sha256(dense).hexdigest()
            if args.captures:
                verify_restart(args.captures, frame, digest, after, baseline)
            else:
                with TemporaryDirectory(prefix="x5-cold-", dir="/dev/shm") as tmp:
                    restart(args, Path(tmp), frame)
                    verify_restart(Path(tmp), frame, digest, after, baseline)
    print(f"Verified all retained state and CUDA-expanded initial flows at {len(frames)} checkpoints")
    if check_restart:
        print(f"Verified {len(frames) * 2} encoder inputs and {len(frames)} complete subsequent states")


if __name__ == "__main__":
    main()
