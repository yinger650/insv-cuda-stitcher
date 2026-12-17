#!/usr/bin/env python3
"""Capture the SDK's CV_32FC2 inputs and CV_32FC4 output on three X5 frames."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

import frida

from x5_output import source_options


CAPTURE = r"""
const out = OUTPUT_DIR;
const sdk = Process.getModuleByName('libMediaSDK.so');
const merge = sdk.getExportByName('_ZN9arvrender10MergeUVMapERKN2cv3MatES3_Pf');
let count = 0;

// libMediaSDK 3.1.5 Linux x86-64 cv::Mat fields read by MergeUVMap.
function mat(object) {
    return {
        type: object.readU32() & 4095,
        rows: object.add(8).readS32(),
        cols: object.add(12).readS32(),
        data: object.add(16).readPointer(),
        pitch: object.add(72).readPointer().readU64().toNumber(),
    };
}

function dumpRows(file, source) {
    for (let y = 0; y < source.rows; ++y) {
        file.write(source.data.add(y * source.pitch).readByteArray(source.cols * 8));
    }
}

Interceptor.attach(merge, {
    onEnter(args) {
        if (count >= 3) return;
        const a = mat(args[0]), b = mat(args[1]);
        if (a.type !== 13 || b.type !== 13 || a.rows !== b.rows || a.cols !== b.cols ||
            a.rows <= 0 || a.cols <= 0 || a.rows * a.cols > 2000000 ||
            a.pitch < a.cols * 8 || b.pitch < b.cols * 8 ||
            a.data.isNull() || b.data.isNull() || args[2].isNull()) return;
        this.path = `${out}/merge-${++count}.bin`;
        this.output = args[2];
        this.bytes = a.rows * a.cols * 16;
        this.file = new File(this.path, 'wb');
        this.file.write(new Uint32Array([a.cols, a.rows]).buffer);
        dumpRows(this.file, a);
        dumpRows(this.file, b);
    },
    onLeave() {
        if (!this.file) return;
        this.file.write(this.output.readByteArray(this.bytes));
        this.file.close();
        send({ path: this.path, bytes: 8 + 2 * this.bytes });
    },
});
"""


DEFAULT_FRAMES = (600, 3000, 9000)
ROOT = Path(__file__).resolve().parents[3]
SDK_DIR = Path(os.environ.get("X5_SDK_DIR", ROOT / "extracted/deb_root/opt/MediaSDK-3.1.5-linux")).expanduser().resolve()
SDK_LIBRARY = SDK_DIR / "lib/libMediaSDK.so"
SAMPLE_SOURCE = Path(os.environ.get("X5_INPUT", ROOT / "insv_samples/x5.insv")).expanduser().resolve()
SDK_SHA256 = "e3d3702e14a94e46407571b35428efe6b49338d37209dd60a985f240ba3bf871"
REPLAY_SDK_IDENTITY = "X5_REPLAY_SDK_IDENTITY"


def sdk_identity(stat):
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"


def verify_sdk(expected=None):
    with SDK_LIBRARY.open("rb") as binary:
        identity = sdk_identity(os.fstat(binary.fileno()))
        if expected != identity and hashlib.file_digest(binary, "sha256").hexdigest() != SDK_SHA256:
            raise ValueError("SDK build differs from the binary used to verify the X5 hooks")
        if sdk_identity(SDK_LIBRARY.stat()) != identity:
            raise ValueError("SDK binary changed during verification")
    return identity


def discard_unused_video_track_script():
    source = Path(__file__).with_name("discard_unused_video_track.js").read_text(encoding="utf-8")
    return source.replace("DISCARD_UNUSED_VIDEO_SOURCE", json.dumps(str(SAMPLE_SOURCE)))


def verify_discarded_video_tracks(records):
    tracks = sorted((row["kept"], row["discarded"]) for row in records)
    if tracks != [(0, 1), (1, 0)]:
        raise RuntimeError(f"Incomplete unused video track filtering: {tracks}")


def run_capture(output, capture_script, accel="cpu", frame_indices=DEFAULT_FRAMES, video=False, cancellable=False,
                on_record=None, check_running=None, *, flowstate=False, source_quality=False):
    sdk_bin = SDK_LIBRARY.parent.parent / "bin"
    output = output.resolve()
    output.mkdir()
    command = [str(sdk_bin / "MediaSDKTest"), "-inputs", str(SAMPLE_SOURCE)]
    if flowstate:
        command.append("-enable_flowstate")
    if source_quality:
        command.extend(source_options(SAMPLE_SOURCE, video))
    if video:
        command += ["-output", str(output / "stitched.mp4")]
    else:
        frames = output / "frames"
        frames.mkdir()
        command += ["-image_sequence_dir", str(frames), "-image_type", "png",
                    "-export_frame_index", "-".join(map(str, frame_indices))]
    command += ["-image_processing_accel", accel, "--log_level", "info", "--log_file", str(output / "sdk.log")]
    gpu_uuid = os.environ.get("X5_CAPTURE_GPU")
    if gpu_uuid is not None:
        binding_script = Path(__file__).with_name("bind_sdk_gpu.js").read_text(encoding="utf-8")
        capture_script = binding_script.replace("CAPTURE_GPU_UUID", json.dumps(gpu_uuid)) + capture_script
    device = frida.get_local_device()
    finished = threading.Event()
    wake = threading.Event()
    captures = []
    errors = []
    def cancel(_signum, _frame):
        raise InterruptedError("SDK capture cancelled")

    previous = signal.signal(signal.SIGTERM, cancel) if cancellable else None
    pid = None
    try:
        env = {"CUDA_VISIBLE_DEVICES": gpu_uuid} if gpu_uuid is not None else None
        pid = device.spawn(command, cwd=str(sdk_bin), env=env, stdio="pipe")
        with (output / "sdk-output.log").open("wb", buffering=0) as log:
            def on_output(source_pid, _fd, data):
                if source_pid == pid and data:
                    log.write(data)

            def on_message(message, _data):
                if message["type"] == "send":
                    record = message["payload"]
                    if isinstance(record, dict) and record.get("record") == "native-encoder":
                        record["data"] = _data
                    captures.append(record)
                    if on_record is not None:
                        try:
                            on_record(record)
                        except Exception as error:
                            errors.append(error)
                            wake.set()
                else:
                    errors.append(message)
                    if message["type"] == "error":
                        print(message.get("stack", message.get("description")), file=sys.stderr, flush=True)
                    if cancellable or message["type"] == "error":
                        wake.set()

            device.on("output", on_output)
            try:
                session = device.attach(pid)

                def on_detached(_reason, crash):
                    if crash is not None:
                        errors.append({"sdkCrash": crash.summary})
                    finished.set()
                    wake.set()

                session.on("detached", on_detached)
                script = session.create_script(capture_script.replace("OUTPUT_DIR", json.dumps(str(output))))
                script.on("message", on_message)
                script.load()
                device.resume(pid)
                # Full-size per-frame NV12 hashing reads back about 300 GB.
                timeout = (900 if source_quality else 300) if video else 90
                if check_running is not None:
                    deadline = time.monotonic() + timeout
                    while not wake.wait(timeout=0.1):
                        check_running()
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"SDK did not exit within {timeout} seconds")
                elif not wake.wait(timeout=timeout):
                    raise TimeoutError(f"SDK did not exit within {timeout} seconds")
            finally:
                device.off("output", on_output)
    finally:
        if pid is not None and not finished.is_set():
            try:
                device.kill(pid)
            except frida.ProcessNotFoundError:
                pass
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    if errors:
        raise RuntimeError(f"Capture errors: {errors}")
    if gpu_uuid is not None:
        bound_devices = {row["uuid"] for row in captures if row.get("record") == "capture-gpu-binding"}
        if bound_devices != {gpu_uuid}:
            raise RuntimeError(f"SDK did not initialize EGL on the requested GPU: {gpu_uuid}")
        (output / "gpu-binding.json").write_text(json.dumps({"uuid": gpu_uuid}) + "\n", encoding="utf-8")
        captures = [row for row in captures if row.get("record") != "capture-gpu-binding"]
    return captures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for fixtures and SDK output")
    args = parser.parse_args()
    output = args.output.resolve()
    captures = run_capture(output, CAPTURE)
    frames = output / "frames"
    if len(captures) != len(DEFAULT_FRAMES) or not all(
            (frames / f"{i}.png").stat().st_size for i in DEFAULT_FRAMES):
        raise RuntimeError(f"Incomplete SDK capture: {captures}")
    for capture in captures:
        path = Path(capture["path"])
        if path.stat().st_size != capture["bytes"]:
            raise RuntimeError(f"Truncated fixture: {path}")
        print(path)


if __name__ == "__main__":
    main()
