#!/usr/bin/env python3
"""Validate renderer writes and readback through an encoder-owned CUDA IPC allocation."""

import argparse
from contextlib import contextmanager
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
import subprocess
import sys
import time
import uuid


WIDTH, HEIGHT, PITCH = 1920, 960, 2048
ROWS = HEIGHT * 3 // 2
ALIGNMENT = 2 * 1024 * 1024
SLOT_BYTES = (PITCH * ROWS + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


class IpcHandle(ct.Structure):
    _fields_ = [("data", ct.c_ubyte * 64)]


def cuda(lib, name, *args):
    status = getattr(lib, name)(*args)
    if status:
        error = ct.c_char_p()
        lib.cuGetErrorName(status, ct.byref(error))
        detail = error.value.decode() if error.value else str(status)
        raise RuntimeError(f"{name} failed: {detail}")


@contextmanager
def selected_context(expected):
    lib = ct.CDLL("libcuda.so.1")
    cuda(lib, "cuInit", ct.c_uint(0))
    count = ct.c_int()
    cuda(lib, "cuDeviceGetCount", ct.byref(count))
    if count.value != 1:
        raise RuntimeError(f"Expected one visible CUDA device for {expected}")
    device = ct.c_int()
    cuda(lib, "cuDeviceGet", ct.byref(device), ct.c_int(0))
    identifier = (ct.c_ubyte * 16)()
    cuda(lib, "cuDeviceGetUuid", ct.byref(identifier), device)
    actual = f"GPU-{uuid.UUID(bytes=bytes(identifier))}"
    if actual.lower() != expected.lower():
        raise RuntimeError(f"Opened CUDA device {actual}, expected {expected}")
    context = ct.c_void_p()
    cuda(lib, "cuCtxCreate_v2", ct.byref(context), ct.c_uint(0), device)
    try:
        yield lib
    finally:
        cuda(lib, "cuCtxDestroy_v2", context)


def render_probe(library, worker, handle_hex, offset, seed):
    with selected_context(worker) as lib:
        handle = IpcHandle.from_buffer_copy(bytes.fromhex(handle_hex))
        address = ct.c_uint64()
        cuda(lib, "cuIpcOpenMemHandle_v2", ct.byref(address), handle, ct.c_uint(1))
        try:
            render = ct.CDLL(str(library)).x5_probe_sdk_ipc_frame
            render.restype = None
            render.argtypes = [ct.c_uint64, ct.c_uint, ct.c_void_p]
            local = ct.create_string_buffer(WIDTH * ROWS)
            render(address.value + offset, seed, local)
            print(json.dumps({"worker": worker, "sha256": hashlib.sha256(local).hexdigest()}), flush=True)
            # Keep the mapping open until all workers have finished their reads
            # and the owner has checked every slot.
            sys.stdin.read(1)
        finally:
            cuda(lib, "cuIpcCloseMemHandle", address)


def check_peers(library, encoder, workers):
    os.environ["CUDA_VISIBLE_DEVICES"] = encoder
    with selected_context(encoder) as lib:
        buffer = ct.c_uint64()
        size = SLOT_BYTES * len(workers)
        cuda(lib, "cuMemAlloc_v2", ct.byref(buffer), ct.c_size_t(size))
        children = []
        try:
            cuda(lib, "cuMemsetD8_v2", buffer, ct.c_ubyte(0xa5), ct.c_size_t(size))
            handle = IpcHandle()
            cuda(lib, "cuIpcGetMemHandle", ct.byref(handle), buffer)
            reports = {}
            with DefaultSelector() as ready:
                for index, worker in enumerate(workers):
                    command = [sys.executable, __file__, "render", str(library), worker, bytes(handle).hex(),
                               str(index * SLOT_BYTES), str(index + 1)]
                    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               env={**os.environ, "CUDA_VISIBLE_DEVICES": worker}, text=True)
                    children.append(process)
                    ready.register(process.stdout, EVENT_READ, (index, worker))
                deadline = time.monotonic() + 45
                while ready.get_map():
                    events = ready.select(max(0, deadline - time.monotonic()))
                    if not events:
                        raise RuntimeError("Timed out waiting for CUDA IPC probe workers")
                    for event, _mask in events:
                        index, worker = event.data
                        line = event.fileobj.readline()
                        if not line:
                            raise RuntimeError(f"CUDA IPC probe on {worker} exited before verifying a frame")
                        reports[index] = json.loads(line)
                        if reports[index].get("worker") != worker:
                            raise RuntimeError(f"Unexpected CUDA IPC probe report from {worker}")
                        ready.unregister(event.fileobj)

            storage = ct.create_string_buffer(PITCH * ROWS)
            for index, worker in enumerate(workers):
                device_slot = ct.c_uint64(buffer.value + index * SLOT_BYTES)
                cuda(lib, "cuMemcpyDtoH_v2", storage, device_slot, ct.c_size_t(len(storage)))
                pixels = b"".join(storage[row:row + WIDTH] for row in range(0, len(storage), PITCH))
                if hashlib.sha256(pixels).hexdigest() != reports[index].get("sha256"):
                    raise RuntimeError(f"Encoder GPU read different NV12 bytes from worker {worker}")
            for child in children:
                child.stdin.close()
            for child in children:
                if child.wait(timeout=10):
                    raise RuntimeError("A CUDA IPC probe worker failed to close its mapping")
            return {"encoder": encoder, "probes": [reports[index] for index in range(len(workers))]}
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()
            cuda(lib, "cuMemFree_v2", buffer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check")
    check.add_argument("library", type=Path)
    check.add_argument("encoder")
    check.add_argument("workers", nargs="+")
    render = actions.add_parser("render")
    render.add_argument("library", type=Path)
    render.add_argument("worker")
    render.add_argument("handle")
    render.add_argument("offset", type=int)
    render.add_argument("seed", type=int)
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    if args.action == "check":
        print(json.dumps(check_peers(library, args.encoder, args.workers)))
    else:
        render_probe(library, args.worker, args.handle, args.offset, args.seed)


if __name__ == "__main__":
    main()
