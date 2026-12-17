#!/usr/bin/env python3
"""Replay native FDS inputs and compare paired and separate CUDA launches."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import struct
import sys

from build_inverse_pair import PROFILES, VARIANTS
from verify_flow import require


class Driver:
    def __init__(self):
        lib = ct.CDLL("libcuda.so.1")
        self.lib = lib
        ptr, ulong, uint, integer = ct.c_void_p, ct.c_uint64, ct.c_uint, ct.c_int
        self.bind("cuInit", uint)
        self.bind("cuDeviceGet", ct.POINTER(integer), integer)
        self.bind("cuCtxCreate_v2", ct.POINTER(ptr), uint, integer)
        self.bind("cuCtxDestroy_v2", ptr)
        self.bind("cuCtxSynchronize")
        self.bind("cuModuleLoad", ct.POINTER(ptr), ct.c_char_p)
        self.bind("cuModuleGetFunction", ct.POINTER(ptr), ptr, ct.c_char_p)
        self.bind("cuMemAlloc_v2", ct.POINTER(ulong), ct.c_size_t)
        self.bind("cuMemFree_v2", ulong)
        self.bind("cuMemcpyHtoD_v2", ulong, ptr, ct.c_size_t)
        self.bind("cuMemcpyDtoH_v2", ptr, ulong, ct.c_size_t)
        self.bind("cuLaunchKernel", ptr, *([uint] * 7), ptr, ct.POINTER(ptr), ptr)
        self.bind("cuEventCreate", ct.POINTER(ptr), uint)
        self.bind("cuEventRecord", ptr, ptr)
        self.bind("cuEventSynchronize", ptr)
        self.bind("cuEventElapsedTime", ct.POINTER(ct.c_float), ptr, ptr)
        self.bind("cuEventDestroy_v2", ptr)
        self.bind("cuStreamCreate", ct.POINTER(ptr), uint)
        self.bind("cuStreamWaitEvent", ptr, ptr, uint)
        self.bind("cuStreamDestroy_v2", ptr)

    def bind(self, name, *types):
        function = getattr(self.lib, name)
        function.argtypes = types
        function.restype = ct.c_int

        def call(*args):
            status = function(*args)
            if status:
                raise RuntimeError(f"{name} failed with CUDA status {status}")

        setattr(self, name, call)

    def load(self, path):
        module = ct.c_void_p()
        self.cuModuleLoad(ct.byref(module), bytes(path))
        address, size = ct.c_uint64(), ct.c_size_t()
        lookup = self.lib.cuModuleGetGlobal_v2
        lookup.argtypes = [ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_size_t), ct.c_void_p, ct.c_char_p]
        status = lookup(ct.byref(address), ct.byref(size), module, b"x5_inverse_wavefront")
        require(status in (0, 500), f"cuModuleGetGlobal failed with CUDA status {status}")
        self.wavefront = status == 0
        if self.wavefront:
            require(size.value == 4, "Unexpected wavefront marker")
            print("Testing wavefront scheduling and single-warp fallback")
        return module

    def function(self, module, name):
        result = ct.c_void_p()
        self.cuModuleGetFunction(ct.byref(result), module, name.encode())
        return result

    @contextmanager
    def stream(self):
        stream = ct.c_void_p()
        self.cuStreamCreate(ct.byref(stream), 1)
        try:
            yield stream
        finally:
            self.cuStreamDestroy_v2(stream)

    @contextmanager
    def event(self, flags=0):
        event = ct.c_void_p()
        self.cuEventCreate(ct.byref(event), flags)
        try:
            yield event
        finally:
            self.cuEventDestroy_v2(event)

    def measure(self, launch, restore, streams=()):
        with ExitStack() as cleanup:
            start, stop = [cleanup.enter_context(self.event()) for _ in range(2)]
            completed = [cleanup.enter_context(self.event(2)) for _ in streams]
            repeats = 64
            restore()
            self.cuEventRecord(start, None)
            for stream in streams:
                self.cuStreamWaitEvent(stream, start, 0)
            for _ in range(repeats):
                launch()
            for stream, event in zip(streams, completed, strict=True):
                self.cuEventRecord(event, stream)
                self.cuStreamWaitEvent(None, event, 0)
            self.cuEventRecord(stop, None)
            self.cuEventSynchronize(stop)
            duration = ct.c_float()
            self.cuEventElapsedTime(ct.byref(duration), start, stop)
            return duration.value * 1000 / repeats


@dataclass
class Allocation:
    base: int
    device: int
    initial: bytes

    @property
    def size(self):
        return len(self.initial)


def snapshots(directory, launch, stage):
    paths = launch[stage]
    require(len(paths) == len(launch["allocations"]), "Missing allocation fixtures")
    for entry, name in zip(launch["allocations"], paths):
        require(Path(name).name == name, f"Invalid fixture filename {name}")
        data = (directory / name).read_bytes()
        require(len(data) == entry["bytes"], f"Truncated fixture {name}")
        yield int(entry["base"], 16), data


def launch_args(values, allocations):
    def relocate(value):
        pointer = int(value, 16)
        if not pointer:
            return 0
        for allocation in allocations:
            delta = pointer - allocation.base
            if 0 <= delta < allocation.size:
                return allocation.device + delta
        raise ValueError(f"Missing allocation for address {value}")

    encoded = []
    for i, value in enumerate(values):
        if isinstance(value, dict):
            blob = struct.pack("<3i4xQ", *value["fields"], relocate(value["data"]))
        elif isinstance(value, str):
            blob = struct.pack("<Q", relocate(value))
        elif i in (22, 23):
            blob = struct.pack("<2f", *value)
        elif i in (24, 31):
            blob = struct.pack("<f", value)
        elif 25 <= i <= 30:
            blob = struct.pack("<B", value)
        else:
            blob = struct.pack("<i", value)
        encoded.append(ct.create_string_buffer(blob))
    pointers = (ct.c_void_p * len(values))(*(ct.addressof(blob) for blob in encoded))
    return encoded, pointers


def validate_pair(forward, backward):
    phase = next(name for name, variant in VARIANTS.items() if variant in forward["kernel"])
    require("Fwd" in forward["kernel"] and "Bwd" in backward["kernel"]
            and VARIANTS[phase] in backward["kernel"] and len(forward["arguments"]) == 38
            and forward["grid"] == backward["grid"] and forward["block"] == backward["block"] == [32, 1, 1]
            and forward["sharedBytes"] == backward["sharedBytes"] == 0
            and forward["stream"] == backward["stream"] and forward["arguments"] == backward["arguments"]
            and forward["allocations"] == backward["allocations"], "Unsupported search pair")
    return phase


@contextmanager
def allocate_input(driver, directory, forward):
    allocations = []
    try:
        for base, initial in snapshots(directory, forward, "before"):
            target = ct.c_uint64()
            driver.cuMemAlloc_v2(ct.byref(target), len(initial))
            allocations.append(Allocation(base, target.value, initial))
        yield allocations
    finally:
        for buf in allocations:
            driver.cuMemFree_v2(buf.device)


def restore_input(driver, allocations):
    for buf in allocations:
        driver.cuMemcpyHtoD_v2(buf.device, buf.initial, buf.size)


def compare_output(driver, directory, allocations, oracle, description):
    for buf, (base, expected) in zip(allocations, snapshots(directory, oracle, "after"), strict=True):
        require(buf.base == base, "Fixture order changed")
        data = ct.create_string_buffer(buf.size)
        driver.cuMemcpyDtoH_v2(data, buf.device, buf.size)
        actual = data.raw
        if actual != expected:
            first = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
            raise ValueError(f"{description}: allocation {base:#x} differs at byte {first}")


WAVE_PATTERNS = ("random", "black", "white", "near-flat", "checkerboard")


def check_wave_inputs(driver, allocations, forward, pointers, separate, fused):
    """Exercise different matching costs and the multi-warp guard miss on the same allocations."""
    rng = random.Random(20251029)
    views = []
    for index in (3, 4):
        view = forward["arguments"][index]
        width, height, pitch = view["fields"]
        address = int(view["data"], 16)
        allocation = next(buf for buf in allocations if buf.base <= address < buf.base + buf.size)
        offset = address - allocation.base
        size = (height - 1) * pitch + width
        require(0 < width <= pitch and height > 0 and offset + size <= allocation.size,
                "Invalid luma texture extent")
        views.append((allocation.device + offset, allocation.initial[offset:offset + size], width, height, pitch))

    def make_textures(pattern):
        # Keep the SDK's padding. Flat and repeating patches exercise ties
        # between candidates that are unlikely on independent random images.
        for side, (address, initial, width, height, pitch) in enumerate(views):
            pixels = bytearray(initial)
            for y in range(height):
                if pattern == "random":
                    row = rng.randbytes(width)
                elif pattern == "checkerboard":
                    pair = b"\xff\x00" if (y + side) % 2 else b"\x00\xff"
                    row = (pair * ((width + 1) // 2))[:width]
                else:
                    level = {"black": 0, "white": 255, "near-flat": 127 + side}[pattern]
                    row = bytes([level]) * width
                pixels[y * pitch:y * pitch + width] = row
            yield address, bytes(pixels)

    def run(launch):
        restore_input(driver, allocations)
        for address, pixels in textures:
            driver.cuMemcpyHtoD_v2(address, pixels, len(pixels))
        launch()
        driver.cuCtxSynchronize()
        result = []
        for buf in allocations:
            data = ct.create_string_buffer(buf.size)
            driver.cuMemcpyDtoH_v2(data, buf.device, buf.size)
            result.append(data.raw)
        return result

    # Moving the cost threshold off the specialization profile must leave just
    # one warp running the generic implementation even with blockDim.y > 1.
    threshold = ct.c_float.from_address(pointers[24])
    saved = threshold.value
    try:
        for pattern in WAVE_PATTERNS:
            textures = list(make_textures(pattern))
            for value in (saved, 801.0):
                threshold.value = value
                require(run(separate) == run(fused), f"{pattern} search mismatch at threshold {value}")
    finally:
        threshold.value = saved


def replay(driver, module, directory, forward, backward, timing):
    phase = validate_pair(forward, backward)
    with allocate_input(driver, directory, forward) as allocations:
        encoded, pointers = launch_args(forward["arguments"], allocations)
        shape = (*forward["grid"], *forward["block"], forward["sharedBytes"])

        def restore():
            restore_input(driver, allocations)

        def launch(function, warps=1):
            driver.cuLaunchKernel(function, *shape[:4], warps, *shape[5:], None, pointers, None)

        def compare(oracle, description):
            driver.cuCtxSynchronize()
            compare_output(driver, directory, allocations, oracle, description)

        fwd = driver.function(module, forward["kernel"])
        bwd = driver.function(module, backward["kernel"])
        pair = driver.function(module, phase)
        restore()
        launch(fwd)
        compare(forward, "Original forward PTX versus live forward")
        launch(bwd)
        compare(backward, "Original backward PTX versus live backward")
        restore()
        launch(pair)
        compare(backward, "Fused pair versus live backward")
        warps = PROFILES[forward["grid"][0]][16] if driver.wavefront else 1
        if driver.wavefront:
            restore()
            launch(pair, warps)
            compare(backward, "Wavefront pair versus live backward")

        def separate():
            launch(fwd)
            launch(bwd)

        separate_us = driver.measure(separate, restore) if timing else 0
        pair_us = driver.measure(lambda: launch(pair, warps), restore) if timing else 0
        if driver.wavefront:
            check_wave_inputs(driver, allocations, forward, pointers, separate, lambda: launch(pair, warps))
        return sum(buf.size for buf in allocations), separate_us, pair_us


def replay_dual(driver, module, directory, sides, timing):
    (left, left_bwd), (right, right_bwd) = sides
    phase = validate_pair(left, left_bwd)
    require(validate_pair(right, right_bwd) == phase and left["grid"] == right["grid"]
            and left["grid"][1:] == [1, 1]
            and left["stream"] != right["stream"], "Seams must use the same search profile and separate streams")
    left_ranges = [(int(entry["base"], 16), entry["bytes"]) for entry in left["allocations"]]
    right_ranges = [(int(entry["base"], 16), entry["bytes"]) for entry in right["allocations"]]
    require(all(a + a_size <= b or b + b_size <= a for a, a_size in left_ranges for b, b_size in right_ranges),
            "The recorded seams share storage")
    with ExitStack() as cleanup:
        allocations = [cleanup.enter_context(allocate_input(driver, directory, fwd)) for fwd, _ in sides]
        # Retain the argument buffers for the driver pointers through each launch.
        arguments = [launch_args(fwd["arguments"], buffers) for (fwd, _), buffers in zip(sides, allocations, strict=True)]
        merged = (ct.c_void_p * 76)(*arguments[0][1], *arguments[1][1])
        streams = [cleanup.enter_context(driver.stream()) for _ in sides]
        join = cleanup.enter_context(driver.stream())
        ready = [cleanup.enter_context(driver.event(2)) for _ in sides]
        merged_done = cleanup.enter_context(driver.event(2))
        native = [driver.function(module, row["kernel"]) for row in (left, left_bwd)]
        paired = driver.function(module, phase)
        dual = driver.function(module, phase + "_dual")
        grid = left["grid"][0]

        def restore():
            for buffers in allocations:
                restore_input(driver, buffers)

        def launch_native():
            for function in native:
                for stream, (_, pointers) in zip(streams, arguments, strict=True):
                    driver.cuLaunchKernel(function, grid, 1, 1, 32, 1, 1, 0, stream, pointers, None)

        def launch_paired():
            for stream, (_, pointers) in zip(streams, arguments, strict=True):
                driver.cuLaunchKernel(paired, grid, 1, 1, 32, 1, 1, 0, stream, pointers, None)

        def launch_dual():
            driver.cuLaunchKernel(dual, grid, 2, 1, 32, 1, 1, 0, streams[0], merged, None)

        def launch_dual_joined():
            for stream, event in zip(streams, ready, strict=True):
                driver.cuEventRecord(event, stream)
                driver.cuStreamWaitEvent(join, event, 0)
            driver.cuLaunchKernel(dual, grid, 2, 1, 32, 1, 1, 0, join, merged, None)
            driver.cuEventRecord(merged_done, join)
            for stream in streams:
                driver.cuStreamWaitEvent(stream, merged_done, 0)

        def verify(launch, label):
            restore()
            launch()
            driver.cuCtxSynchronize()
            for (_, bwd), buffers in zip(sides, allocations, strict=True):
                compare_output(driver, directory, buffers, bwd, label)

        methods = ((launch_native, "Separate search on both streams"), (launch_paired, "Per-seam paired search"),
                   (launch_dual, "Dual-seam search"), (launch_dual_joined, "Dual-seam search with event joins"))
        for launch, label in methods:
            verify(launch, label)
        durations = [driver.measure(launch, restore, streams) for launch, _ in methods] if timing else []
        return sum(buf.size for side in allocations for buf in side), durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("cubin", type=Path, help="Build with --include-originals")
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--dual-seam", action="store_true", help="Compare one dual-seam launch with two streams")
    args = parser.parse_args()
    ctx = ct.c_void_p()
    try:
        groups = defaultdict(list)
        with (args.capture / "inverse-search.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                require(record["status"] == 0, "Native kernel launch failed")
                groups[record["thread"], record["calc"]].append(record)
        require(groups, "Empty inverse-search trace")
        driver = Driver()
        driver.cuInit(0)
        device = ct.c_int()
        driver.cuDeviceGet(ct.byref(device), 0)
        driver.cuCtxCreate_v2(ct.byref(ctx), 0, device)
        module = driver.load(args.cubin)
        require(not driver.wavefront or not args.dual_seam, "Wavefront cubins require per-seam verification")
        total_bytes, pairs = 0, 0
        by_grid = defaultdict(list)
        by_calc = defaultdict(list)
        for group, group_rows in sorted(groups.items()):
            rows = sorted(group_rows, key=lambda row: row["launch"])
            require([r["launch"] for r in rows] == [0, 1, 2, 3], "Missing launch in trace")
            for forward, backward in zip(rows[::2], rows[1::2]):
                if args.dual_seam:
                    by_calc[forward["calc"], forward["grid"][0]].append((forward, backward))
                    continue
                try:
                    count, separate, fused = replay(driver, module, args.capture, forward, backward, not args.no_timing)
                except ValueError as error:
                    raise ValueError(f"Worker and Calc {group}, grid {forward['grid']}: {error}") from error
                total_bytes += count
                pairs += 1
                by_grid[forward["grid"][0]].append((separate, fused))
        if args.dual_seam:
            for (calc, grid), sides in sorted(by_calc.items()):
                require(len(sides) == 2, f"Expected two seams for Calc {calc}, grid {grid}")
                count, durations = replay_dual(driver, module, args.capture, sides, not args.no_timing)
                total_bytes += count
                by_grid[grid].append(durations)
            print(f"{len(by_calc)} dual-seam launches matched the SDK on {total_bytes} allocation bytes")
        else:
            print(f"{pairs} paired launches matched the SDK on {total_bytes} allocation bytes; "
                  "unfused PTX matched at both boundaries")
            if driver.wavefront:
                print(f"{2 * pairs * len(WAVE_PATTERNS)} perturbed luma comparisons matched separate PTX launches")
        if not args.no_timing:
            for grid, durations in sorted(by_grid.items()):
                timings = list(map(statistics.median, zip(*durations)))
                if args.dual_seam:
                    native, paired, dual, joined = timings
                    print(f"{grid} blocks per seam: {native:.1f} us separate, {paired:.1f} us per-seam pair, "
                          f"{dual:.1f} us dual-seam, {joined:.1f} us dual-seam with joins")
                else:
                    native, fused = timings
                    print(f"{grid} blocks: {native:.1f} us separate, {fused:.1f} us fused ({native / fused:.3f}x)")
    except (KeyError, StopIteration, OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        if ctx.value:
            driver.cuCtxDestroy_v2(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
