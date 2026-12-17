#!/usr/bin/env python3
"""Build an Ada cubin for the two observed X5 forward/backward search pairs."""

import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import tempfile


VARIANTS = {
    "fds_pair_first": "Li6ELi10ELi1ELi1ELi1ELi1ELi0EEE",
    "fds_pair_history": "Li6ELi10ELi1ELi1ELi0ELi1ELi0EEE",
}
REFERENCE_PTX_SHA256 = "9a31a6aec4065b8cf26e15caf93c5bfa1529c20485d3c9bf5ce74d676e8bbb3f"
PROFILES = {
    9: {16: 3, 17: 88, 18: 15, 19: 270, 20: 16, 21: 3, 24: 800.0,
        25: 0, 26: 0, 28: 0, 30: 0, 31: 0.0, 36: 0},
    18: {16: 8, 17: 178, 18: 30, 19: 540, 20: 16, 21: 3, 24: 800.0,
         25: 0, 26: 0, 27: 0, 30: 0, 31: 0.0, 36: 0},
}
# Bit patterns for one seam in the recorded X5 calibration. The other seam
# has the opposite sign on each component. These values are guarded on the host.
SEAM_VECTORS = {9: (0xBE7FFC66, 0xBDFFFC66, 0x40700000, 0x3DFFFC66),
                18: (0x3F7FFC66, 0x3EFFFC66, 0xC1700000, 0xBEFFFC66)}


def entries(source):
    return {m["name"]: (m["params"], m["body"]) for m in re.finditer(
        r"^\.visible \.entry (?P<name>\S+?)\((?P<params>[^)]+)\)\s*\{(?P<body>.*?)^\}",
        source, re.M | re.S,
    )}


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def host_profiles():
    for variant, name in enumerate(VARIANTS):
        for grid, common in PROFILES.items():
            for sign in (0, 0x80000000):
                profile = {**common, 27: int(variant == 0 and grid == 9), 28: 0, 29: int(variant == 0)}
                for coordinate, bits in zip(((22, 0), (22, 4), (23, 0), (23, 4)), SEAM_VECTORS[grid], strict=True):
                    profile[coordinate] = struct.unpack("<f", struct.pack("<I", bits ^ sign))[0]
                yield variant, name, grid, profile


def host_profile_words(profiles):
    words = [len(profiles)]
    for variant, _, grid, profile in profiles:
        words.extend((variant, grid, len(profile)))
        for field, value in profile.items():
            arg, offset = field if isinstance(field, tuple) else (field, 0)
            width = 1 if 25 <= arg <= 30 else 4
            words.extend(((arg << 16) | (offset << 8) | width, f32_bits(value) if isinstance(value, float) else value))
    return words


def paired_body(bodies, profile=None, suffix=""):
    combined = "\nbar.warp.sync 0xffffffff;\n".join(bodies) + "ret;\n"
    if profile is None:
        return combined
    fields = {field if isinstance(field, tuple) else (field, 0): value for field, value in profile.items()}

    def move_constant(match):
        kind, register, index, offset = match.groups()
        value = fields.get((int(index), int(offset or 0)))
        if value is None:
            return match[0]
        if kind == "f32":
            return f"mov.f32 {register}, 0f{f32_bits(value):08X};"
        width = 16 if kind in ("u8", "s8") else 32
        return f"mov.u{width} {register}, {value};"

    combined = re.sub(r"ld\.param\.([suf]\d+) (%\w+), \[arg(\d+)(?:\+(\d+))?\];", move_constant, combined)
    return re.sub(r"\$L__\w+", lambda match: match[0] + suffix, combined)


def diagonal_pass(body, backward, width):
    """Run one patch column per warp on a 10-row segment of the audited X5 PTX."""
    # All pixel math, warp reductions and candidate comparisons stay in the SDK
    # body. Only the row/column loop and the visibility of predecessor stores change.
    label = re.search(r"^(\$L__BB\d+)_1:$", body, re.M)[1]
    row, col = ("%r1067", "%r1068") if backward else ("%r1071", "%r1072")
    skip = f"{label}_{62 if backward else 63}"
    start = body.index(f"{label}_1:")
    cell = body.index(f"{label}_{3 if backward else 4}:")
    end = body.index("selp.b16 %rs129, %rs129, 0,", cell)
    setup = body[start:body.rindex(f"mov.u32 {col},", start, cell)]
    if not backward:
        setup = setup.replace(f"bra {label}_64;", f"bra {skip};")
    # Unsigned bounds also reject negative row offsets at the top of the wave.
    # In the reverse pass r1068 is one past the zero-based column index.
    init = f"sub.s32 {col}, %r50, %column;" if backward else f"mov.u32 {col}, %column;"
    reverse = f"sub.s32 {row}, 9, {row};" if backward else ""
    return f"""{body[:start]}
.reg .b32 %diagonal, %column;
.reg .pred %outside, %more;
mov.u32 %column, %tid.y;
mov.u32 %diagonal, 0;
{label}_wave:
sub.s32 {row}, %diagonal, %column;
setp.ge.u32 %outside, {row}, 10;
@%outside bra {skip};
{reverse}
{setup}
{init}
{body[cell:end]}
{skip}:
bar.sync 0;
add.s32 %diagonal, %diagonal, 1;
setp.lt.u32 %more, %diagonal, {width + 9};
@%more bra {label}_wave;
}}
"""


# One row per statistic, padded so consecutive rows start four banks apart.
# Each warp has its own region, including during the refinement loop.
SUM_COUNTS = (3, 3, 3, 3, 5)
SUM_PITCH = 36 * 4
WARP_BYTES = SUM_PITCH * max(SUM_COUNTS)


def warp_sums(inputs, outputs):
    """Compute independent sums in different lanes, in SDK lane order within each sum."""
    code = [
        "{", ".reg .b32 %out, %read, %store, %laneX, %id, %base, %warp;",
        ".reg .f32 %val<32>, %acc;",
        "mov.u32 %base, scratch;", "mov.u32 %warp, %tid.y;",
        f"mad.lo.u32 %base, %warp, {WARP_BYTES}, %base;",
        "mov.u32 %laneX, %tid.x;", "mad.lo.u32 %store, %laneX, 4, %base;",
        # Keep all lanes active. Extra lanes read the last valid row.
        f"min.u32 %id, %laneX, {len(inputs) - 1};",
        f"mad.lo.u32 %read, %id, {SUM_PITCH}, %base;",
    ]
    for i, source in enumerate(inputs):
        code.append(f"st.shared.b32 [%store+{i * SUM_PITCH}], {source};")
    code.extend(["bar.warp.sync 0xffffffff;", "mov.f32 %acc, 0f00000000;"])
    for first in range(0, 32, 4):
        registers = [f"%val{j}" for j in range(first, first + 4)]
        code.append(f"ld.shared.v4.f32 {{{', '.join(registers)}}}, [%read+{4 * first}];")
        for reg in registers:
            code.append(f"add.rn.ftz.f32 %acc, %acc, {reg};")
    # No lane may overwrite a row while another lane still reads it.
    code.extend(["bar.warp.sync 0xffffffff;", "mov.b32 %out, %acc;"])
    for i, target in enumerate(outputs):
        code.append(f"shfl.sync.idx.b32 {target}, %out, {i}, 31, 0xffffffff;")
    code.append("}")
    return code


def parallel_sums(body):
    """Replace only the five shuffle groups of the hash-checked X5 entry."""
    lines = body.splitlines()
    shuffles, constants = [], {}
    for i, line in enumerate(lines):
        immediate = re.fullmatch(r"mov\.u32 (%r\d+), (-?\d+);", line)
        if immediate:
            constants[immediate[1]] = int(immediate[2])
        if line.startswith("shfl.sync.idx.b32 "):
            controls = [constants.get(reg) for reg in line.removesuffix(";").split(", ")[2:]]
            if controls != [len(shuffles) % 32, 31, -1]:
                raise ValueError("Expected a full-warp sum in ascending lane order")
            shuffles.append(i)
    if len(shuffles) != 32 * sum(SUM_COUNTS):
        raise ValueError("Unexpected number of inverse search shuffles")
    result = []
    cursor = offset = 0
    for count in SUM_COUNTS:
        group = shuffles[offset:offset + 32 * count]
        offset += len(group)
        # Each shuffle is followed by a bit move. The SDK delays the last
        # addition of each statistic until the end, in reverse order.
        begin, end = group[0], group[-1] + 2
        result.extend(lines[cursor:begin])
        inputs, outputs = [], []
        for i in range(0, len(group), 32):
            sources = {lines[j].split(", ")[1] for j in group[i:i + 32]}
            if len(sources) != 1:
                raise ValueError("Shuffle chain does not use a single source")
            inputs.append(sources.pop())
        for line in reversed(lines[end:end + count]):
            match = re.fullmatch(r"add\.ftz\.f32 (%f\d+), %f\d+, %f\d+;", line)
            if not match:
                raise ValueError("Missing final inverse search addition")
            outputs.append(match[1])
        # Some lane-local products are issued between shuffle chains. Keep
        # these and the refinement initializer. The immediate index registers
        # within a group are only used by the original shuffles.
        for line in lines[begin:end]:
            if line.startswith(("fma.rn.ftz.f32 ", "mov.b32 %r", "mov.f32 ")):
                result.append(line)
            elif not line.startswith(("shfl.sync.idx.b32 ", "mov.b32 %f", "mov.u32 ", "add.ftz.f32 ")):
                raise ValueError(f"Unexpected instruction in inverse search sums: {line}")
        result.extend(warp_sums(inputs, outputs))
        cursor = end + count
    return "\n".join(result + lines[cursor:])


def profile_dispatch(bodies, wavefront=False, sums=False):
    instructions = [".reg .b32 %check_word, %grid_x;", ".reg .pred %different;",
                    "mov.u32 %grid_x, %nctaid.x;"]
    if sums:
        warps = max(profile[16] for profile in PROFILES.values())
        instructions.insert(0, f".shared .align 16 .b8 scratch[{warps * WARP_BYTES}];")
    guarded = [parallel_sums(body) for body in bodies] if sums else bodies
    for grid, profile in PROFILES.items():
        instructions.extend((f"setp.ne.u32 %different, %grid_x, {grid};", f"@%different bra $check_end_{grid};"))
        selected = bodies
        if wavefront:
            # With arg25 off, no row-major carry of the refinement flag.
            if profile[25] != 0 or profile[30] != 0:
                raise ValueError("Wavefront scheduling requires independent refinement flags")
            instructions.extend(("mov.u32 %check_word, %ntid.y;",
                                 f"setp.ne.u32 %different, %check_word, {profile[16]};",
                                 "@%different bra $generic_pair;"))
            selected = [diagonal_pass(body, i == 1, profile[16]) for i, body in enumerate(guarded)]
        for index, value in profile.items():
            ptx_type = "u8" if 25 <= index <= 30 else "b32"
            bits = f32_bits(value) if isinstance(value, float) else value
            instructions.extend((f"ld.param.{ptx_type} %check_word, [arg{index}];",
                                 f"setp.ne.u32 %different, %check_word, {bits};",
                                 "@%different bra $generic_pair;"))
        instructions.extend((paired_body(selected, profile, f"_grid_{grid}"), f"$check_end_{grid}:"))
    instructions.append("$generic_pair:")
    if wavefront:
        instructions.extend(("mov.u32 %check_word, %tid.y;", "setp.ne.u32 %different, %check_word, 0;",
                             "@%different ret;"))
    instructions.append(paired_body(bodies))
    return "\n".join(instructions)


def dual_entry(name, params, code):
    # The audited kernels use ctaid.x and tid.x. Leave x unchanged and use y
    # to select the arguments and scratch buffers for one independent seam.
    right_params = re.sub(r"\barg(?=\d+\b)", "right_arg", params)
    right_code = re.sub(r"\barg(?=\d+\b)", "right_arg", code)
    right_code = re.sub(r"\$\w+", lambda match: match[0] + "_right", right_code)
    return f""".visible .entry {name}_dual(
{params},
{right_params}
) {{
    .reg .b32 %seam;
    .reg .pred %second_seam;
    mov.u32 %seam, %ctaid.y;
    setp.ne.u32 %second_seam, %seam, 0;
    @%second_seam bra $dual_right;
    {{
{code}
    }}
$dual_right:
    {{
{right_code}
    }}
}}"""


def render(source, include_originals, specialize=False, dual_seam=False, host_specialize=False, wavefront=False,
           sums=False):
    if sums and not wavefront:
        raise ValueError("--parallel-sums requires --wavefront")
    original = entries(source)
    header = re.search(r"^\.version .*\n\.target .*\n\.address_size 64", source, re.M)
    if not header:
        raise ValueError("PTX header missing")
    parts = [header[0]]
    if wavefront:
        if not specialize or host_specialize or dual_seam:
            raise ValueError("--wavefront requires --specialize alone with optional --include-originals")
        parts.append(".visible .global .u32 x5_inverse_wavefront = 1;")
    profiles = list(host_profiles()) if host_specialize else []
    if profiles:
        words = host_profile_words(profiles)
        parts.append(f".visible .global .align 4 .u32 x5_inverse_host_profiles[{len(words)}] = {{"
                     + ", ".join(map(str, words)) + "};")
    for pair, variant in VARIANTS.items():
        names = []
        for direction in ("Fwd", "Bwd"):
            expected = f"KernelPatchInverseSearch{direction}P8If{variant}"
            matches = [name for name in original if expected in name]
            if len(matches) != 1:
                raise ValueError(f"Expected one entry for {expected}, found {len(matches)}")
            names.append(matches[0])
        params = None
        bodies = []
        for name in names:
            declaration, instructions = original[name]
            if include_originals:
                parts.append(f".visible .entry {name}({declaration})\n{{{instructions}}}")
            layout = declaration.replace(f"{name}_param_", "arg").strip()
            if params is None:
                params = layout
            if layout != params or not instructions.rstrip().endswith("ret;") or len(re.findall(r"\bret;", instructions)) != 1:
                raise ValueError(f"Unexpected parameter layout or return paths in {name}")
            body = instructions.rstrip().removesuffix("ret;")
            if dual_seam and re.search(r"%(?:ctaid|nctaid|tid|ntid)\.[yz]", body):
                raise ValueError(f"Kernel already uses the dual-seam launch dimensions: {name}")
            bodies.append("{" + body.replace(f"{name}_param_", "arg") + "}\n")
        code = profile_dispatch(bodies, wavefront, sums) if specialize else paired_body(bodies)
        parts.append(f".visible .entry {pair}(\n{params}\n)\n{{\n{code}\n}}")
        if dual_seam:
            parts.append(dual_entry(pair, params, code))
        for index, (_, name, _, profile) in enumerate(profiles):
            if name == pair:
                code = paired_body(bodies, profile)
                parts.append(f".visible .entry fds_pair_host_{index}(\n{params}\n)\n{{\n{code}\n}}")
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ptxas", default="/usr/local/cuda/bin/ptxas")
    parser.add_argument("--include-originals", action="store_true",
                        help="Keep both unfused SDK entries for fixture replay")
    parser.add_argument("--specialize", action="store_true",
                        help="Dispatch the observed coarse/fine argument profiles with a generic fallback")
    parser.add_argument("--dual-seam", action="store_true", help="Also build entries that process both seam bands")
    parser.add_argument("--wavefront", action="store_true", help="Schedule guarded patch columns on diagonal waves")
    parser.add_argument("--parallel-sums", action="store_true",
                        help="Compute independent wavefront sums in parallel without reordering FP32 additions")
    parser.add_argument("--host-specialize", action="store_true", help="Add entries selected by host-side argument guards")
    args = parser.parse_args()
    try:
        source = args.source.read_bytes()
        if hashlib.sha256(source).hexdigest() != REFERENCE_PTX_SHA256:
            raise ValueError("The PTX does not match the build audited for segment-local memory access")
        ptx = render(source.decode(), args.include_originals, args.specialize, args.dual_seam,
                     args.host_specialize, args.wavefront, args.parallel_sums)
        with tempfile.TemporaryDirectory(prefix="x5-inverse-ptx-") as temp:
            path = Path(temp) / "inverse.ptx"
            path.write_text(ptx, encoding="utf-8")
            subprocess.run([args.ptxas, "-arch=sm_89", "-O3", "-v", str(path), "-o", str(args.output)], check=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
