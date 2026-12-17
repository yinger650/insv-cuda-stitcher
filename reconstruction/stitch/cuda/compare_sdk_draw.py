#!/usr/bin/env python3
"""Validate captured SDK draw inputs and compare the CUDA render byte-for-byte."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess


FRAGMENT_SHA = "c346d49e9d500b55171402116dce74a3d917f619ab62488eb45eb8a05e6d6113"
PLANE_SHADERS = {
    35632: "6c1c29217e25b3abda94e14d0b130094d420a49e177be7e09350b973340b8683",
    35633: "840e234b618ddc974a1cf9265efddf27bf6484b01ae43776bda9bcf556eb77ba",
}
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
FLIP_VERTICAL = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 1, 0, 1]]


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate_capture(path, meta):
    prefix = path.with_suffix("")
    check(meta["prefix"] == prefix.name, "Capture prefix mismatch")
    shader = prefix.with_name(prefix.name + "-shader-35632.glsl")
    check(hashlib.sha256(shader.read_bytes()).hexdigest() == FRAGMENT_SHA, "Unsupported fragment shader")
    check(meta["viewport"][:2] == [0, 0] and meta["framebufferStatus"] == 0x8cd5
          and not meta["priorErrors"] and not meta["drawError"] and not meta["readError"] and not meta.get("blend")
          and not meta.get("srgb") and not meta.get("diagnosticNoDither"), "Unsupported GL draw state")
    check(meta["FSParam"][:4] == IDENTITY and meta["FSParam"][5] == [0, 0, 0, 0],
          "Expected unrotated equirectangular output and neutral color settings")
    tex = meta["TexFormatParam"]
    check(tex[:4] == IDENTITY and tex[4] == [1, 1, 1, 0] and tex[7] == [0, 0, 0, 1],
          "Unsupported texture or luma matrix")
    check(tex[5][0] == tex[5][3] == tex[6][2] == tex[6][3] == 0 and tex[8][2] == tex[8][3],
          "Unsupported chroma matrix or nonsquare filter window")

    def texture(name, shape, internal, wraps, filter_mode):
        image = meta["textures"][name]
        check((image["width"], image["height"]) == shape and image["internal"] == internal
              and (image["wrapS"], image["wrapT"]) == wraps and image["minFilter"] == image["magFilter"] == filter_mode
              and image["error"] == 0 and image["path"] == f"{prefix.name}-{name}.bin",
              f"Unexpected texture settings: {name}")
        return path.parent / image["path"]

    w, h = (int(value) for value in tex[9][:2])
    mw, mh = (int(value) for value in meta["FSParam"][4][:2])
    clamp = (0x812f, 0x812f)
    pano = (0x2901, 0x812f)
    nearest = 0x2600
    for lens in ("samplerImage", "samplerImageRight"):
        texture(lens, (w, h), 0x8229, clamp, 0x2601)
        texture(f"{lens}_sub0", (w // 2, h // 2), 0x822b, clamp, 0x2601)
    texture("leftUVLookupMap", (mw, mh), 0x8814, pano, nearest)
    texture("leftAlphaLookupMap", (mw, mh), 0x822e, pano, nearest)
    for lens in ("leftFusionMap", "rightFusionMap"):
        gain_path = texture(lens, (1, 1), 0x8814, pano, nearest)
        check(struct.unpack("<4f", gain_path.read_bytes())[:3] == (1, 1, 1), "Non-neutral gain")
    alpha = texture("fisheyeAlphaMap", (1, 1), 0x822e, pano, nearest)
    check(struct.unpack("<f", alpha.read_bytes())[0] == 1 and meta["FSParam"][4][2:] == [1, 1],
          "Non-neutral lens alpha")
    return [str(prefix), *map(str, (*meta["viewport"][2:], mw, mh, w, h, tex[8][2], tex[8][0],
                                   tex[6][0], tex[5][1], tex[6][1], tex[5][2]))]


def encoder_reference(path, draw):
    root = path.parent
    capture_index = int(path.stem.removeprefix("draw-"))
    plane = root / f"plane-{capture_index}"
    meta = json.loads(plane.with_suffix(".json").read_text(encoding="utf-8"))
    ordinal = draw["drawOrdinal"]
    check(meta["record"] == "plane" and meta["prefix"] == plane.name and meta["drawOrdinal"] == ordinal,
          "Downstream draw ordinal mismatch")
    for kind, digest in PLANE_SHADERS.items():
        shader = root / f"{plane.name}-shader-{kind}.glsl"
        check(hashlib.sha256(shader.read_bytes()).hexdigest() == digest, "Unsupported downstream shader")
    check(meta["viewport"] == draw["viewport"] and meta["framebufferStatus"] == 0x8cd5
          and not (meta["priorErrors"] or meta["drawError"] or meta["readError"] or meta["srgb"]
                   or meta["diagnosticNoDither"]), "Unsupported downstream draw state")
    w, h = meta["viewport"][2:]
    check(w > 0 and h > 0 and (w | h) % 2 == 0, "Downstream dimensions must be positive and even")
    tex = meta["TexFormatParam"]
    check(meta["FSParam"][0] == [-1, 0, 0, 0]
          and tex[:4] == FLIP_VERTICAL and tex[4:8] == draw["TexFormatParam"][4:8]
          and tex[8] == [draw["TexFormatParam"][8][0], 0, 1, 1] and tex[9] == [w, h, 0, 0]
          and meta["VSParam"][:4] == [[1, 0, 0, 0], [0, 1, 0, 0],
                                      [0, 0, -0.001000049989670515, 0], [0, 0, -0.9000949859619141, 1]],
          "Unsupported downstream texture, color or position transform")
    for name, downsample in (("samplerImage", 1), ("samplerImage_sub0", 2), ("samplerImage_sub1", 2)):
        texture = meta["textures"][name]
        expected = f"{plane.name}-{name}.bin"
        check([texture["width"], texture["height"]] == [w // downsample, h // downsample]
              and texture["internal"] == 0x8229 and texture["wrapS"] == texture["wrapT"] == 0x812f
              and texture["minFilter"] == texture["magFilter"] == 0x2601 and not texture["error"]
              and texture["path"] == expected, f"Unexpected downstream texture settings for {name}")

    encoder = root / f"encoder-{ordinal}"
    ref = json.loads(encoder.with_suffix(".json").read_text(encoding="utf-8"))
    check(ref["record"] == "encoder" and ref["prefix"] == encoder.name and ref["ordinal"] == ordinal
          and ref["sendStatus"] == 0 and ref["hostFormat"] == "nv12"
          and (ref["width"], ref["height"]) == (w, h), "Unsupported encoder reference")
    expected_planes = [(f"{encoder.name}-plane-0.bin", w * h), (f"{encoder.name}-plane-1.bin", w * h // 2)]
    check([(item["name"], item["bytes"]) for item in ref["planes"]] == expected_planes,
          "Unexpected encoder plane layout")
    check(int(ref["pts"]) != -(1 << 63), "Missing encoder PTS")
    return encoder, plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verifier", type=Path)
    parser.add_argument("capture", type=Path, nargs="+")
    parser.add_argument("--geometry", type=Path,
                        help="Captured static SDK geometry reused across all inputs")
    parser.add_argument("--output-dir", type=Path, help="Optional directory for candidate RGBA dumps")
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("--packed-projection", action="store_true",
                            help="Losslessly encode geometry as signed offsets from column/row bases")
    projection.add_argument("--footprints", action="store_true",
                            help="Precompute map footprints and specialize the X5 3x3 box")
    parser.add_argument("--nv12-ptx", type=Path, help="Compare fused NV12 against the SDK converter PTX")
    parser.add_argument("--reverse-nv12-rows", action="store_true", help="Emit NV12 in top-origin row order")
    parser.add_argument("--compare-encoder", action="store_true",
                        help="Compare both CUDA passes against plane and encoder captures from the video export")
    args = parser.parse_args()
    if args.geometry and not args.output_dir:
        parser.error("--geometry requires --output-dir")
    if (args.packed_projection or args.footprints) and not args.geometry:
        parser.error("--packed-projection and --footprints require --geometry")
    if args.reverse_nv12_rows and not args.nv12_ptx:
        parser.error("--reverse-nv12-rows requires --nv12-ptx")
    if args.output_dir:
        if len({path.stem for path in args.capture}) != len(args.capture):
            parser.error("Use separate output directories for captures with the same draw name")
        args.output_dir.mkdir(exist_ok=True)
    result = 0
    for path in args.capture:
        try:
            path = path.resolve()
            meta = json.loads(path.read_text(encoding="utf-8"))
            dimensions = validate_capture(path, meta)
            encoder = encoder_reference(path, meta) if args.compare_encoder else None
        except (KeyError, OSError, ValueError, struct.error) as error:
            parser.error(f"{path}: {error}")
        command = [str(args.verifier.resolve()), *dimensions]
        if args.output_dir:
            command.append(str(args.output_dir / (path.stem + "-cuda.rgba")))
        if args.geometry:
            command.append(str(args.geometry.resolve()))
        if args.nv12_ptx:
            command.extend(("--nv12-ptx", str(args.nv12_ptx.resolve())))
            if args.output_dir:
                command.extend(("--nv12-output", str(args.output_dir / (path.stem + "-cuda.nv12"))))
        if args.reverse_nv12_rows:
            command.append("--reverse-nv12-rows")
        if encoder:
            command.extend(("--encoder-ref", *map(str, encoder)))
        if args.packed_projection:
            command.append("--packed-projection")
        if args.footprints:
            command.append("--footprints")
        print(path, flush=True)
        status = subprocess.run(command, check=False).returncode
        result = max(result, status if status >= 0 else 2)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
