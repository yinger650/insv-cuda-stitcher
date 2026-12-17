#!/usr/bin/env python3
"""Check one complete export. Optionally compare it to an existing reference MP4."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import subprocess


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def streams(path):
    result = subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path])
    return json.loads(result)['streams']


def timestamps(path, stream):
    data = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', str(stream['index']),
        '-show_packets', '-show_entries', 'packet=pts', '-of', 'json', path])
    clock = Fraction(stream['time_base'])
    return sorted(int(pkt['pts']) * clock for pkt in json.loads(data)['packets'])


def audio_hash(path):
    return subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', path, '-map', '0:a:0', '-c', 'copy',
        '-f', 'hash', '-hash', 'sha256', '-']).decode().strip()


def score(candidate, reference, count, cuda):
    # Use the same frames by index. The legacy exporter repeats the final frame.
    args = ['ffmpeg', '-hide_banner', '-nostats']
    for path in [candidate, reference]:
        if cuda:
            args.extend(['-hwaccel', 'cuda'])
        args.extend(['-i', path])
    graph = ''.join(f'[{k}:v:0]trim=end_frame={count},setpts=PTS-STARTPTS,'
                    f'split=2[p{k}][s{k}];' for k in range(2))
    graph += '[p0][p1]psnr=shortest=1[p];[s0][s1]ssim=shortest=1[s]'
    subprocess.run(args + ['-filter_complex', graph, '-map', '[p]', '-map', '[s]',
                           '-fps_mode', 'passthrough', '-an', '-f', 'null', '-'], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--cuda', action='store_true', help='use NVDEC for the comparison')
    args = parser.parse_args()
    source = streams(args.input)
    result = streams(args.output)
    lenses = [s for s in source if s['codec_name'] == 'hevc']
    videos = [s for s in result if s['codec_type'] == 'video']
    require(len(lenses) == 2 and len(videos) == 1, 'expected two inputs and one output video')
    v = videos[0]
    require(v['codec_name'] == 'hevc' and v['width'] == 2 * lenses[0]['width']
            and v['height'] == lenses[0]['height'], 'unexpected codec or dimensions')
    require(any(s.get('projection') == 'equirectangular' for s in v.get('side_data_list', [])),
            'missing equirectangular metadata')
    pts = timestamps(args.output, v)
    for lens in lenses:
        require(pts == timestamps(args.input, lens), 'video PTS or frame count differs')
    target = sum(int(lens['bit_rate']) for lens in lenses)
    print(f"{v['width']}x{v['height']} {v['avg_frame_rate']} fps, {len(pts)} timestamps match")
    print(f"HEVC target {target} bit/s, measured {v['bit_rate']} bit/s (VBR)")
    audio = [s for s in source if s['codec_name'] == 'aac']
    if audio:
        copy = [s for s in result if s['codec_name'] == 'aac']
        require(len(copy) == 1 and timestamps(args.input, audio[0]) == timestamps(args.output, copy[0]),
                'AAC packet timestamps differ')
        digest = audio_hash(args.input)
        require(audio_hash(args.output) == digest, 'AAC payload differs')
        print('Original AAC timestamps and payload match', digest)
    if args.reference:
        ref = next(s for s in streams(args.reference) if s['codec_type'] == 'video')
        require(ref['width'] == v['width'] and ref['height'] == v['height']
                and timestamps(args.reference, ref)[:len(pts)] == pts,
                'reference dimensions or timestamps differ')
        score(args.output, args.reference, len(pts), args.cuda)


if __name__ == '__main__':
    main()
