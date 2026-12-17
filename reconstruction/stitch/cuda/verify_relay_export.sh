#!/usr/bin/env bash
# Reuse the CUDA libraries and projection from a verified hybrid export.
set -euo pipefail
if (( $# < 2 || $# > 4 )); then
    echo "Usage: $0 NEW_DIRECTORY HYBRID_BUILD [ORIGINAL_SDK_CAPTURE [DENSE_CHECKPOINTS]]" >&2
    exit 2
fi
src=$(cd -- "$(dirname -- "$0")" && pwd)
build=$(cd -- "$2" && pwd)
reference=${3:-"$build/native"}
cuda=${CUDA_HOME:-/usr/local/cuda}
mkdir -- "$1"
work=$(cd -- "$1" && pwd)
g++ -O3 -std=c++17 -pthread -fPIC -shared -I"$cuda/include" "$src/sdk_nv12_ipc.cpp" \
    -lcuda -o "$work/sdk_nv12_ipc.so"
capture=(python3 "$src/replay_stitch_shards.py")
if [[ -n ${X5_CPUS:-} ]]; then
    capture=(taskset -c "$X5_CPUS" "${capture[@]}")
fi
/usr/bin/time -o "$work/capture-time.txt" -f 'wall=%e user=%U sys=%S' \
    "${capture[@]}" "$work/relay" "$work/relay/checkpoints" \
    --cuda-replay "$build/sdk_render_bridge.so" "$build/geometry/draw-1-geometry.float4" \
    --fds-median-library "$build/sdk_temporal_median.so" \
    --cuda-flow-transfer-library "$build/sdk_flow_transfer.so" \
    --cuda-weight-rows-library "$build/sdk_weight_rows.so" \
    --baseline "$reference/encoder-hashes.jsonl" --shards 3 --jobs 3 \
    --direct-map-upload --direct-encoder --async-render --stream-mux \
    --cuda-seam-luma bypass --cuda-seam-decode-events --cuda-seam-prefetch --discard-unused-video-track \
    --cuda-ipc-nv12 "$work/sdk_nv12_ipc.so" --cuda-ipc-direct --cuda-ipc-render \
    --cuda-ipc-render-readback --cuda-ipc-async-hash --nvenc-surfaces 24 --cuda-ipc-ahead 1 --cuda-ipc-slots 128 \
    --relay-fds-checkpoints --relay-prewarm --relay-after-frame \
    --native-decode-dispatch "$build/sdk_decode_dispatch.so" --native-draw-dispatch "$build/sdk_draw_dispatch.so" \
    --cuda-inverse-pair "$build/sdk_inverse_pair.so" "$build/guarded.cubin" --tbb-threads 2
cmp "$reference/stitched.mp4" "$work/relay/stitched.mp4"
if (( $# == 4 )); then
    files=("$work"/relay/checkpoints/fds-*.bin)
    (( ${#files[@]} == 8 ))
    for file in "${files[@]}"; do
        cmp "$file" "$4/${file##*/}"
    done
    echo 'Both FDS checkpoints match the continuous reference byte for byte.'
fi
cat "$work/capture-time.txt"
