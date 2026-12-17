#!/usr/bin/env bash
# Rebuild and verify one full MediaSDK 3.1.5 X5 export on Linux x86-64.
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 NEW_DIRECTORY [ORIGINAL_SDK_CAPTURE]" >&2
    exit 2
fi
if [[ ! ${X5_SOURCE_QUALITY:-0} =~ ^[01]$ ]]; then
    echo 'X5_SOURCE_QUALITY must be 0 or 1.' >&2
    exit 2
fi
if [[ ! ${X5_MP4_ONLY:-0} =~ ^[01]$ || (${X5_MP4_ONLY:-0} == 1 &&
        (${X5_ASYNC_HASH:-0} == 1 || ${X5_TAIL_ONLY:-0} == 1)) ]]; then
    echo 'X5_MP4_ONLY must be 0 or 1 and requires X5_ASYNC_HASH and X5_TAIL_ONLY off.' >&2
    exit 2
fi
if [[ ${X5_SOURCE_QUALITY:-0} == 1 && (${X5_NATIVE_NVENC:-0} == 1 || ${X5_ENCODER_DISPATCH:-0} == 1) ]]; then
    echo '5760x2880 HEVC needs the SDK NVENC encoder.' >&2
    exit 2
fi
if [[ ! ${X5_FLOWSTATE:-0} =~ ^[01]$ ]]; then
    echo 'X5_FLOWSTATE must be 0 or 1.' >&2
    exit 2
fi
flowstate_mapper=sdk
if [[ ${X5_FLOWSTATE:-0} == 1 ]]; then
    flowstate_mapper=${X5_FLOWSTATE_MAP:-cuda}
    if [[ ! $flowstate_mapper =~ ^(sdk|cuda|verify)$ ]]; then
        echo 'X5_FLOWSTATE_MAP must be sdk, cuda or verify.' >&2
        exit 2
    fi
    if [[ ${X5_FLOW_AHEAD:-0} == 1 || ${X5_ENCODER_DISPATCH:-0} == 1 ]]; then
        echo 'X5_FLOW_AHEAD and X5_ENCODER_DISPATCH expect static maps or footprints. Disable both for FlowState.' >&2
        exit 2
    fi
elif [[ -n ${X5_FLOWSTATE_MAP:-} ]]; then
    echo 'X5_FLOWSTATE_MAP requires X5_FLOWSTATE=1.' >&2
    exit 2
fi
if [[ ${X5_ASYNC_HASH:-0} == 1 && ${X5_TAIL_ONLY:-0} == 1 ]]; then
    echo 'X5_ASYNC_HASH requires full verification. Unset X5_TAIL_ONLY.' >&2
    exit 2
fi
if [[ ${X5_NVDEC_OVERLAP_COPY:-0} == 1 ]] &&
   [[ -z ${X5_NVDEC_TRACK0:-} || -z ${X5_NVDEC_TRACK1:-} ||
      ! ${X5_NVDEC_MAPPED:-} =~ ^([1-9]|[1-5][0-9]|6[0-2])$ ]]; then
    echo 'X5_NVDEC_OVERLAP_COPY requires both NVDEC tracks and X5_NVDEC_MAPPED between 1 and 62.' >&2
    exit 2
fi
hybrid_plan=()
if [[ -n ${X5_HYBRID_WINDOWS:-} ]]; then
    if [[ ! $X5_HYBRID_WINDOWS =~ ^([1-9][0-9]?),([1-9][0-9]?|100)$ ||
          -n ${X5_HYBRID_INTERVAL:-} || -n ${X5_SECONDARY_INTERVAL:-} ||
          -n ${X5_TRACK1_INTERVAL:-} || ${X5_STAGGER:-0} == 1 ]]; then
        echo 'Use X5_HYBRID_WINDOWS=FIRST,COUNT without interval or stagger options.' >&2
        exit 2
    fi
    IFS=, read -r first_window window_count <<< "$X5_HYBRID_WINDOWS"
    advance=${X5_ADVANCE:-0}
    if [[ ! $advance =~ ^(0|[1-9][0-9]?)$ ]] ||
       (( advance >= first_window || window_count < 2 || first_window + window_count > 101 )); then
        echo 'Require 0 <= ADVANCE < FIRST, COUNT >= 2 and FIRST + COUNT <= 101.' >&2
        exit 2
    fi
    hybrid_plan=(--hybrid-windows "$first_window" "$window_count" --hybrid-advance "$advance")
elif [[ -n ${X5_HYBRID_INTERVAL:-} ]]; then
    hybrid_plan=(--hybrid-gop-interval "$X5_HYBRID_INTERVAL")
    if [[ -n ${X5_ADVANCE:-} ]]; then
        hybrid_plan+=(--hybrid-advance "$X5_ADVANCE")
    elif [[ ${X5_STAGGER:-1} == 1 ]]; then
        hybrid_plan+=(--hybrid-stagger)
    fi
fi
if [[ ${X5_ENCODER_DISPATCH:-0} == 1 ]] && {
    (( ! ${#hybrid_plan[@]} )) || [[ ${X5_ASYNC_HASH:-0} != 1 || ${X5_NATIVE_NVENC:-0} == 1 ]];
}; then
    echo 'X5_ENCODER_DISPATCH requires hybrid decoding and X5_ASYNC_HASH=1 with the SDK encoder.' >&2
    exit 2
fi
if (( ! ${#hybrid_plan[@]} )) && [[ ${X5_PLANAR_RING:-0} == 1 || ${X5_STAGED_UPLOAD:-0} == 1 ||
        ${X5_UPLOAD_AHEAD:-0} != 0 || (${X5_WAVEFRONT:-0} == 1 && ${X5_FLOWSTATE:-0} != 1) ||
        ${X5_STEP_GRAPH:-0} == 1 ]]; then
    echo 'Select X5_HYBRID_INTERVAL or X5_HYBRID_WINDOWS for the hybrid CUDA path.' >&2
    exit 2
fi
if [[ -n ${X5_SECONDARY_INTERVAL:-} && ( -z ${X5_HYBRID_INTERVAL:-} || ${X5_PARALLEL_GOPS:-0} != 1 ) ]]; then
    echo 'X5_SECONDARY_INTERVAL requires X5_HYBRID_INTERVAL and X5_PARALLEL_GOPS=1.' >&2
    exit 2
fi
if [[ -n ${X5_SECONDARY_DELAY:-} ]] && [[ -z ${X5_SECONDARY_INTERVAL:-} ||
     ! $X5_SECONDARY_DELAY =~ ^(0|[1-9][0-9]?)$ || ! $X5_SECONDARY_INTERVAL =~ ^[1-9][0-9]*$ ||
     $X5_SECONDARY_DELAY -ge $X5_SECONDARY_INTERVAL ]]; then
    echo 'X5_SECONDARY_DELAY requires 0 <= delay < X5_SECONDARY_INTERVAL.' >&2
    exit 2
fi
inverse_flags=()
if [[ ${X5_WAVEFRONT:-0} == 1 ]]; then
    inverse_flags+=(--wavefront)
fi
if [[ ${X5_PARALLEL_SUMS:-0} == 1 ]]; then
    if [[ ${X5_WAVEFRONT:-0} != 1 ]]; then
        echo 'X5_PARALLEL_SUMS requires X5_WAVEFRONT=1.' >&2
        exit 2
    fi
    inverse_flags+=(--parallel-sums)
fi
flow_flags=()
if [[ -n ${X5_NVENC_TUNING:-} && ( ${X5_NATIVE_NVENC:-0} != 1 || ! $X5_NVENC_TUNING =~ ^(hq|ll|ull)$ ) ]]; then
    echo 'X5_NVENC_TUNING requires X5_NATIVE_NVENC=1 and one of hq, ll or ull.' >&2
    exit 2
fi
if [[ ${X5_NVENC_EVENTS:-0} == 1 && ( ${X5_NATIVE_NVENC:-0} != 1 || ${X5_ASYNC_HASH:-0} != 1 ) ]]; then
    echo 'X5_NVENC_EVENTS requires X5_NATIVE_NVENC=1 and X5_ASYNC_HASH=1.' >&2
    exit 2
fi
if [[ ${X5_MAPPED_FLOW:-0} == 1 ]]; then
    flow_flags+=(-DX5_MAPPED_FLOW)
fi
if [[ -n ${X5_SPHERE_MAPS:-} ]]; then
    if [[ ! $X5_SPHERE_MAPS =~ ^(apply|verify)$ || ${X5_FLOW_AHEAD:-0} == 1 ]]; then
        echo 'Use X5_SPHERE_MAPS=verify or apply with X5_FLOW_AHEAD disabled.' >&2
        exit 2
    fi
    flow_flags+=(-DX5_SPHERE_MAPS)
fi
src=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -- "$1"
work=$(cd -- "$1" && pwd)
reference=${2:-"$work/native"}
cuda=${CUDA_HOME:-/usr/local/cuda}
nvcc=("$cuda/bin/nvcc" -O3 --cudart shared -std=c++17 "-arch=${CUDA_ARCH:-sm_89}"
      -shared -Xcompiler=-fPIC,-pthread -Xlinker=-rpath -Xlinker="$cuda/lib64")
capture=(python3 "$src/capture_stitch_draw.py")
output_flags=()
surfaces=24
if [[ ${X5_SOURCE_QUALITY:-0} == 1 ]]; then
    capture+=(--source-quality)
    output_flags+=(-DX5_SOURCE_QUALITY)
    surfaces=12
fi
if [[ -n ${X5_CPUS:-} ]]; then
    capture=(taskset -c "$X5_CPUS" "${capture[@]}")
fi
if (( $# == 2 )); then
    [[ ${X5_MP4_ONLY:-0} == 1 || -s "$reference/encoder-hashes.jsonl" ]] && test -s "$reference/stitched.mp4" || {
        echo "Missing reference hashes or MP4 in $reference" >&2
        exit 2
    }
fi

render_flags=("${output_flags[@]}")
if [[ ${X5_MAP_DELTAS:-0} == 1 ]]; then
    render_flags+=(-DX5_MAP_DELTAS)
fi
"${nvcc[@]}" "${render_flags[@]}" "$src/render_stitch.cu" "$src/sdk_render_bridge.cu" -lcuda -o "$work/sdk_render_bridge.so"
if [[ ${X5_STEP_GRAPH:-0} == 1 ]]; then
    "${nvcc[@]}" -DX5_FDS_STEP_GRAPH "$src/sdk_fds_step.cpp" "$src/sdk_inverse_pair.cpp" \
        "$src/temporal_median.cu" "$src/sdk_temporal_median.cu" "$src/sdk_weight_rows.cu" \
        -lcuda -o "$work/sdk_inverse_pair.so"
    ln -s sdk_inverse_pair.so "$work/sdk_temporal_median.so"
    ln -s sdk_inverse_pair.so "$work/sdk_weight_rows.so"
else
    "${nvcc[@]}" "$src/temporal_median.cu" "$src/sdk_temporal_median.cu" -o "$work/sdk_temporal_median.so"
    "${nvcc[@]}" "$src/sdk_weight_rows.cu" -o "$work/sdk_weight_rows.so"
fi
"${nvcc[@]}" "${flow_flags[@]}" "$src/sdk_flow_transfer.cu" -lcuda -o "$work/sdk_flow_transfer.so"
g++ -O3 -std=c++17 -fPIC -shared "${output_flags[@]}" "$src/sdk_draw_dispatch.cpp" -o "$work/sdk_draw_dispatch.so"
extra=()
if [[ ${X5_FLOWSTATE:-0} == 0 ]]; then
    extra+=(--cuda-seam-prefetch)
    if [[ ${X5_SOURCE_QUALITY:-0} != 1 ]]; then extra+=(--cuda-render-footprints); fi
elif [[ $flowstate_mapper != sdk ]]; then
    "${nvcc[@]}" --fmad=false -Xcompiler=-ffp-contract=off "$src/sdk_flowstate_map.cu" -lcuda \
        -o "$work/sdk_flowstate_map.so"
    extra+=(--cuda-flowstate-map "$work/sdk_flowstate_map.so")
    if [[ $flowstate_mapper == verify ]]; then extra+=(--verify-flowstate-maps); fi
fi
if [[ -n ${X5_SPHERE_MAPS:-} ]]; then
    extra+=(--cuda-sphere-maps "$X5_SPHERE_MAPS")
fi
if [[ ${X5_ASYNC_HASH:-0} == 1 ]]; then
    g++ -O3 -std=c++17 -pthread -fPIC -shared "${output_flags[@]}" -I"$cuda/include" "$src/sdk_nv12_ipc.cpp" \
        -lcuda -o "$work/sdk_nv12_ipc.so"
    extra+=(--async-encoder-hashes "$work/sdk_nv12_ipc.so")
    if [[ ${X5_ENCODER_DISPATCH:-0} == 1 ]]; then extra+=(--native-encoder-dispatch); fi
fi
if [[ -n ${X5_TBB_THREADS:-} ]]; then
    extra+=(--tbb-threads "$X5_TBB_THREADS")
fi
if [[ ${X5_NATIVE_NVENC:-0} == 1 ]]; then
    read -r -a enc_flags <<< "$(pkg-config --cflags ffnvcodec)"
    g++ -O3 -std=c++17 -pthread -shared -fPIC -I"$cuda/include" "${enc_flags[@]}" \
        "$src/sdk_nvenc.cpp" -lcuda -lnvidia-encode -o "$work/sdk_nvenc.so"
    extra+=(--native-nvenc "$work/sdk_nvenc.so")
    if [[ -n ${X5_NVENC_TUNING:-} ]]; then
        extra+=(--nvenc-tuning "$X5_NVENC_TUNING")
    fi
    if [[ ${X5_NVENC_EVENTS:-0} == 1 ]]; then
        extra+=(--nvenc-events)
    fi
fi
decode_flags=()
if [[ -n ${X5_NVDEC_TRACK0:-} || -n ${X5_NVDEC_TRACK1:-} ]]; then
    read -r -a nvcodec_flags <<< "$(pkg-config --cflags ffnvcodec)"
    decode_flags+=(-DX5_NVDEC_LANES -I"$cuda/include" "${nvcodec_flags[@]}" -lcuda -lnvcuvid)
    if [[ ${X5_NVDEC_TEST_PEER:-0} == 1 ]]; then
        decode_flags+=(-DX5_NVDEC_TEST_PEER)
    fi
    extra+=(--nvdec-devices "${X5_NVDEC_TRACK0:?}" "${X5_NVDEC_TRACK1:?}")
fi
if [[ -n ${X5_NVDEC_MAPPED:-} ]]; then
    extra+=(--nvdec-mapped "$X5_NVDEC_MAPPED")
fi
if [[ ${X5_NVDEC_EARLY:-0} == 1 ]]; then
    extra+=(--nvdec-early)
fi
if [[ ${X5_NVDEC_OVERLAP_COPY:-0} == 1 ]]; then
    extra+=(--nvdec-overlap-copy)
fi
g++ -O3 -std=c++17 -pthread -fPIC -shared "$src/sdk_decode_dispatch.cpp" "${decode_flags[@]}" -o "$work/sdk_decode_dispatch.so"
depth=${X5_AHEAD:-64}
if [[ ${X5_FLOW_AHEAD:-0} == 1 ]]; then
    g++ -O3 -std=c++17 -pthread -shared -fPIC -I"$cuda/include" "$src/sdk_flow_lookahead.cpp" -lcuda -o "$work/sdk_flow_lookahead.so"
    extra+=(--cuda-flow-ahead "$work/sdk_flow_lookahead.so")
fi
if [[ ${X5_FLOWSTATE:-0} != 1 ]] && { (( ${#hybrid_plan[@]} )) || [[ ${X5_FLOW_AHEAD:-0} == 1 ]]; }; then
    g++ -O3 -std=c++17 -fPIC -shared -pthread "$src/sdk_seam_luma_replay.cpp" -o "$work/sdk_seam_luma_replay.so"
    extra+=(--cuda-seam-match "$work/sdk_seam_luma_replay.so")
fi
if (( ${#hybrid_plan[@]} )) || [[ ${X5_WAVEFRONT:-0} == 1 ]]; then
    if [[ ${X5_STEP_GRAPH:-0} != 1 ]]; then
        g++ -O3 -std=c++17 -shared -fPIC -I"$cuda/include" "$src/sdk_inverse_pair.cpp" -lcuda -o "$work/sdk_inverse_pair.so"
    fi
    python3 "$src/build_inverse_pair.py" "${X5_INVERSE_PTX:-$src/../../../analysis/gpu/ptx/libMediaSDK.197.sm_87.ptx}" \
        "$work/guarded.cubin" --specialize --include-originals --ptxas "$cuda/bin/ptxas" "${inverse_flags[@]}"
    extra+=(--cuda-inverse-pair "$work/sdk_inverse_pair.so" "$work/guarded.cubin")
fi
if (( ${#hybrid_plan[@]} )); then
    depth=${X5_AHEAD:-112}
    ring_flags=()
    if [[ ${X5_PLANAR_RING:-0} == 1 ]]; then
        ring_flags+=(-DX5_PLANAR_RING)
        "${nvcc[@]}" "${ring_flags[@]}" -x cu "$src/sdk_hybrid_upload.cpp" -lcuda -o "$work/sdk_hybrid_upload.so"
    else
        g++ -O3 -std=c++17 -shared -fPIC -I"$cuda/include" "$src/sdk_hybrid_upload.cpp" -lcuda -o "$work/sdk_hybrid_upload.so"
    fi
    pkg_flags=$(pkg-config --cflags --libs libavformat libavcodec libavutil)
    read -r -a flags <<< "$pkg_flags"
    g++ -O3 -std=c++17 "${ring_flags[@]}" "$src/hybrid_cpu_decode.cpp" "${flags[@]}" -o "$work/hybrid_cpu_decode"
    extra+=(--hybrid-decode "$work/hybrid_cpu_decode" "$work/sdk_hybrid_upload.so"
            "${hybrid_plan[@]}")
    if [[ -n ${X5_TRACK1_INTERVAL:-} ]]; then
        extra+=(--hybrid-track1-interval "$X5_TRACK1_INTERVAL")
    fi
    if [[ ${X5_PARALLEL_GOPS:-0} == 1 ]]; then
        extra+=(--hybrid-parallel-gops)
    fi
    if [[ -n ${X5_SECONDARY_INTERVAL:-} ]]; then
        extra+=(--hybrid-secondary-interval "$X5_SECONDARY_INTERVAL" --hybrid-secondary-delay "${X5_SECONDARY_DELAY:-0}")
    fi
    if [[ ${X5_STAGED_UPLOAD:-0} == 1 ]]; then
        extra+=(--hybrid-staged-upload)
    fi
    if [[ ${X5_UPLOAD_AHEAD:-0} != 0 ]]; then
        extra+=(--hybrid-upload-ahead "$X5_UPLOAD_AHEAD")
    fi
    if [[ -n ${X5_TRACK0_CPUS:-} || -n ${X5_TRACK1_CPUS:-} ]]; then
        extra+=(--hybrid-worker-cpus "${X5_TRACK0_CPUS:?}" "${X5_TRACK1_CPUS:?}")
    fi
    if [[ -n ${X5_SECONDARY0_CPUS:-} || -n ${X5_SECONDARY1_CPUS:-} ]]; then
        extra+=(--hybrid-secondary-cpus "${X5_SECONDARY0_CPUS:?}" "${X5_SECONDARY1_CPUS:?}")
    fi
fi

if [[ -n ${X5_NVDEC_TRACK0:-} ]]; then
    depth=${X5_AHEAD:-32}
fi
# The neutral capture supplies the invariant XY raster positions. Only the
# unstabilized path also uses its fixed ZW sphere projection.
geometry_capture=("${capture[@]}")
if [[ ${X5_FLOWSTATE:-0} == 1 ]]; then capture+=(--flowstate); fi
if (( $# == 1 )); then
    native_checks=(--encoder --encoder-hashes --range 0 1)
    if [[ ${X5_MP4_ONLY:-0} == 1 ]]; then native_checks=(--range 0 1); fi
    /usr/bin/time -o "$work/reference-time.txt" -f 'wall=%e user=%U sys=%S' \
        "${capture[@]}" "$reference" --video "${native_checks[@]}"
fi
"${geometry_capture[@]}" "$work/geometry" --range 600 1 --probe geometry
out="$work/candidate"
checks=(--encoder-hashes --range 0 1)
if [[ ${X5_TAIL_ONLY:-0} == 1 || ${X5_MP4_ONLY:-0} == 1 ]]; then
    checks=(--encoder --range 12081 1)
fi
/usr/bin/time -o "$work/capture-time.txt" -f 'wall=%e user=%U sys=%S' \
    "${capture[@]}" "$out" --video "${checks[@]}" \
    --cuda-render "$work/sdk_render_bridge.so" "$work/geometry/draw-1-geometry.float4" \
    --cuda-render-bypass --cuda-render-decoder-inputs --cuda-render-decoder-bypass \
    --cuda-render-map-bypass --cuda-render-intermediate-bypass \
    --cuda-render-direct-encoder --cuda-render-async \
    --cuda-median-library "$work/sdk_temporal_median.so" \
    --cuda-flow-transfer-library "$work/sdk_flow_transfer.so" \
    --cuda-weight-rows-library "$work/sdk_weight_rows.so" \
    --cuda-seam-luma bypass --cuda-seam-pair --cuda-seam-decode-events \
    --discard-unused-video-track --nvenc-surfaces "$surfaces" \
    --native-draw-dispatch "$work/sdk_draw_dispatch.so" \
    --native-decode-dispatch "$work/sdk_decode_dispatch.so" --decode-ahead "$depth" "${extra[@]}"
compare_flags=()
if [[ ${X5_SOURCE_QUALITY:-0} == 1 ]]; then compare_flags+=(--source-quality); fi
if [[ ${X5_MP4_ONLY:-0} == 1 ]]; then compare_flags+=(--mp4-only); fi
if [[ ${X5_FLOWSTATE:-0} == 1 ]]; then compare_flags+=(--require-flowstate "$flowstate_mapper"); fi
if [[ ${X5_ENCODER_DISPATCH:-0} == 1 ]]; then compare_flags+=(--require-encoder-dispatch); fi
if [[ -n ${X5_HYBRID_WINDOWS:-} ]]; then
    compare_flags+=(--require-hybrid-windows "$first_window" "$window_count" "$advance")
fi
if [[ -n ${X5_NVENC_TUNING:-} ]]; then compare_flags+=(--require-nvenc-tuning "$X5_NVENC_TUNING"); fi
if [[ ${X5_TAIL_ONLY:-0} == 1 ]]; then compare_flags+=(--tail-only); fi
if [[ ${X5_WAVEFRONT:-0} == 1 ]]; then compare_flags+=(--require-wavefront); fi
if [[ ${X5_STEP_GRAPH:-0} == 1 ]]; then compare_flags+=(--require-step-graph); fi
if [[ ${X5_UPLOAD_AHEAD:-0} != 0 ]]; then compare_flags+=(--require-upload-ahead "$X5_UPLOAD_AHEAD"); fi
if [[ ${X5_STAGED_UPLOAD:-0} == 1 ]]; then compare_flags+=(--require-staged-upload); fi
if [[ -n ${X5_SECONDARY_INTERVAL:-} ]]; then
    compare_flags+=(--require-secondary-interval "$X5_SECONDARY_INTERVAL" --require-secondary-delay "${X5_SECONDARY_DELAY:-0}")
fi
if [[ ${X5_MAP_DELTAS:-0} == 1 ]]; then compare_flags+=(--require-map-deltas); fi
python3 "$src/compare_encoder_hashes.py" "$reference" "$out" "${compare_flags[@]}" | tee "$work/comparison.txt"
if [[ ${X5_MP4_ONLY:-0} != 1 ]]; then
    cmp "$reference/stitched.mp4" "$out/stitched.mp4"
    echo 'MP4 matches the reference byte for byte.' | tee -a "$work/comparison.txt"
fi
(cd -- "$work" && sha256sum candidate/stitched.mp4) | tee "$work/mp4.sha256"
grep 'cost =' "$out/sdk-output.log"
cat "$work/capture-time.txt"
