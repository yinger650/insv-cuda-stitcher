#!/usr/bin/env bash
# Run the tests that do not need a camera recording or the vendor SDK.
set -euo pipefail
cd -- "$(dirname -- "$0")/../reconstruction/stitch/cuda"
if (( $# > 1 )) || [[ -n ${1:-} && $1 != --cuda ]]; then
    echo "Usage: $0 [--cuda]" >&2
    exit 2
fi
work=$(mktemp -d)
cleanup() {
    rm -- "$work"/test_* 2>/dev/null || true
    rmdir -- "$work"
}
trap cleanup EXIT
python3 -m unittest discover -q
"${CXX:-g++}" -std=c++17 -O2 test_x5_idr.cpp -o "$work/test_idr"
"$work/test_idr"
echo "C++ IDR tests passed."
native=../../../standalone
"${CXX:-g++}" -std=c++17 -O2 -ffp-contract=off "$native"/{test,insv,stabilize}.cpp -o "$work/test_insv"
"$work/test_insv" "$work/test_fixture.insv"
if [[ ${1:-} == --cuda ]]; then
    nvcc=("${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 "-arch=${CUDA_ARCH:-sm_89}")
    "${nvcc[@]}" render_stitch.cu test_projection_ranges.cpp -o "$work/test_projection"
    "$work/test_projection"
    "${nvcc[@]}" test_stitch_map_deltas.cu -o "$work/test_maps"
    "$work/test_maps"
fi
