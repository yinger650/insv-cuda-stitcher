#include "merge_uv.cuh"

namespace x5 {
namespace {

__global__ void interleave_uv(const float2* left, size_t left_pitch,
                              const float2* right, size_t right_pitch,
                              float4* output, size_t output_pitch,
                              int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const auto* left_row = reinterpret_cast<const float2*>(
        reinterpret_cast<const char*>(left) + y * left_pitch);
    const auto* right_row = reinterpret_cast<const float2*>(
        reinterpret_cast<const char*>(right) + y * right_pitch);
    auto* output_row = reinterpret_cast<float4*>(
        reinterpret_cast<char*>(output) + y * output_pitch);
    const float2 a = left_row[x];
    const float2 b = right_row[x];
    output_row[x] = make_float4(a.x, a.y, b.x, b.y);
}

}  // namespace

cudaError_t merge_uv(const float2* left, size_t left_pitch,
                     const float2* right, size_t right_pitch,
                     float4* output, size_t output_pitch,
                     int width, int height, cudaStream_t stream) {
    if (width <= 0 || height <= 0 || !left || !right || !output ||
        left_pitch < size_t(width) * sizeof(float2) ||
        right_pitch < size_t(width) * sizeof(float2) ||
        output_pitch < size_t(width) * sizeof(float4) ||
        left_pitch % alignof(float2) || right_pitch % alignof(float2) ||
        output_pitch % alignof(float4)) {
        return cudaErrorInvalidValue;
    }
    const dim3 tile(32, 4);
    const dim3 grid((unsigned(width) + tile.x - 1) / tile.x,
                    (unsigned(height) + tile.y - 1) / tile.y);
    interleave_uv<<<grid, tile, 0, stream>>>(left, left_pitch, right, right_pitch,
                                            output, output_pitch, width, height);
    return cudaGetLastError();
}

}  // namespace x5
