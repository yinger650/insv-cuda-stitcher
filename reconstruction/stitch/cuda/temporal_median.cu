#include "temporal_median.cuh"

#include <algorithm>
#include <cmath>
#include <limits>

namespace x5 {
namespace {

constexpr int block_size = 128;

__global__ void filter_active_rows(ActiveMedianBand first, ActiveMedianBand second) {
    const ActiveMedianBand band = blockIdx.y == 0 ? first : second;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= band.width * band.height) return;

    const int y = index / band.width;
    float& flow_x = band.flow[size_t(y) * band.stride + index % band.width].x;
    const float position = __fmul_rn(__fsub_rn(flow_x, band.origin), band.scale);
    if (!(position > -1.0f && position < float(band.bins))) return;
    const int current = __float2int_rz(position);
    const int2 history = band.history[index];
    int median = current;
    if (history.x >= 0) {
        median = min(history.x, current);
        if (history.y >= 0) median = max(median, min(max(history.x, current), history.y));
    }

    band.history[index] = make_int2(current, history.x);
    flow_x = __fadd_rn(__fdiv_rn(float(median), band.scale), band.origin);
}

bool valid(const ActiveMedianBand& band) {
    return band.flow && band.history && band.width > 0 && band.height > 0 && band.stride >= band.width
        && band.width <= std::numeric_limits<int>::max() / band.height
        && band.bins > 0 && band.bins <= (1 << 24)
        && std::isfinite(band.origin) && std::isfinite(band.scale) && band.scale != 0.0f;
}

}  // namespace

cudaError_t temporal_median_active(const ActiveMedianBand& first, const ActiveMedianBand& second,
                                  cudaStream_t stream) {
    if (!valid(first) || !valid(second)) return cudaErrorInvalidValue;
    const unsigned points = std::max(first.width * first.height, second.width * second.height);
    filter_active_rows<<<dim3((points + block_size - 1) / block_size, 2), block_size, 0, stream>>>(first, second);
    return cudaGetLastError();
}

cudaError_t temporal_median_active(const ActiveMedianBand& band, cudaStream_t stream) {
    if (!valid(band)) return cudaErrorInvalidValue;
    const unsigned points = band.width * band.height;
    filter_active_rows<<<(points + block_size - 1) / block_size, block_size, 0, stream>>>(band, {});
    return cudaGetLastError();
}

}  // namespace x5
