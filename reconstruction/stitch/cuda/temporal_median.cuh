#pragma once

#include <cuda_runtime.h>

namespace x5 {

struct ActiveMedianBand {
    float2* flow;
    int2* history;
    int width;
    int height;
    int stride;  // In float2 elements.
    float origin;
    float scale;
    int bins;
};

// X5's three-sample RunC2 configuration for all-active row masks.
// Initialize width * height history entries to {-1, -1} for each band.
// Reuse each band history in frame order on the same stream. Flow.x is
// updated in place. History contains the two most recent valid bin indices.
cudaError_t temporal_median_active(const ActiveMedianBand& first, const ActiveMedianBand& second,
                                  cudaStream_t stream);
cudaError_t temporal_median_active(const ActiveMedianBand& band, cudaStream_t stream);

}  // namespace x5
