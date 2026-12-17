#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace x5 {

// Interleave two device-resident CV_32FC2 maps into one CV_32FC4 map.
// Each pitch is in bytes. Input and output storage must be disjoint.
cudaError_t merge_uv(const float2* left, size_t left_pitch,
                     const float2* right, size_t right_pitch,
                     float4* output, size_t output_pitch,
                     int width, int height, cudaStream_t stream);

}  // namespace x5
