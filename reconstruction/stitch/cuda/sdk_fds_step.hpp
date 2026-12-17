#pragma once

// Opt-in, single-export implementation shared by the inverse, work-row and
// RunC2 hooks. Each of the two SDK workers owns one private CUDA stream.
#include <cuda.h>
#include "temporal_median.cuh"

enum class StepMode { native, capture, replay };
StepMode x5_step_median(cudaStream_t stream, const x5::ActiveMedianBand& band);
bool x5_step_rows(cudaStream_t stream, const unsigned char* fine, unsigned char* coarse);
bool x5_step_launch(cudaStream_t stream, const void* stub, dim3 grid, dim3 block,
                    size_t shared, void** args, CUfunction pair = nullptr);
bool x5_step_active();
