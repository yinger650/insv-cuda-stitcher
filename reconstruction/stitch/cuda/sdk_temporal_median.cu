#include "temporal_median.cuh"
#ifdef X5_FDS_STEP_GRAPH
#include "sdk_fds_step.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

// SDK 3.1.5 Linux x86-64 fields used by the replaced FDSFlowCuda::Calc block.
constexpr size_t fds_width = 0x4c, fds_height = 0x50, fds_filter = 0x1d0;
constexpr size_t fds_rows = 0xbd0, fds_rows_end = 0xbd8, fds_buffer = 0xd48, fds_stream = 0xec0;
constexpr size_t buffer_data = 0, buffer_bytes = 8, buffer_is_host = 12;
constexpr size_t filter_window = 0xf0, filter_origin = 0xf4, filter_scale = 0xf8, filter_bins = 0xfc;

template<typename T>
T field(const unsigned char* object, size_t offset) {
    T value;
    std::memcpy(&value, object + offset, sizeof(value));
    return value;
}

[[noreturn]] void fail(const char* reason) {
    std::fprintf(stderr, "CUDA RunC2 replacement failed: %s\n", reason);
    std::abort();
}

void check(cudaError_t status) {
    if (status != cudaSuccess) fail(cudaGetErrorString(status));
}

struct History {
    const void* filter = nullptr;
    cudaStream_t stream = nullptr;
    int2* device = nullptr;
};

// The fixed X5 experiment has two filters and one owned export process.
// CUDA releases the two device allocations when that process exits.
std::array<History, 2> histories;
std::mutex history_mutex;
std::atomic<unsigned> calls{0};

int2* history_for(const void* filter, cudaStream_t stream, int points) {
    std::lock_guard<std::mutex> lock(history_mutex);
    for (const auto& state : histories) {
        if (state.filter != filter) continue;
        if (state.stream != stream) fail("the filter changed CUDA streams");
        return state.device;
    }
    for (auto& state : histories) {
        if (state.filter) continue;
        const size_t bytes = size_t(points) * sizeof(int2);
        check(cudaMalloc(&state.device, bytes));
        check(cudaMemsetAsync(state.device, 255, bytes, stream));
        state.filter = filter;
        state.stream = stream;
        return state.device;
    }
    fail("an unexpected third filter was created");
}

}  // namespace

extern "C" void x5_apply_sdk_median(const unsigned char* fds) {
    const int width = field<int>(fds, fds_width), height = field<int>(fds, fds_height);
    const auto* filter = field<const unsigned char*>(fds, fds_filter);
    const auto* buffer = field<const unsigned char*>(fds, fds_buffer);
    const auto* rows = field<const unsigned char*>(fds, fds_rows);
    const auto* rows_end = field<const unsigned char*>(fds, fds_rows_end);
    const auto stream = field<cudaStream_t>(fds, fds_stream);
    if (width != 8 || height != 178 || !filter || !buffer || !rows || rows_end != rows + height ||
        !stream || field<int>(filter, filter_window) != 3 || field<int>(filter, filter_bins) != 159 ||
        field<unsigned char>(buffer, buffer_is_host) != 0 ||
        field<unsigned>(buffer, buffer_bytes) < width * height * sizeof(float2)) {
        fail("unsupported FDS buffer or filter configuration");
    }
    if (std::find(rows, rows_end, 0) != rows_end) fail("an inactive row requires the native filter");
    const float origin = field<float>(filter, filter_origin), scale = field<float>(filter, filter_scale);
    if (scale != 10.0f && scale != -10.0f) fail("unexpected bin scale");
    const x5::ActiveMedianBand band{
        field<float2*>(buffer, buffer_data), history_for(filter, stream, width * height),
        width, height, width, origin, scale, 159,
    };
    bool launch = true, wait = true;
#ifdef X5_FDS_STEP_GRAPH
    const auto mode = x5_step_median(stream, band);
    launch = mode != StepMode::replay;
    wait = mode == StepMode::native;
#endif
    if (launch) check(x5::temporal_median_active(band, stream));
    // Captured steps synchronize at Calc's final wait on this same stream.
    if (wait) check(cudaStreamSynchronize(stream));
    calls.fetch_add(1, std::memory_order_relaxed);
}

extern "C" unsigned x5_sdk_median_calls() {
    return calls.load(std::memory_order_relaxed);
}

extern "C" void x5_sdk_median_checkpoint(const unsigned char* fds, void* host, size_t bytes, bool restore) {
    const int width = field<int>(fds, fds_width), height = field<int>(fds, fds_height);
    const auto* filter = field<const unsigned char*>(fds, fds_filter);
    const auto stream = field<cudaStream_t>(fds, fds_stream);
    if (width != 8 || height != 178 || !filter || !stream || !host ||
        bytes != size_t(width) * height * sizeof(int2) ||
        field<int>(filter, filter_window) != 3 || field<int>(filter, filter_bins) != 159) {
        fail("unexpected temporal median checkpoint layout");
    }
    auto* state = history_for(filter, stream, width * height);
    if (restore) check(cudaMemcpyAsync(state, host, bytes, cudaMemcpyHostToDevice, stream));
    else check(cudaMemcpyAsync(host, state, bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

// Compact checkpoints retain the SDK's two five-row blend bands. Outside
// these rows the previous dense flow is the FDS level-1 pyramid upsampled
// by ResizeLinearF32C2ReplicateMulF32Kel. Preserve its PTX rounding order.
namespace {
constexpr unsigned coarse_plane = 30 * 540 * 2, dense_plane = 60 * 1080 * 2;
constexpr unsigned band_plane = 60 * 10 * 2;

__device__ float flow_fma(float w, float value, float acc) {
    float result;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(w), "f"(value), "f"(acc));
    return result;
}

__device__ float flow_mul(float a, float b) {
    float result;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__global__ void expand_flow(const float* coarse, const float* bands, float* dense) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * dense_plane) return;
    const int side = i / dense_plane;
    const int y = i / 120 % 1080, col = i % 120;
    if ((y >= 51 && y < 56) || (y >= 1022 && y < 1027)) {
        const int row = y < 56 ? y - 51 : y - 1022 + 5;
        dense[i] = bands[side * band_plane + row * 120 + col];
        return;
    }
    // Half-pixel coordinates in exact quarter-pixel units, clamped to the edge.
    const int u = min(max(2 * (col / 2) - 1, 0), 29 * 4);
    const int v = min(max(2 * y - 1, 0), 539 * 4);
    const int x0 = u / 4, x1 = min(x0 + 1, 29);
    const int y0 = v / 4, y1 = min(y0 + 1, 539);
    const float a = 1.f - (u % 4) * .25f, b = 1.f - (v % 4) * .25f, w = a * b;
    const auto* src = coarse + side * coarse_plane + (col & 1);
    float sum = flow_mul(b - w, src[60 * y0 + 2 * x1]);
    sum = flow_fma(w, src[60 * y0 + 2 * x0], sum);
    sum = flow_fma(a - w, src[60 * y1 + 2 * x0], sum);
    sum = flow_fma(1.f - a - b + w, src[60 * y1 + 2 * x1], sum);
    dense[i] = flow_mul(2.f, sum);
}
}  // namespace

// Called once at shard startup, before the first SDK optical flow upload.
extern "C" void x5_expand_checkpoint_flow(const void* negative, const void* positive,
                                          const void* bands, void* dense) {
    float* device = nullptr;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&device, 2 * (coarse_plane + band_plane + dense_plane) * sizeof(float)));
    auto* patch = device + 2 * coarse_plane;
    auto* output = patch + 2 * band_plane;
    check(cudaMemcpyAsync(device, negative, coarse_plane * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(device + coarse_plane, positive, coarse_plane * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(patch, bands, 2 * band_plane * sizeof(float), cudaMemcpyHostToDevice, stream));
    expand_flow<<<(2 * dense_plane + 255) / 256, 256, 0, stream>>>(device, patch, output);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(dense, output, 2 * dense_plane * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaFree(device));
    check(cudaStreamDestroy(stream));
}
