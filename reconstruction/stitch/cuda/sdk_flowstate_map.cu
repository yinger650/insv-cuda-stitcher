// MediaSDK 3.1.5 Linux x86-64, X5 dual 2880x2880, CPU blender.
// Build separately with --fmad=false and -Xcompiler=-ffp-contract=off.
// Keep the SDK's pose filter, sampling times and 51 rolling-shutter quaternions.
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rolling_projection.cuh"

namespace {
using namespace x5::rolling;
constexpr double lens_size = 2880.0;

using Map = void (*)(void*, void*, const Quaternion*, const Quaternion*, const Quaternion*, int,
                     const double2*, const double2*);
Map original;
std::uintptr_t sdk;
bool verify;
std::atomic<unsigned> calls{0}, comparisons{0};

template<class T>
T field(const void* pointer, size_t offset) {
    T x;
    std::memcpy(&x, static_cast<const unsigned char*>(pointer) + offset, sizeof(T));
    return x;
}

[[noreturn]] void fail(const char* error) {
    std::fprintf(stderr, "X5 FlowState map: %s\n", error);
    std::abort();
}

void check(cudaError_t status) {
    if (status != cudaSuccess) fail(cudaGetErrorString(status));
}

struct State {
    cudaStream_t stream = nullptr;
    CUcontext context = nullptr;
    double3* rays = nullptr;
    float2 *out = nullptr, *host = nullptr;
    float2* pending = nullptr;
    const void* first_camera = nullptr;

    void initialize(const double* geometry) {
        check(cudaFree(nullptr));
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) fail("missing CUDA context");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto values = make_rays(geometry);
        check(cudaMalloc(&rays, cells * sizeof(double3)));
        check(cudaMalloc(&out, 2 * map_bytes));
        check(cudaMallocHost(&host, 2 * map_bytes));
        check(cudaMemcpy(rays, values.data(), cells * sizeof(double3), cudaMemcpyHostToDevice));
    }
};
// Allocations live for the owned SDK process. Each render thread has its own
// stream and staging area, including when TBB is active elsewhere in the SDK.
thread_local State state;
}  // namespace

extern "C" void x5_configure_flowstate_map(std::uintptr_t base, Map fn, int compare) {
    sdk = base;
    original = fn;
    verify = compare != 0;
}

extern "C" void x5_flowstate_map_counts(unsigned* counts) {
    counts[0] = calls.load();
    counts[1] = comparisons.load();
}

extern "C" void x5_flowstate_map(void* self, void* mat, const Quaternion* base, const Quaternion* camera,
                                 const Quaternion* first, int mode, const double2* scale, const double2* delta) {
    // Check the loaded mapper, camera model, Eigen view, sweep axis and field
    // values before using the layouts of the version-checked SDK.
    if (!self || !mat || !base || !camera || !first || !scale || !delta ||
        field<long>(mat, 8) != height || field<long>(mat, 16) != width || field<long>(mat, 24) != width ||
        (mode & 255) != 1 || field<std::uintptr_t>(self, 0x38) != sdk + 0x6758040 ||
        delta->x != 0 || delta->y != 0 || scale->x != 1 || scale->y != 1)
        fail("unsupported projection, scan direction or map layout");
    const void* info = field<void*>(self, 0x20);
    const void* lens = info ? field<void*>(info, 0) : nullptr;
    const void* functions = lens ? field<void*>(lens, 0) : nullptr;
    const auto* samples = field<Quaternion*>(self, 0xa8);
    auto* dst = field<float2*>(mat, 0);
    if (!functions || field<std::uintptr_t>(functions, 0x28) != sdk + 0x633a050 || !dst || !samples ||
        field<Quaternion*>(self, 0xb0) != samples + intervals + 1)
        fail("unexpected lens type or quaternion table");
    const auto* cal = field<double*>(lens, 8);
    const auto* g = static_cast<const double*>(info) + 2;
    if (!cal || cal[16] != lens_size || cal[17] != lens_size || g[0] != 0 ||
        g[1] != 0.031415926535897934 || g[2] != 0.03173325912716963 ||
        g[5] != 1.0 / (lens_size - 1) || g[6] != g[5])
        fail("unexpected X5 calibration geometry");

    Parameters p{};
    p.base = *base;
    p.camera = *camera;
    p.first = *first;
    std::memcpy(p.samples, samples, sizeof(p.samples));
    std::memcpy(p.lens, cal, sizeof(p.lens));
    p.scale = {g[5], g[6]};
    prepare_arcs(p);
    if (!state.stream) state.initialize(g);
    if (cuCtxPushCurrent(state.context) != CUDA_SUCCESS) fail("cannot activate render context");
    // MultiFlowstateSystem::getEquirectangleFlowMap creates consecutive
    // views over the same output matrix and reads them after both lenses.
    const bool second = state.pending != nullptr;
    if (second && (dst != state.pending + cells || self == state.first_camera))
        fail("expected the adjacent second X5 lens");
    compute<<<(cells + 63) / 64, 64, 0, state.stream>>>(p, state.rays, state.out + (second ? cells : 0));
    check(cudaGetLastError());
    if (second) check(cudaMemcpyAsync(state.host, state.out, 2 * map_bytes, cudaMemcpyDeviceToHost, state.stream));
    if (verify) original(self, mat, base, camera, first, mode, scale, delta);
    if (!second) {
        if (cuCtxPopCurrent(nullptr) != CUDA_SUCCESS) fail("cannot restore render context");
        state.pending = dst;
        state.first_camera = self;
        return;
    }
    check(cudaStreamSynchronize(state.stream));
    if (cuCtxPopCurrent(nullptr) != CUDA_SUCCESS) fail("cannot restore render context");
    if (verify) {
        if (std::memcmp(state.pending, state.host, 2 * map_bytes) != 0)
            fail("CUDA map differs from FlowMapCpu");
        comparisons += 2;
    } else {
        std::memcpy(state.pending, state.host, 2 * map_bytes);
    }
    state.pending = nullptr;
    calls += 2;
}
