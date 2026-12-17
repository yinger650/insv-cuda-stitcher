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

namespace {
using Quaternion = double4;  // Eigen XYZW
constexpr int width = 200, height = 100, cells = width * height;
constexpr size_t map_bytes = cells * sizeof(float2);
constexpr double lens_size = 2880.0;
constexpr int intervals = 50;

struct Parameters {
    Quaternion base, camera, first;
    Quaternion samples[intervals + 1];
    double2 arcs[intervals];
    double lens[25];
    double2 scale;
};
static_assert(sizeof(Parameters) < 4096);

// The dot product and multiplication group terms as in the SDK's Eigen SSE2
// path. Compute shared slerp coefficients once per interval on the CPU.
void prepare_arcs(Parameters& p) {
    for (int i = 0; i < intervals; ++i) {
        const auto a = p.samples[i], b = p.samples[i + 1];
        const double dot = (a.z*b.z + a.x*b.x) + (a.w*b.w + a.y*b.y);
        const double angle = std::abs(dot) >= 0.9999999999999998 ? 0 : std::acos(std::abs(dot));
        p.arcs[i] = {angle, std::copysign(angle == 0 ? 1 : std::sin(angle), dot)};
    }
}

std::vector<double3> make_rays(const double* geometry) {
    std::vector<double3> rays(cells);
    for (int i = 0; i < cells; ++i) {
        const double phi = 1.5707963267948966 - (i / width) * geometry[2];
        const double theta = (6.283185307179586 - geometry[0]) - (i % width) * geometry[1];
        rays[i] = {std::cos(phi) * std::cos(theta), std::cos(phi) * std::sin(theta), std::sin(phi)};
    }
    return rays;
}

__device__ Quaternion product(Quaternion a, Quaternion b) {
    return {(a.y*b.z + a.w*b.x) - (a.z*b.y - a.x*b.w),
            (a.y*b.w + a.w*b.y) + (a.z*b.x - a.x*b.z),
            (a.w*b.z - a.y*b.x) + (a.x*b.y + a.z*b.w),
            (a.w*b.w - a.y*b.y) - (a.x*b.x + a.z*b.z)};
}

__device__ Quaternion pose(const Parameters& p, double y) {
    Quaternion q;
    if (y < 0) {
        q = p.samples[0];
    } else if (y >= 1) {
        q = p.samples[intervals];
    } else {
        const double position = y * intervals;
        const int i = int(position);
        const double t = position - i;
        const double2 arc = p.arcs[i];
        double a = 1 - t, b = t;
        if (arc.x > 0) {
            a = sin(a * arc.x) / fabs(arc.y);
            b = sin(b * arc.x) / fabs(arc.y);
        }
        if (arc.y < 0) b = -b;
        const auto l = p.samples[i], r = p.samples[i + 1];
        q = {a*l.x + b*r.x, a*l.y + b*r.y, a*l.z + b*r.z, a*l.w + b*r.w};
    }
    return product(product(p.camera, q), p.base);
}

// Rotate the equirectangular ray, then apply OmniProjection<RadtanDistortPro>.
// Keep all intermediate coordinates in double until the final Eigen float map.
__device__ bool project(const Parameters& p, double3 v, Quaternion q, double2& uv) {
    const double dx = 2 * (q.y*v.z - q.z*v.y);
    const double dy = 2 * (q.z*v.x - q.x*v.z);
    const double dz = 2 * (q.x*v.y - q.y*v.x);
    double x = (v.x + q.w*dx) + (q.y*dz - q.z*dy);
    double y = (v.y + q.w*dy) + (q.z*dx - q.x*dz);
    const double z = (v.z + q.w*dz) + (q.x*dy - q.y*dx);
    const auto* k = p.lens;
    const double xy = x*x + y*y;
    if (xy == 0) {
        uv = {k[0] * p.scale.x, k[1] * p.scale.y};
        return true;
    }
    const double norm = sqrt(xy + z*z);
    if (z / norm < k[23] - 0.01) {
        uv = {-p.scale.x, -p.scale.y};
        return false;
    }
    const double inv = 1.0 / (norm * k[22] + z);
    x *= inv;
    y *= inv;
    const double xx = x*x, yy = y*y, r = xx + yy;
    const double r2 = r*r, r3 = r*r2, r4 = r*r3, r5 = r*r4;
    const double radial = 1 + k[2]*r + k[3]*r2 + k[4]*r3 + k[5]*r4 + k[6]*r5;
    const double a = k[7] + k[9]*r, b = k[8] + k[10]*r;
    const double px = x*radial + a*(2*xx + r) + 2*b*(x*y) + k[11]*r + k[13]*r2;
    const double py = y*radial + b*(2*yy + r) + 2*a*(x*y) + k[12]*r + k[14]*r2;
    uv = {(px*k[18]*k[24] + k[0]) * p.scale.x, (py*k[19] + k[1]) * p.scale.y};
    return true;
}

__global__ void compute(Parameters p, const double3* rays, float2* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const auto v = rays[i];
    double2 uv;
    if (!project(p, v, p.first, uv)) {
        output[i] = {-1, -1};
        return;
    }
    // Row time depends on the projected row. The CPU loop does up to four
    // refinements, stops at a 4-pixel displacement, then projects once more.
    #pragma unroll 1
    for (int iteration = 0; iteration < 4; ++iteration) {
        const double2 before = uv;
        project(p, v, pose(p, uv.y), uv);
        const double dx = lens_size * (uv.x - before.x);
        const double dy = lens_size * (uv.y - before.y);
        if (sqrt(dx*dx + dy*dy) < 4) break;
    }
    const bool valid = project(p, v, pose(p, uv.y), uv);
    output[i] = valid ? make_float2(float(uv.x), float(uv.y)) : make_float2(-1, -1);
}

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
