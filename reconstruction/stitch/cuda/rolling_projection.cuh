#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <vector>

// Double-precision rolling-shutter projection. Compile with --fmad=false.
// No runtime data except lens parameters, a sphere grid and a pose sweep.
namespace x5::rolling {
using Quaternion = double4;  // Eigen XYZW
constexpr int width = 200, height = 100, cells = width * height;
constexpr size_t map_bytes = cells * sizeof(float2);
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
inline void prepare_arcs(Parameters& p) {
    for (int i = 0; i < intervals; ++i) {
        const auto a = p.samples[i], b = p.samples[i + 1];
        const double dot = (a.z*b.z + a.x*b.x) + (a.w*b.w + a.y*b.y);
        const double angle = std::abs(dot) >= 0.9999999999999998 ? 0 : std::acos(std::abs(dot));
        p.arcs[i] = {angle, std::copysign(angle == 0 ? 1 : std::sin(angle), dot)};
    }
}

inline std::vector<double3> make_rays(const double* geometry) {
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
        const int i = min(int(position), intervals - 1);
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
        const double dx = p.lens[16] * (uv.x - before.x);
        const double dy = p.lens[17] * (uv.y - before.y);
        if (sqrt(dx*dx + dy*dy) < 4) break;
    }
    const bool valid = project(p, v, pose(p, uv.y), uv);
    output[i] = valid ? make_float2(float(uv.x), float(uv.y)) : make_float2(-1, -1);
}

} // namespace x5::rolling
