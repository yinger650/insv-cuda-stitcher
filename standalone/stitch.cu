#include "stitch.hpp"
#include "seam.cuh"
#include "line_sampling.cuh"
#include "render_stitch.cuh"
#include "rolling_projection.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace insv {
namespace {
using namespace x5::rolling;
constexpr double pi = 3.14159265358979323846, step = 400 * pi / 180 / (belt_height - 1);
constexpr float center = 128.f / 255, rv = 1.5748f, gu = -.1873f, gv = -.4681f, bu = 1.8556f;
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(result));
}
template <class T> struct Buffer {
    T* p = nullptr;
    Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Textures {
    cudaTextureObject_t y = 0, uv = 0;
    static cudaTextureObject_t make(unsigned char* p, int w, int h, int pitch, bool chroma) {
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypePitch2D;
        auto& plane = resource.res.pitch2D;
        plane.devPtr = p;
        plane.desc = chroma ? cudaCreateChannelDesc<uchar2>() : cudaCreateChannelDesc<unsigned char>();
        plane.width = w;
        plane.height = h;
        plane.pitchInBytes = pitch;
        cudaTextureDesc mode{};
        mode.normalizedCoords = 1;
        mode.filterMode = cudaFilterModeLinear;
        mode.readMode = cudaReadModeNormalizedFloat;
        mode.addressMode[0] = mode.addressMode[1] = cudaAddressModeClamp;
        cudaTextureObject_t object;
        check(cudaCreateTextureObject(&object, &resource, &mode, nullptr));
        return object;
    }
    Textures(Surface src, int w, int h) : y(make(src.y, w, h, src.pitch, false)) {
        try {
            uv = make(src.uv, w / 2, h / 2, src.chroma_pitch, true);
        } catch (...) {
            cudaDestroyTextureObject(y);
            throw;
        }
    }
    ~Textures() {
        cudaDestroyTextureObject(y);
        cudaDestroyTextureObject(uv);
    }
    Textures(const Textures&) = delete;
    Textures& operator=(const Textures&) = delete;
};

__global__ void raster(float2* xy, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h)
        xy[y * w + x] = {__fmul_rz(x + .5f, __fdiv_rz(1.f, float(w))),
                         __fmul_rz(y + .5f, __fdiv_rz(1.f, float(h)))};
}

struct Site {
    float2 location;
    float weight;
};

__global__ void geometry(const double3* rays, Site* sites, float* alpha, double3 optical, double3 down) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    double3 ray = rays[i];
    double lat = asin(fmin(1., fmax(-1., ray.x)));
    double angle = atan2(-ray.y, ray.z);
    if (i / width == height - 1) angle = -pi;
    sites[i] = {{float(29.5 - tan(lat) / step), float(539.5 + angle / step)},
                float(fmin(1., fmax(0., .5 + lat * (180 / pi / 16))))};
    // The visible crossfade is narrower than the area influenced by flow.
    // At a pole use the nearest non-degenerate latitude.
    auto p = ray;
    if (i < width) p = rays[i + width];
    if (i >= cells - width) p = rays[i - width];
    double axis = p.x * optical.x + p.y * optical.y + p.z * optical.z;
    // Widen the angular blend approaching the nadir. The physical
    // mask, applied after optical flow, then sets the actual endpoints.
    double distance = p.x * down.x + p.y * down.y + p.z * down.z;
    double outer = cos(25 * pi / 180), inner = cos(10 * pi / 180);
    double degrees = 6 + 9 * fmin(1., fmax(0., (distance - outer) / (inner - outer)));
    alpha[i] = float(fmin(1., fmax(0., .5 + asin(fmin(1., fmax(-1., axis))) * (180 / pi / degrees))));
}

// Construct the two fixed sampling grids once. The second lens sees a
// reversed cylinder rotated by half a turn. Keep the angular arithmetic in
// float here: even subpixel offsets can change a patch's disparity choice.
std::vector<float2> cylinder() {
    constexpr float tau = float(2 * pi);
    constexpr float degrees = 400.f / (belt_height - 1);
    constexpr float distance = 360.f / degrees / tau;
    std::vector<float2> points(2 * belt_count);
    for (int k = 0; k < 2; ++k) {
        float yaw = k ? -float(pi) : 0;
        float c = std::cos(yaw), s = std::sin(yaw);
        for (int y = 0; y < belt_height; ++y) {
            float angle = float((y * degrees - 200.f) * pi / 180);
            float a = (k ? 1 : -1) * std::sin(angle), z = std::cos(angle);
            for (int x = 0; x < belt_width; ++x) {
                float u = (k ? x - 29.5f : 29.5f - x) / distance;
                float dx = c * u - s * a, dy = s * u + c * a;
                float norm = std::sqrt(dx * dx + dy * dy + z * z);
                float lon = std::fmod((tau - std::atan2(dy / norm, dx / norm)) + 2 * tau, tau);
                float lat = std::acos(std::clamp(z / norm, -1.f, 1.f));
                points[k * belt_count + y * belt_width + x] = {lon * width / tau,
                                                               float((height - 1) * lat / pi)};
            }
        }
    }
    return points;
}
__global__ void unroll(const float2* spheres, const float2* coord, float2* maps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * belt_count) return;
    float2 v = coord[i];
    int x = int(v.x), y = int(v.y);
    float dx = (1 - v.x) + x, dy = (1 - v.y) + y;
    float tl = dx * dy;
    float4 weights = {tl, dy - tl, dx - tl, ((1 - dx) - dy) + tl};
    x %= width;
    int j = (x + 1) % width;
    auto a = spheres + (i / belt_count) * cells + y * width;
    auto b = y == height - 1 ? a : a + width;
    maps[i] = {x5::line::weighted(a[x].x, a[j].x, b[x].x, b[j].x, weights),
               x5::line::weighted(a[x].y, a[j].y, b[x].y, b[j].y, weights)};
}

// The lens housing cuts into the visible image before it cuts into the
// matching belt. Project separate angular limits for the final crossfade.
constexpr int mask_side = 800, mask_area = mask_side * mask_side;
struct MaskProfile {
    float2 center;
    int radius;
    int count;
    float2 edge[6]; // degrees from nadir, squared pixel radius
};

// FOV limits are measured on the undisturbed, discretized projection grid.
// Keep the principal point in sensor coordinates. Scaling a pixel index
// (side-1) and scaling the sensor extent (side) give different centres.
struct Optics {
    const double3* rays;
    double2 center;
    double side;
};
__device__ double radius(const Parameters& p, Optics optics, double azimuth, double half_fov) {
    double t = half_fov * pi / 180, a = azimuth * pi / 180;
    double3 v = {sin(t) * sin(a), sin(t) * cos(a), cos(t)};
    auto q = p.camera;
    auto w = product(product({-q.x, -q.y, -q.z, q.w}, {v.x, v.y, v.z, 0}), q);
    double lon = atan2(-w.y, w.x) * width / (2 * pi);
    if (lon < 0) lon += width;
    double lat = acos(fmin(1., fmax(-1., w.z))) * (height - 1) / pi;
    int x = int(lon), y = min(int(lat), height - 2);
    double2 point{};
    for (int j = 0; j <= 1; ++j)
        for (int i = 0; i <= 1; ++i) {
            double2 uv;
            auto ray = optics.rays[(y + j) * width + (x + i) % width];
            project(p, ray, q, uv);
            double weight = (1 - fabs(lon - x - i)) * (1 - fabs(lat - y - j));
            point.x += uv.x * weight;
            point.y += uv.y * weight;
        }
    return hypot(point.x - optics.center.x, point.y - optics.center.y);
}

__global__ void profile(Parameters p, Optics optics, MaskProfile* dst, int k) {
    constexpr double2 stops[2][6] = {{{0, 90.5}, {11, 90.5}, {17, 92}, {33, 95.7}, {57, 97}},
                                     {{0, 91.5}, {10, 91.5}, {15, 92}, {20, 93}, {27, 94}, {40, 97}}};
    MaskProfile m{};
    float scale = mask_side / float(optics.side);
    m.center = {int(optics.side * (1 - optics.center.x)) * scale, int(optics.side * optics.center.y) * scale};
    m.count = k ? 6 : 5;
    m.radius = int(mask_side * radius(p, optics, 0, 97));
    for (int i = 0; i < m.count; ++i) {
        auto s = stops[k][i];
        double r = mask_side * radius(p, optics, s.x, s.y);
        m.edge[i] = {float(s.x), float(r * r)};
    }
    dst[k] = m;
}

__global__ void silhouette(const MaskProfile* profiles, unsigned char* binary) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * mask_area) return;
    int x = mask_side - 1 - i % mask_side, y = i % mask_area / mask_side;
    const auto& p = profiles[i / mask_area];
    int u = x - int(p.center.x), v = y - int(p.center.y);
    bool inside = u * u + v * v <= p.radius * p.radius;
    if (inside && y > p.center.y) {
        float dx = fabsf(x - p.center.x), dy = y - p.center.y;
        float angle = atan2f(dx, dy) * (180.f / float(pi));
        for (int j = 1; j < p.count; ++j) {
            float2 a = p.edge[j - 1], b = p.edge[j];
            if (angle >= b.x) continue;
            inside = dx * dx + dy * dy <= a.y + (angle - a.x) * (b.y - a.y) / (b.x - a.x);
            break;
        }
    }
    binary[i] = inside;
}

// Truncated 5x5 chamfer distance to the exterior. Only a four-pixel rim
// needs distance weights, so a local search suffices without an image library.
__global__ void feather(const unsigned char* binary, float* weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * mask_area) return;
    if (!binary[i]) {
        weights[i] = 0;
        return;
    }
    int x = i % mask_side, y = i % mask_area / mask_side;
    float best = 4.1f;
    for (int v = max(-4, -y); v <= min(4, mask_side - 1 - y); ++v)
        for (int u = max(-4, -x); u <= min(4, mask_side - 1 - x); ++u) {
            if (binary[i + v * mask_side + u]) continue;
            int hi = max(abs(u), abs(v)), lo = min(abs(u), abs(v));
            int knight = min(lo, hi - lo);
            best = fminf(best, knight * 2.1969f + (lo - knight) * 1.4f + (hi - lo - knight));
        }
    weights[i] = best / 4.1f;
}

__device__ float confidence(const float* mask, float u, float v) {
    float x = fminf(mask_side - 1, fmaxf(0, u * mask_side));
    float y = fminf(mask_side - 1, fmaxf(0, v * mask_side));
    int i = min(int(x), mask_side - 2), j = min(int(y), mask_side - 2);
    float fx = x - i, fy = y - j;
    const float* p = mask + j * mask_side + i;
    return (1 - fy) * ((1 - fx) * p[0] + fx * p[1]) + fy * ((1 - fx) * p[mask_side] + fx * p[mask_side + 1]);
}

__global__ void refine(const float4* uv, const float* mask, const float* base, float* alpha) {
    // One half-row contains one seam. Interpolate between the last two
    // fully visible endpoints near the camera body to suppress dark fringes.
    constexpr int n = width / 2;
    int x = threadIdx.x, y = blockIdx.x / 2;
    int i = blockIdx.x * n + x;
    float4 p = uv[i];
    float a = base[i] * confidence(mask, 2 * p.x, p.y);
    float b = (1 - base[i]) * confidence(mask + mask_area, 2 * p.z - 1, p.w);
    float value = a + b > 0 ? a / (a + b) : base[i];
    if (y > height * 4 / 5 && y < height - 1) {
        __shared__ int start, stop;
        __shared__ float row[n];
        if (!x) {
            start = n;
            stop = -1;
        }
        row[x] = value;
        __syncthreads();
        if (value > 0 && value < 1) {
            atomicMin(&start, x - 1);
            atomicMax(&stop, x + 1);
        }
        __syncthreads();
        if (start >= 0 && stop < n && x > start && x < stop)
            value = row[start] + (row[stop] - row[start]) * (float(x - start) / (stop - start));
    }
    alpha[i] = value;
}

// Body occlusion around the nadir varies with the lens barrel and the
// recorded calibration. Convert physical half-angles to image radii.
struct Aperture {
    int count;
    float2 center;
    float2 table[6]; // azimuth from +y in degrees, normalized radius
};

__global__ void aperture(Parameters p, Optics optics, Aperture* out, int k) {
    constexpr double2 stops[2][6] = {{{0, 92.5}, {11, 92.5}, {47, 100}},
                                     {{0, 92.5}, {10, 92.5}, {18, 94.5}, {24, 96}, {28, 97.5}, {42, 100}}};
    Aperture a{};
    a.count = k ? 6 : 3;
    a.center = {float(optics.center.x), float(optics.center.y)};
    for (int i = 0; i < a.count; ++i) {
        auto stop = stops[k][i];
        a.table[i] = {float(stop.x), float(radius(p, optics, stop.x, stop.y))};
    }
    out[k] = a;
}

__device__ bool visible(const Aperture& a, float2 uv) {
    float x = uv.x - a.center.x, y = uv.y - a.center.y;
    float az = atan2f(fabsf(x), y) * (180.f / float(pi));
    for (int i = 1; i < a.count; ++i) {
        auto lo = a.table[i - 1], hi = a.table[i];
        if (az > hi.x) continue;
        float r = lo.y + (hi.y - lo.y) * ((az - lo.x) / (hi.x - lo.x));
        return x * x + y * y <= r * r;
    }
    return true;
}

__global__ void overlap(const float2* maps, const Aperture* lens, unsigned char* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= belt_count) return;
    int x = i % belt_width, y = i / belt_width;
    bool valid = true;
    for (int k = 0; k < 2; ++k) {
        auto a = maps + k * belt_count;
        valid &= visible(lens[k], a[y * belt_width + x]);
        for (int j = max(y - 4, 0); valid && j <= min(y + 4, belt_height - 1); ++j)
            for (int u = max(x - 4, 0); u <= min(x + 4, belt_width - 1); ++u) {
                float2 p = a[j * belt_width + u];
                valid &= p.x > 0 && p.x <= 1 && p.y > 0 && p.y <= 1;
            }
    }
    mask[i] = valid;
}

__global__ void combine(const Site* sites, const float2* maps, const float2* flow, const float2* spheres,
                        float4* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    auto site = sites[i];
    float2 p[2] = {spheres[i], spheres[cells + i]};
    if (site.weight > 0 && site.weight < 1) {
        for (int k = 0; k < 2; ++k) {
            auto f = x5::line::sample<false, true>(flow + (1 - k) * belt_count, site.location);
            float w = k ? site.weight : 1 - site.weight;
            float2 coord = {fminf(59.f, fmaxf(0.f, site.location.x + w * f.x)),
                            fminf(1079.f, fmaxf(0.f, site.location.y + w * f.y))};
            auto u = x5::line::sample<true>(maps + k * belt_count, coord);
            if (u.x > 1e-8f && u.y > 1e-8f) p[k] = u;
        }
    }
    result[i] = {p[0].x * .5f, p[0].y, p[1].x * .5f + .5f, p[1].y};
}

double4 pack(Quat q) {
    return {q.v.x, q.v.y, q.v.z, q.w};
}
x5::SphereRotation rotation(Quat q) {
    // IMU basis (x,y,z) to shader basis (y,z,x).
    x5::SphereRotation r{};
    Vec basis[] = {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}};
    for (int i = 0; i < 3; ++i) {
        auto v = q.rotate(basis[i]);
        r.columns[i] = {float(v.y), float(v.z), float(v.x), 0};
    }
    return r;
}
} // namespace

struct Stitcher::State {
    const int side, w;
    Buffer<unsigned char> mid;
    Textures intermediate;
    Buffer<double3> rays{cells};
    Buffer<Site> sites{cells};
    Buffer<float2> spheres{2 * cells}, coord{2 * belt_count}, belts{2 * belt_count}, plane;
    Buffer<float4> uv{cells};
    Buffer<float> base{cells}, alpha{cells}, mask{2 * mask_area};
    Buffer<FlowStorage> flow{1};
    Buffer<Aperture> limits{2};
    unsigned frame = 0;
    Parameters lens[2]{};

    State(const Recording& rec, int size)
        : side(size), w(2 * side), mid(w * side * 3 / 2),
          intermediate({mid.p, mid.p + w * side, w, w}, w, side), plane(w * side) {
        double steps[] = {0, 2 * pi / width, pi / (height - 1)};
        auto sphere = make_rays(steps);
        check(cudaMemcpy(rays.p, sphere.data(), sizeof(double3) * cells, cudaMemcpyHostToDevice));
        check(cudaMemset(flow.p, 0, sizeof(FlowStorage)));
        check(cudaMemset(flow.p->history, 0xff, sizeof(flow.p->history)));
        auto v = rec.lenses[0].camera.inverse().rotate({0, 0, 1});
        auto g = rec.lenses[0].camera.inverse().rotate({0, 1, 0});
        geometry<<<(cells + 127) / 128, 128>>>(rays.p, sites.p, base.p, {v.x, v.y, v.z}, {g.x, g.y, g.z});
        auto points = cylinder();
        check(cudaMemcpy(coord.p, points.data(), points.size() * sizeof(float2), cudaMemcpyHostToDevice));
        raster<<<dim3((w + 31) / 32, (side + 7) / 8), dim3(32, 8)>>>(plane.p, w, side);
        check(cudaGetLastError());
        Buffer<MaskProfile> profiles(2);
        Buffer<unsigned char> raw(2 * mask_area);
        for (int i = 0; i < 2; ++i) {
            auto& cam = rec.lenses[i];
            std::copy(cam.projection.begin(), cam.projection.end(), lens[i].lens);
            lens[i].camera = lens[i].first = pack(cam.camera);
            lens[i].scale = {1. / (side - 1), 1. / (side - 1)};
            Optics optics{rays.p, {cam.center[0], cam.center[1]}, cam.crop_side};
            aperture<<<1, 1>>>(lens[i], optics, limits.p, i);
            profile<<<1, 1>>>(lens[i], optics, profiles.p, i);
        }
        silhouette<<<(2 * mask_area + 127) / 128, 128>>>(profiles.p, raw.p);
        feather<<<(2 * mask_area + 127) / 128, 128>>>(raw.p, mask.p);
        check(cudaGetLastError());
    }
};

Stitcher::Stitcher(const Recording& rec, int side) : state(new State(rec, side)) {}
Stitcher::~Stitcher() = default;

void Stitcher::render(const Surface& left, const Surface& right, const Sweep& sweep, Surface dst) {
    auto& s = *state;
    const int w = s.w, h = s.side;
    Textures a(left, h, h), b(right, h, h);
    auto q = sweep.rows[25];
    for (int i = 0; i < 2; ++i) {
        auto& cam = s.lens[i];
        cam.base = pack(q.inverse());
        std::transform(sweep.rows.begin(), sweep.rows.end(), cam.samples, pack);
        prepare_arcs(cam);
        compute<<<(cells + 63) / 64, 64>>>(cam, s.rays.p, s.spheres.p + i * cells);
    }
    unroll<<<(2 * belt_count + 127) / 128, 128>>>(s.spheres.p, s.coord.p, s.belts.p);
    check(cudaGetLastError());
    x5::PitchedSeamLuma first{left.y, left.pitch, s.belts.p, h};
    x5::PitchedSeamLuma second{right.y, right.pitch, s.belts.p + belt_count, h};
    check(x5::sample_seam_luma(first, &second, s.flow.p->luma, nullptr));
    overlap<<<(belt_count + 127) / 128, 128>>>(s.belts.p, s.limits.p, s.flow.p->mask);
    check(estimate(s.flow.p, s.frame, nullptr));
    combine<<<(cells + 127) / 128, 128>>>(s.sites.p, s.belts.p, s.flow.p->dense, s.spheres.p, s.uv.p);
    refine<<<height * 2, width / 2>>>(s.uv.p, s.mask.p, s.base.p, s.alpha.p);
    ++s.frame;
    check(cudaGetLastError());
    x5::StitchDraw draw{a.y, a.uv, b.y,    b.uv,   s.uv.p, s.alpha.p, width, height,
                        h,   h,    {1, 1}, center, rv,     gu,        gv,    bu};
    draw.plane_uv = s.plane.p;
    draw.rotation = rotation(q);
    check(
        x5::render_stitch_nv12(draw, {s.mid.p, s.mid.p + w * h, size_t(w), size_t(w), true}, w, h, nullptr));
    check(x5::render_plane_nv12({s.intermediate.y, s.intermediate.uv, center, rv, gu, gv, bu},
                                {dst.y, dst.uv, size_t(dst.pitch), size_t(dst.chroma_pitch)}, w, h, nullptr));
    check(cudaStreamSynchronize(nullptr));
}
} // namespace insv
