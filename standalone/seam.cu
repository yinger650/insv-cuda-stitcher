// Bidirectional dense inverse search. Two independent directions share one
// cylindrical grid and the validity mask for the intersection of both lenses.
#include "seam.cuh"
#include "line_sampling.cuh"
#include "temporal_median.cuh"

namespace insv {
namespace {
constexpr float disparity = .7407f / (400.f / belt_height) * .5f;
constexpr int threads = 128;
constexpr unsigned blocks(int n) {
    return (n + threads - 1) / threads;
}
__device__ int index1d() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}
__device__ int border(int p, int size) {
    return min(size - 1, max(p, 0));
}
__device__ int reflect(int p, int size) {
    return min(abs(p), 2 * size - 2 - p);
}
__device__ float2 add(float2 a, float2 b) {
    return {a.x + b.x, a.y + b.y};
}
__device__ float2 scale(float2 a, float t) {
    return {a.x * t, a.y * t};
}
__device__ float2 interpolate(float2 a, float2 b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
}
__device__ float2 resize(const float2* data, int w, int h, int x, int y) {
    float fx = x * .5f - .25f, fy = y * .5f - .25f;
    int i = __float2int_rd(fx), j = __float2int_rd(fy);
    const float2 *top = data + border(j, h) * w, *bottom = data + border(j + 1, h) * w;
    int l = border(i, w), r = border(i + 1, w);
    return scale(
        interpolate(interpolate(top[l], top[r], fx - i), interpolate(bottom[l], bottom[r], fx - i), fy - j),
        2);
}
__device__ unsigned char area(const unsigned char* a, int w, int x, int y) {
    auto p = a + 2 * y * w + 2 * x;
    return (p[0] + p[1] + p[w] + p[w + 1] + 2) >> 2;
}

// Build a local histogram in each direction. Average the middle half of
// each distribution so bright lamps and blocked pixels do not set the bias.
// Each rectangle uses the common valid columns of eight half-resolution rows.
__global__ void compensate(FlowStorage* s) {
    int row = blockIdx.x, x = threadIdx.x;
    __shared__ int hist[2][256], count, valid[8], lo[2], hi[2];
    hist[0][x] = hist[1][x] = 0;
    if (x == 0) count = 0;
    if (x < 2) {
        lo[x] = 5;
        hi[x] = 25;
    }
    __syncthreads();
    if (x < 8) valid[x] = 0;
    __syncthreads();
    if (x < 8 * 30) {
        int u = x % 30, y = (row + x / 30 - 4 + Fine::h) % Fine::h;
        auto p = s->mask + y * 2 * belt_width + u * 2;
        if (p[0] | p[1] | p[belt_width] | p[belt_width + 1]) atomicOr(&valid[x / 30], 1 << u);
    }
    __syncthreads();
    if (x < 8) {
        int j = row + x - 4;
        int part = j < 0 || j >= Fine::h;
        atomicMax(&lo[part], __ffs(valid[x]) - 1);
        atomicMin(&hi[part], 31 - __clz(valid[x]));
    }
    __syncthreads();
    if (x < 8 * 30) {
        int u = x % 30, j = row + x / 30 - 4, part = j < 0 || j >= Fine::h;
        int y = (j + Fine::h) % Fine::h;
        if (u >= lo[part] && u < hi[part]) {
            atomicAdd(&hist[0][area(s->luma, belt_width, u, y)], 1);
            atomicAdd(&hist[1][area(s->luma + belt_count, belt_width, u, y)], 1);
            atomicAdd(&count, 1);
        }
    }
    __syncthreads();
    if (x == 0) {
        int start = count / 4, end = count * 3 / 4, sums[2] = {};
        for (int k = 0; k < 2; ++k) {
            int pos = 0;
            for (int i = 0; i < 256 && pos < end; ++i) {
                int next = pos + hist[k][i];
                sums[k] += i * max(0, min(next, end) - max(pos, start));
                pos = next;
            }
        }
        float divisor = max(1, end - start);
        s->offset[row] = sums[1] / divisor - sums[0] / divisor;
    }
}

__global__ void select_lens(FlowStorage* s) {
    float sum = 0;
    for (float v : s->offset)
        sum += v;
    s->adjust_right = sum < 0;
}

__global__ void smooth(FlowStorage* s) {
    int i = index1d();
    if (i >= 2 * belt_count) return;
    int x = i % belt_width, y = i % belt_count / belt_width;
    const unsigned char* a = s->luma + i / belt_count * belt_count;
    // Five-tap Gaussian, sigma 0.8, reflected image boundary.
    constexpr float g[] = {.49911642f, .22851215f, .02192964f};
    float total = 0;
    for (int j = -2; j <= 2; ++j) {
        int r = reflect(y + j, belt_height);
        float t = r * .5f - .25f;
        int low = __float2int_rd(t);
        float delta = (i >= belt_count) == s->adjust_right
                          ? (1 - (t - low)) * s->offset[border(low, Fine::h)] +
                                (t - low) * s->offset[border(low + 1, Fine::h)]
                          : 0;
        if (s->adjust_right) delta = -delta;
        float partial = 0;
        for (int k = -2; k <= 2; ++k) {
            int z = a[r * belt_width + reflect(x + k, belt_width)];
            partial += g[abs(k)] * min(255, max(0, __float2int_rn(z + delta)));
        }
        total += g[abs(j)] * partial;
    }
    s->blurred[i] = static_cast<unsigned char>(min(255.f, total));
}

// Compare both lenses with their slowly changing luminance baselines.
// A 12 by 20 neighbourhood promotes coherent changes, including small
// moving objects whose edges would vanish in the two area reductions.
__global__ void movement(FlowStorage* s, bool first) {
    int i = index1d();
    if (i >= belt_count) return;
    int delta = 0;
    for (int k = 0; k < 2; ++k) {
        int j = i + k * belt_count;
        int v = s->blurred[j], old = s->background[j];
        delta = max(delta, abs(v - old));
        s->background[j] = first ? v : int(.7f * old + .3f * v);
    }
    s->motion[i] = delta >= 10;
}
__global__ void accumulate(FlowStorage* s) {
    int i = index1d();
    if (i >= belt_count) return;
    int x = i % belt_width, y = i / belt_width;
    int lo = max(x - 6, 0), hi = min(x + 6, belt_width - 1);
    int start = max(y - 10, 0), end = min(y + 10, belt_height - 1);
    int area = (hi - lo) * (end - start);
    int n = 0;
    for (int j = start + 1; j <= end; ++j)
        for (int u = lo + 1; u <= hi; ++u)
            n += s->motion[j * belt_width + u];
    s->region[i] = n >= area / 5 ? 255 : s->motion[i];
}

template <class L> __global__ void update(L* l, const float2* previous) {
    int i = index1d();
    if (i >= 2 * L::area || l->motion[i % L::area]) return;
    constexpr int step = belt_width / L::w;
    int x = (i % L::w) * step + step / 2 - 1;
    int y = (i % L::area / L::w) * step + step / 2 - 1;
    auto p = previous + i / L::area * belt_count + y * belt_width + x;
    auto old = scale(add(add(p[0], p[1]), add(p[belt_width], p[belt_width + 1])), .25f / step);
    l->field[i] = add(scale(old, .98f), scale(l->field[i], .02f));
}

// The 400 degree belt has duplicate samples across the longitude wrap.
// Use the same displacement on the two sides of its narrow blending zone.
__global__ void wrap(FlowStorage* s) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    constexpr int group = x5::line::band_rows * belt_width;
    if (i >= 2 * group) return;
    int row = i / belt_width % x5::line::band_rows;
    auto flow = s->dense + (i / group) * belt_count;
    int x = i % belt_width;
    auto common = x5::line::flow_at(flow, x, x5::line::first_row + row);
    flow[(x5::line::first_row + row) * belt_width + x] = common;
    flow[(x5::line::second_row + row) * belt_width + x] = common;
}

template <class L>
__global__ void reduce(L* layer, const unsigned char* data, const unsigned char* mask,
                       const unsigned char* motion) {
    int i = index1d();
    if (i >= 2 * L::area) return;
    int x = i % L::w, y = i % L::area / L::w;
    layer->image[i] = area(data + (i / L::area) * 4 * L::area, 2 * L::w, x, y);
    if (i < L::area) {
        layer->mask[i] = mask[4 * y * L::w + 2 * x];
        layer->motion[i] = area(motion, 2 * L::w, x, y);
    }
}

template <class L> __global__ void gradients(L* l) {
    int i = index1d();
    if (i >= 2 * L::area) return;
    int x = i % L::w, y = i % L::area / L::w;
    auto* a = l->image + i / L::area * L::area;
    const auto at = [&](int u, int v) { return a[reflect(u, L::w) + reflect(v, L::h) * L::w]; };
    int gx = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) -
             at(x - 1, y + 1);
    int gy = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) -
             at(x + 1, y - 1);
    l->gradient[i] = l->mask[i % L::area] ? make_short2(gx, gy) : make_short2(0, 0);
}

template <class L> __global__ void texture_strength(L* l) {
    int i = index1d();
    if (i >= 2 * L::area) return;
    float total = 0;
    int x = i % L::w, y = i % L::area / L::w;
    auto* p = l->gradient + i / L::area * L::area;
    for (int v = -1; v <= 1; ++v)
        for (int u = -1; u <= 1; ++u) {
            short2 g = p[reflect(y + v, L::h) * L::w + reflect(x + u, L::w)];
            float weight = (u && v) ? .07511361f : (u || v) ? .1238414f : .20417994f;
            total += weight * (abs(g.x) + abs(g.y));
        }
    l->strength[i] = l->mask[i % L::area] ? total : 0;
}

template <class L> __global__ void patch_weights(L* l) {
    int id = index1d();
    if (id >= 2 * L::count) return;
    int x = (id % L::nx) * 3, y = (id % L::count / L::nx) * 3;
    auto* a = l->strength + id / L::count * L::area + y * L::w + x;
    float sum = 0;
    for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 8; ++i)
            sum += a[j * L::w + i];
    l->weight[id] = sum;
}

// A row with little parallax needs conservative updates on the next pair.
// The fine search uses texture weights there even on a high-contrast grid.
__global__ void measure_parallax(const Fine* f, unsigned char* small) {
    int row = index1d();
    if (row >= 2 * Fine::ny) return;
    int y = (row % Fine::ny) * 3;
    int count = 0;
    float total = 0;
    for (int c = 0; c < Fine::nx; ++c) {
        bool covered = false;
        for (int v = 0; v < 8 && !covered; ++v)
            for (int u = 0; u < 8; ++u)
                covered |= f->mask[(y + v) * Fine::w + c * 3 + u] != 0;
        if (covered) {
            total += fabsf(f->patch[row * Fine::nx + c].x);
            ++count;
        }
    }
    small[row] = !count || total < 5 * count;
}

__global__ void classify(Fine* f, const unsigned char* small) {
    int y = index1d();
    if (y >= 2 * Fine::ny) return;
    float sum = 0;
    int count = 0;
    for (int j = 0; j < Fine::nx; ++j) {
        float a = f->weight[y * Fine::nx + j];
        if (a > 1) {
            sum += a;
            ++count;
        }
    }
    f->weak[y] = small[y] || !count || sum < 2000 * count;
}
__global__ void promote(const Fine* f, Coarse* c) {
    int i = index1d();
    if (i >= 2 * Coarse::ny) return;
    int y = i % Coarse::ny;
    auto* a = f->weak + i / Coarse::ny * Fine::ny;
    int end = y == Coarse::ny - 1 ? Fine::ny : 2 * y + 3;
    bool weak = false;
    for (int j = 2 * y; j < end; ++j)
        weak |= a[j] != 0;
    c->weak[i] = weak;
}

__device__ float sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ float read4(const unsigned char* image, int w, int h, int x, int y, float u, float v) {
    int l = border(x, w), r = border(x + 1, w);
    auto a = image + border(y, h) * w, b = image + border(y + 1, h) * w;
    return fmaf(v * u, b[r], fmaf(v * (1 - u), b[l], fmaf((1 - v) * (1 - u), a[l], (1 - v) * u * a[r])));
}

struct Residual {
    float cost, dx, dy;
};
template <class L> struct Patch {
    const unsigned char *target, *mask;
    int x, y;
    float ref[2], weight[2], gx[2], gy[2];
    float xx, yy, xy, sx, sy;

    __device__ Patch(L* l, int k, int col, int row) {
        const int id = (k * L::ny + row) * L::nx + col;
        const int lane = threadIdx.x % 32;
        x = col * 3;
        y = row * 3;
        target = l->image + (1 - k) * L::area;
        mask = l->mask;
        bool weak = l->weak[k * L::ny + row];
        float norm = l->weight[id] > 0 ? 1.f / l->weight[id] : 0;
        for (int i = 0; i < 2; ++i) {
            int j = (y + (lane / 8) * 2 + i) * L::w + x + lane % 8 + k * L::area;
            ref[i] = l->image[j];
            gx[i] = l->gradient[j].x;
            gy[i] = l->gradient[j].y;
            weight[i] = !mask[j % L::area] ? 0.f : weak ? norm * l->strength[j] : 1.f;
        }
        sx = sum(gx[0] + gx[1]);
        sy = sum(gy[0] + gy[1]);
        float a = sum(gx[0] * gx[0] + gx[1] * gx[1]), b = sum(gy[0] * gy[0] + gy[1] * gy[1]);
        float c = sum(gx[0] * gy[0] + gx[1] * gy[1]);
        float det = __fsub_rn(__fmul_rn(a, b), __fmul_rn(c, c));
        if (fabsf(det) < .001f) det = .001f;
        xx = b / det;
        yy = a / det;
        xy = -c / det;
    }

    template <bool refine> __device__ Residual evaluate(float2 f) const {
        float px = fminf(L::w + 15.f, fmaxf(9.f, (x + f.x) + 16.f));
        float py = fminf(L::h + 15.f, fmaxf(9.f, (y + f.y) + 16.f));
        int lane = threadIdx.x % 32;
        int x0 = int(px) - 16 + lane % 8, y0 = int(py) - 16 + (lane / 8) * 2;
        float u = px - int(px), v = py - int(py);
        float e[2], n = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            bool valid = weight[i] > 0 && mask[border(y0 + i, L::h) * L::w + border(x0, L::w)];
            e[i] = valid ? (read4(target, L::w, L::h, x0, y0 + i, u, v) - ref[i]) * weight[i] : 0;
            n += valid;
        }
        n = sum(n);
        if (n <= (refine ? 0 : 8)) return {1e10f, 0, 0};
        float s = sum(e[0] + e[1]);
        float cost = sum(e[0] * e[0] + e[1] * e[1]) - s * s / n;
        if (!refine) return {cost, 0, 0};
        float dx = sum(e[0] * gx[0] + e[1] * gx[1]) - sx * s / n;
        float dy = sum(e[0] * gy[0] + e[1] * gy[1]) - sy * s / n;
        return {cost, xx * dx + xy * dy, xy * dx + yy * dy};
    }

    __device__ float2 optimize(float2 start, int k) const {
        float score = 1e10f;
        float2 p = start;
        for (int iter = 0; iter < 6; ++iter) {
            auto r = evaluate<true>(p);
            p.x -= r.dx;
            p.y -= r.dy;
            if (r.cost >= score) break;
            score = r.cost;
        }
        float dx = p.x - start.x, dy = p.y - start.y;
        constexpr float limit = L::w == 30 ? 1.f : .25f;
        float disparity_x = k ? p.x : -p.x;
        return dx * dx + dy * dy <= 64 && disparity_x > -disparity * limit && disparity_x < 15 * limit &&
                       fabsf(p.y) < .5f * disparity * limit
                   ? p
                   : start;
    }
};

// Independent stripes, forward then reverse propagation. A warp owns an
// entire stripe, so every patch can consume the just-refined neighbours.
template <class L, bool backward> __global__ void search(L* l, const Coarse* parent, bool refine) {
    int k = blockIdx.y, begin = blockIdx.x * 10, end = min(begin + 10, L::ny);
    constexpr int dir = backward ? -1 : 1;
    for (int row = backward ? end - 1 : begin; row >= begin && row < end; row += dir) {
        for (int col = backward ? L::nx - 1 : 0; col >= 0 && col < L::nx; col += dir) {
            int idx = (k * L::ny + row) * L::nx + col;
            Patch<L> patch(l, k, col, row);
            float2 best{};
            if constexpr (backward)
                best = l->patch[idx];
            else if (parent)
                best =
                    resize(parent->field + k * Coarse::area, Coarse::w, Coarse::h, col * 3 + 4, row * 3 + 4);
            float cost = patch.template evaluate<false>(best).cost;
            auto consider = [&](float2 candidate) {
                float score = patch.template evaluate<false>(candidate).cost;
                if (score < cost) {
                    cost = score;
                    best = candidate;
                }
            };
            consider(l->hint[idx]);
            if (col - dir >= 0 && col - dir < L::nx) consider(l->patch[idx - dir]);
            if (row - dir >= begin && row - dir < end) consider(l->patch[idx - dir * L::nx]);
            float2 value = refine ? patch.optimize(best, k) : best;
            if (threadIdx.x == 0) l->patch[idx] = value;
            __syncwarp();
        }
    }
}

template <class L> __global__ void densify(L* l) {
    int i = index1d();
    if (i >= 2 * L::area) return;
    int x = i % L::w, y = i % L::area / L::w, k = i / L::area;
    int x1 = min(x / 3, L::nx - 1), y1 = min(y / 3, L::ny - 1);
    int x0 = min(max(0, x - 5) / 3, x1), y0 = min(max(0, y - 5) / 3, y1);
    float2 total{};
    float weights = 0;
    auto b = l->image + (1 - k) * L::area;
    for (int r = y0; r <= y1; ++r)
        for (int c = x0; c <= x1; ++c) {
            auto f = l->patch[(k * L::ny + r) * L::nx + c];
            float u = fminf(L::w - 1.001f, fmaxf(0.f, x + f.x)),
                  v = fminf(L::h - 1.001f, fmaxf(0.f, y + f.y));
            float diff = read4(b, L::w, L::h, int(u), int(v), u - int(u), v - int(v)) - l->image[i];
            float w = 1 / fmaxf(1.f, fabsf(diff));
            total = add(total, scale(f, w));
            weights += w;
        }
    l->field[i] = scale(total, 1 / weights);
}

__global__ void hints(Fine* f, Coarse* c) {
    int i = index1d();
    if (i < 2 * Fine::count) {
        int x = i % Fine::nx * 3 + 4, y = i % Fine::count / Fine::nx * 3 + 4;
        f->hint[i] = f->field[i / Fine::count * Fine::area + y * Fine::w + x];
    }
    if (i < 2 * Coarse::count) {
        int x = i % Coarse::nx * 3 + 4, y = i % Coarse::count / Coarse::nx * 3 + 4;
        auto a = f->field + i / Coarse::count * Fine::area + 2 * y * Fine::w + 2 * x;
        c->hint[i] = scale(add(add(a[0], a[1]), add(a[Fine::w], a[Fine::w + 1])), .125f);
    }
}
__global__ void expand(FlowStorage* s) {
    int i = index1d();
    if (i < 2 * belt_count)
        s->dense[i] = resize(s->fine.field + i / belt_count * Fine::area, Fine::w, Fine::h, i % belt_width,
                             i % belt_count / belt_width);
}
template <class L>
void preprocess(L* level, const unsigned char* image, const unsigned char* mask, const unsigned char* motion,
                cudaStream_t stream) {
    auto grid = blocks(2 * L::area);
    reduce<<<grid, threads, 0, stream>>>(level, image, mask, motion);
    gradients<<<grid, threads, 0, stream>>>(level);
    texture_strength<<<grid, threads, 0, stream>>>(level);
    patch_weights<<<blocks(2 * L::count), threads, 0, stream>>>(level);
}
template <class L> void propagate(L* l, const Coarse* parent, bool refine, cudaStream_t stream) {
    dim3 grid((L::ny + 9) / 10, 2);
    search<L, false><<<grid, 32, 0, stream>>>(l, parent, refine);
    search<L, true><<<grid, 32, 0, stream>>>(l, parent, refine);
}
} // namespace

cudaError_t estimate(FlowStorage* s, unsigned frame, cudaStream_t stream) {
    compensate<<<Fine::h, 256, 0, stream>>>(s);
    select_lens<<<1, 1, 0, stream>>>(s);
    smooth<<<blocks(2 * belt_count), threads, 0, stream>>>(s);
    movement<<<blocks(belt_count), threads, 0, stream>>>(s, frame == 0);
    accumulate<<<blocks(belt_count), threads, 0, stream>>>(s);
    preprocess(&s->fine, s->blurred, s->mask, s->region, stream);
    preprocess(&s->coarse, s->fine.image, s->fine.mask, s->fine.motion, stream);
    classify<<<blocks(2 * rows), threads, 0, stream>>>(&s->fine, s->small);
    promote<<<blocks(2 * Coarse::ny), threads, 0, stream>>>(&s->fine, &s->coarse);
    for (int run = 0; run < (frame == 0 ? 3 : 1); ++run) {
        bool refine = (frame == 0 ? run : frame + 2) % 10 == 0;
        propagate(&s->coarse, nullptr, refine, stream);
        densify<<<blocks(2 * Coarse::area), threads, 0, stream>>>(&s->coarse);
        if (frame) update<<<blocks(2 * Coarse::area), threads, 0, stream>>>(&s->coarse, s->dense);
        propagate(&s->fine, &s->coarse, refine, stream);
        // The next pair inherits the unquantized field. The temporal
        // median affects only the visible displacement for this pair.
        densify<<<blocks(2 * Fine::area), threads, 0, stream>>>(&s->fine);
        hints<<<blocks(2 * patches), threads, 0, stream>>>(&s->fine, &s->coarse);
        auto* p = s->fine.patch;
        auto status = x5::temporal_median_active(
            {p, s->history, columns, rows, columns, disparity, -10, 159},
            {p + patches, s->history + patches, columns, rows, columns, -disparity, 10, 159}, stream);
        if (status != cudaSuccess) return status;
    }
    densify<<<blocks(2 * Fine::area), threads, 0, stream>>>(&s->fine);
    if (frame) measure_parallax<<<blocks(2 * rows), threads, 0, stream>>>(&s->fine, s->small);
    if (frame) update<<<blocks(2 * Fine::area), threads, 0, stream>>>(&s->fine, s->dense);
    expand<<<blocks(2 * belt_count), threads, 0, stream>>>(s);
    wrap<<<blocks(10 * belt_width), threads, 0, stream>>>(s);
    return cudaGetLastError();
}
} // namespace insv
