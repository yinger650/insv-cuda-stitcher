#include "render_stitch.cuh"
#include "flowstate_projection.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace x5 {
namespace {

__device__ unsigned char load_seam_luma(PitchedSeamLuma input, int x, int y) {
    return input.y[y * input.pitch + x];
}

__device__ unsigned char load_seam_luma(ArraySeamLuma input, int x, int y) {
    return tex2D<unsigned char>(input.y, x + 0.5f, y + 0.5f);
}

template<class Input>
__global__ void sample_seam_luma_kernel(Input first, Input second, unsigned char* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= seam_pixels) return;
    const auto input = blockIdx.y ? second : first;
    output += blockIdx.y * seam_pixels;
    const float2 uv = input.map[index];
    if (!(uv.x >= 0 && uv.y >= 0)) {
        output[index] = 0;
        return;
    }
    const float x = fminf(__fmul_rn(uv.x, seam_lens_size), seam_lens_size - 1);
    const float y = fminf(__fmul_rn(uv.y, seam_lens_size), seam_lens_size - 1);
    const int left = __float2int_rz(x), top = __float2int_rz(y);
    const int right = min(left + 1, seam_lens_size - 1), bottom = min(top + 1, seam_lens_size - 1);

    // The SDK's slerpNorm00 rounds each SSE operation and truncates the sum.
    const float a = __fadd_rn(__fsub_rn(1.0f, x), left);
    const float b = __fadd_rn(__fsub_rn(1.0f, y), top);
    const float w00 = __fmul_rn(a, b);
    const float w01 = __fsub_rn(b, w00);
    const float w10 = __fsub_rn(a, w00);
    const float w11 = __fadd_rn(__fsub_rn(__fsub_rn(1.0f, a), b), w00);
    const float top_sum = __fadd_rn(__fmul_rn(load_seam_luma(input, left, top), w00),
                                    __fmul_rn(load_seam_luma(input, right, top), w01));
    const float third = __fadd_rn(top_sum, __fmul_rn(load_seam_luma(input, left, bottom), w10));
    output[index] = __float2int_rz(__fadd_rn(third, __fmul_rn(load_seam_luma(input, right, bottom), w11)));
}

template<class Input>
cudaError_t launch_seam_luma(Input first, const Input* second, unsigned char* output, cudaStream_t stream) {
    constexpr int threads = 128;
    const dim3 grid((seam_pixels + threads - 1) / threads, second ? 2 : 1);
    sample_seam_luma_kernel<<<grid, threads, 0, stream>>>(first, second ? *second : Input{}, output);
    return cudaGetLastError();
}

__device__ float mix(float a, float b, float t) { return fmaf(b - a, t, a); }

__device__ float4 mix(float4 a, float4 b, float t) {
    return make_float4(mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t), mix(a.w, b.w, t));
}

__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2 operator*(float2 a, float b) { return make_float2(a.x * b, a.y * b); }

__device__ float sample(cudaTextureObject_t texture, float2 coord, float*) {
    return tex2D<float>(texture, coord.x, coord.y);
}
__device__ float2 sample(cudaTextureObject_t texture, float2 coord, float2*) {
    return tex2D<float2>(texture, coord.x, coord.y);
}

struct BilinearFootprint {
    int indices[4];
    float wx, wy;
};

__device__ BilinearFootprint footprint(float px, float py, int width, int height) {
    const float floor_x = floorf(px);
    const float floor_y = floorf(py);
    const float frac_x = px - floor_x;
    const float frac_y = py - floor_y;
    int x = int(floor_x) - (frac_x < 0.5f);
    const int y = int(floor_y) - (frac_y < 0.5f);
    if (x < 0) x += width;
    if (x >= width) x -= width;
    const int right = x == width - 1 ? 0 : x + 1;
    const int top_row = max(0, min(height - 1, y)) * width;
    const int bottom_row = max(0, min(height - 1, y + 1)) * width;
    return {{top_row + x, top_row + right, bottom_row + x, bottom_row + right},
            frac_x < 0.5f ? 0.5f + frac_x : frac_x - 0.5f,
            frac_y < 0.5f ? 0.5f + frac_y : frac_y - 0.5f};
}

template <class T>
__device__ T lookup(const T* map, BilinearFootprint f) {
    return mix(mix(map[f.indices[0]], map[f.indices[1]], f.wx),
               mix(map[f.indices[2]], map[f.indices[3]], f.wx), f.wy);
}

template <class T>
__device__ T box_sample(cudaTextureObject_t texture, float2 coord, float2 size, float2 box) {
    if (box.x <= 2.0f && box.y <= 2.0f) return sample(texture, coord, (T*)nullptr);
    const float2 scale = make_float2(1.0f / size.x, 1.0f / size.y);
    // The SDK rounds normalized coords into pixel space before shifting the
    // box. Contracting the shift into an FMA can move a tap across a texture
    // filtering boundary and change the final RGBA8 byte.
    const float2 center = make_float2(__fmul_rn(coord.x, size.x), __fmul_rn(coord.y, size.y));
    const float2 start = make_float2(center.x - box.x * 0.5f, center.y - box.y * 0.5f);
    const float2 end = make_float2(center.x + box.x * 0.5f, center.y + box.y * 0.5f);
    float area = 0.0f;
    T sum{};
    for (float y = floorf(start.y); y < ceilf(end.y); y += 2.0f) {
        const float y_start = fmaxf(y, start.y);
        const float y_end = fminf(y + 2.0f, end.y);
        const float v = (y_start + y_end) * 0.5f * scale.y;
        for (float x = floorf(start.x); x < ceilf(end.x); x += 2.0f) {
            const float x_start = fmaxf(x, start.x);
            const float x_end = fminf(x + 2.0f, end.x);
            const float u = (x_start + x_end) * 0.5f * scale.x;
            const float weight = (x_end - x_start) * (y_end - y_start);
            sum = sum + sample(texture, make_float2(u, v), (T*)nullptr) * weight;
            area += weight;
            if (x_end >= end.x) break;
        }
        if (y_end >= end.y) break;
    }
    if (area <= 0.001f) return sample(texture, coord, (T*)nullptr);
    return sum * (1.0f / area);
}

template<class T>
__device__ T box_sample_three(cudaTextureObject_t texture, float2 coord, float2 size) {
    // The verified X5 UVs are within this range. Preserve the generic path for
    // other coordinates, where a 3-pixel box can lose its span to FP32 rounding.
    if (!(fabsf(coord.x) <= 8.0f && fabsf(coord.y) <= 8.0f)) {
        return box_sample<T>(texture, coord, size, make_float2(3.0f, 3.0f));
    }
    const float2 scale = make_float2(1.0f / size.x, 1.0f / size.y);
    const float2 center = make_float2(__fmul_rn(coord.x, size.x), __fmul_rn(coord.y, size.y));
    const float2 lo = make_float2(center.x - 1.5f, center.y - 1.5f);
    const float2 hi = make_float2(center.x + 1.5f, center.y + 1.5f);
    const float2 mid = make_float2(floorf(lo.x) + 2.0f, floorf(lo.y) + 2.0f);
    const float x[3] = {lo.x, mid.x, hi.x};
    const float y[3] = {lo.y, mid.y, hi.y};
    T sum{};
    float area = 0;
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const float v = (y[row] + y[row + 1]) * 0.5f * scale.y;
        #pragma unroll
        for (int col = 0; col < 2; ++col) {
            const float u = (x[col] + x[col + 1]) * 0.5f * scale.x;
            const float weight = (x[col + 1] - x[col]) * (y[row + 1] - y[row]);
            sum = sum + sample(texture, make_float2(u, v), (T*)nullptr) * weight;
            area += weight;
        }
    }
    return sum * (1.0f / area);
}

template<bool fixed_box = false>
__device__ float3 lens_yuv(const StitchDraw& p, cudaTextureObject_t y, cudaTextureObject_t uv,
                           float2 coord) {
    if constexpr (fixed_box) {
        // The specialized paths already checked both dimensions. Fold both reciprocals.
        const float2 luma_size = make_float2(seam_lens_size, seam_lens_size);
        const float luma = box_sample_three<float>(y, coord, luma_size);
        const float2 chroma = box_sample_three<float2>(uv, coord, luma_size * 0.5f);
        return make_float3(luma, chroma.x, chroma.y);
    }
    const float2 luma_size = make_float2(p.lens_width, p.lens_height);
    const float luma = box_sample<float>(y, coord, luma_size, p.box);
    const float2 chroma = box_sample<float2>(uv, coord, luma_size * 0.5f, p.box);
    return make_float3(luma, chroma.x, chroma.y);
}

template<bool fixed_box>
__device__ float3 lens_color(const StitchDraw& p, cudaTextureObject_t y, cudaTextureObject_t uv,
                             float2 coord) {
    const float3 yuv = lens_yuv<fixed_box>(p, y, uv, coord);
    const float luma = yuv.x;
    const float u = yuv.y - p.chroma_center;
    const float v = yuv.z - p.chroma_center;
    // The observed shader fuses the red coefficient and the last green
    // coefficient. Blue uses separate multiply and add, as does the first
    // green coefficient. Keep the +1/-1 rounding from recoverData3f too.
    const float r = fmaf(p.r_v, v, luma);
    const float g = fmaf(p.g_v, v, luma + __fmul_rn(p.g_u, u));
    const float b = luma + __fmul_rn(p.b_u, u);
    return make_float3(__saturatef((r + 1.0f) - 1.0f),
                       __saturatef((g + 1.0f) - 1.0f),
                       __saturatef((b + 1.0f) - 1.0f));
}

__device__ unsigned quantize_channel(float color) {
    // Matches the sampled NVIDIA RGBA8 attachment's fixed-point conversion.
    const unsigned fixed = __float2uint_rd(__saturatef(color) * 4096.0f);
    return (fixed * 255 + 2047) >> 12;
}

__device__ uchar4 quantize(float3 color) {
    return make_uchar4(quantize_channel(color.x), quantize_channel(color.y), quantize_channel(color.z), 255);
}

__device__ float2 sphere_coordinate(const StitchDraw& p, size_t index, int x, int y, int width, int height) {
    if (p.projection_delta) {
        const short2 d = p.projection_delta[index];
        return make_float2(__uint_as_float(p.projection_cols[x] + int(d.x)),
                           __uint_as_float(p.projection_rows[y] + int(d.y)));
    }
    if (p.projected) return p.projected[index];
    return make_float2((x + 0.5f) / width, (height - y - 0.5f) / height);
}

template<bool packed = false, bool stabilized = false>
__device__ BilinearFootprint map_footprint(const StitchDraw& p, size_t index, int x, int y, int width, int height) {
    if constexpr (packed) {
        const unsigned code = p.footprint_selectors[index];
        if (p.footprint_ranges) {
            const auto col = p.footprint_ranges[x];
            const auto row = p.footprint_ranges[width + y];
            return {{row.low + col.low, row.low + col.high, row.high + col.low, row.high + col.high},
                    __uint_as_float(col.base + (code & 15) * col.step),
                    __uint_as_float(row.base + (code >> 4) * row.step)};
        }
        const auto col = p.footprint_columns[x * 8 + (code & 7)];
        const auto row = p.footprint_rows[y * 4 + (code >> 3)];
        return {{row.low + col.low, row.low + col.high, row.high + col.low, row.high + col.high},
                col.weight, row.weight};
    }
    const float2 sphere_uv = stabilized ? flowstate::project(p.plane_uv[index], p.rotation)
                                        : sphere_coordinate(p, index, x, y, width, height);
    const float u = sphere_uv.x, v = sphere_uv.y;
    // The native shader folds the vertical divide/multiply pair. Keep the
    // separate multiply and add before finding the bilinear footprint.
    const float map_x = __fmul_rn(__fadd_rn(u, 0.5f / p.map_width), float(p.map_width));
    const float map_y = __fmul_rn(v, float(p.map_height - 1)) + 0.5f;
    return footprint(map_x, map_y, p.map_width, p.map_height);
}

__device__ unsigned char clamp_byte(int value) {
    return static_cast<unsigned char>(min(255, max(0, value)));
}

__device__ void put_pixel(uchar4* out, size_t index, int, int, int, uchar4 color) { out[index] = color; }

__device__ void put_pixel(Nv12Target out, size_t, int x, int y, int height, uchar4 color) {
    if (out.reverse_rows) y = height - 1 - y;
    const int r = color.x, g = color.y, b = color.z;
    out.y[size_t(y) * out.y_pitch + x] = (54 * r + 183 * g + 19 * b + 128) >> 8;
    if ((x | y) & 1) return;
    auto* uv = out.uv + size_t(y / 2) * out.uv_pitch + x;
    uv[0] = clamp_byte(((-29 * r - 99 * g + 128 * b + 128) >> 8) + 128);
    uv[1] = clamp_byte(((128 * r - 116 * g - 12 * b + 128) >> 8) + 128);
}

__global__ void render_plane(PlaneDraw p, Nv12Target out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float u, v;
    if (width == 5760 && height == 2880) {
        // Match the NVIDIA GL plane rasterizer's UV grid. All 5760 columns
        // and 2880 rows use the truncated reciprocal and product. The SDK
        // flips V *after* interpolation in the texture matrix.
        u = __fmul_rz(x + 0.5f, __fdiv_rz(1.0f, 5760.0f));
        v = 1.0f - __fmul_rz(2879.5f - y, __fdiv_rz(1.0f, 2880.0f));
    } else {
        u = (x + 0.5f) / width;
        v = (y + 0.5f) / height;
    }
    const float luma = tex2D<float>(p.y, u, v);
    const float2 chroma = tex2D<float2>(p.uv, u, v);
    const float cb = chroma.x - p.chroma_center, cr = chroma.y - p.chroma_center;
    const float r = fmaf(p.r_v, cr, luma);
    const float g = fmaf(p.g_v, cr, luma + __fmul_rn(p.g_u, cb));
    const float b = luma + __fmul_rn(p.b_u, cb);
    put_pixel(out, 0, x, y, height, quantize(make_float3(r, g, b)));
}

template<class Output, bool fixed_box = false, bool stabilized = false>
__global__ void render(StitchDraw p, Output out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = size_t(y) * width + x;
    const auto f = map_footprint<fixed_box && !stabilized, stabilized>(p, index, x, y, width, height);
    const float4 uv = lookup(p.uv, f);
    const float a = lookup(p.alpha, f);
    const float2 left_coord = make_float2(uv.x * 2.0f, uv.y);
    const float2 right_coord = make_float2((uv.z - 0.5f) * 2.0f, uv.w);
    if (a == 1.0f) {
        put_pixel(out, index, x, y, height, quantize(lens_color<fixed_box>(p, p.left_y, p.left_uv, left_coord)));
        return;
    }
    if (a == 0.0f) {
        put_pixel(out, index, x, y, height, quantize(lens_color<fixed_box>(p, p.right_y, p.right_uv, right_coord)));
        return;
    }
    const float3 l = lens_color<fixed_box>(p, p.left_y, p.left_uv, left_coord);
    const float3 r = lens_color<fixed_box>(p, p.right_y, p.right_uv, right_coord);
    put_pixel(out, index, x, y, height, quantize(make_float3(mix(r.x, l.x, a), mix(r.y, l.y, a), mix(r.z, l.z, a))));
}

template<bool fixed_box = false, bool stabilized = false>
__global__ void probe_yuv(StitchDraw p, float4* out, int width, int height, bool left) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = size_t(y) * width + x;
    const auto f = map_footprint<fixed_box && !stabilized, stabilized>(p, index, x, y, width, height);
    const float4 uv = lookup(p.uv, f);
    const float a = lookup(p.alpha, f);
    const float3 sample = left ? lens_yuv<fixed_box>(p, p.left_y, p.left_uv, make_float2(uv.x * 2.0f, uv.y)) :
        lens_yuv<fixed_box>(p, p.right_y, p.right_uv, make_float2((uv.z - 0.5f) * 2.0f, uv.w));
    out[index] = make_float4(sample.x, sample.y, sample.z, a);
}

bool fixed_box_size(const StitchDraw& draw) {
    return draw.lens_width == seam_lens_size && draw.lens_height == seam_lens_size &&
           draw.box.x == 3.0f && draw.box.y == 3.0f;
}

bool fixed_projection(const StitchDraw& draw) {
    return draw.footprint_selectors && (draw.footprint_ranges || (draw.footprint_columns && draw.footprint_rows)) &&
           fixed_box_size(draw);
}

bool valid(const StitchDraw& draw, const void* out, int width, int height) {
    return width > 0 && height > 0 && out && draw.uv && draw.alpha &&
        draw.map_width > 0 && draw.map_height > 0 && draw.lens_width > 0 && draw.lens_height > 0 &&
        draw.left_y && draw.left_uv && draw.right_y && draw.right_uv &&
        (!draw.projection_delta || (draw.projection_cols && draw.projection_rows)) &&
        (!draw.footprint_selectors || fixed_projection(draw)) &&
        (!draw.plane_uv || (!draw.footprint_selectors &&
                            !draw.projected && !draw.projection_delta)) &&
        draw.box.x >= 0.0f && draw.box.x <= 16.0f && draw.box.y >= 0.0f && draw.box.y <= 16.0f;
}

const dim3 tile(32, 4);
const dim3 lens_tile(16, 8);

dim3 grid(int width, int height, dim3 block = tile) {
    return dim3((unsigned(width) + block.x - 1) / block.x, (unsigned(height) + block.y - 1) / block.y);
}

unsigned weight_bits(float weight) {
    unsigned bits;
    std::memcpy(&bits, &weight, sizeof(bits));
    return bits;
}

// Only compress axes whose adjacent map indices are invariant. The GCD is
// computed on bit patterns, so even the smallest FP32 differences survive.
bool encode_ranges(const std::vector<AxisSample>& samples, const std::vector<unsigned>& counts,
                   unsigned capacity, AxisRange* ranges, std::vector<unsigned char>& codes) {
    for (size_t i = 0; i < counts.size(); ++i) {
        const auto* table = samples.data() + i * capacity;
        unsigned base = weight_bits(table[0].weight);
        for (unsigned j = 1; j < counts[i]; ++j) {
            if (table[j].low != table[0].low || table[j].high != table[0].high) return false;
            base = std::min(base, weight_bits(table[j].weight));
        }
        unsigned step = 0;
        for (unsigned j = 0; j < counts[i]; ++j) {
            step = std::gcd(step, weight_bits(table[j].weight) - base);
        }
        for (unsigned j = 0; j < counts[i]; ++j) {
            const unsigned code = step ? (weight_bits(table[j].weight) - base) / step : 0;
            if (code > 15) return false;
            codes[i * capacity + j] = static_cast<unsigned char>(code);
        }
        ranges[i] = {base, step, table[0].low, table[0].high};
    }
    return true;
}

}  // namespace

cudaError_t sample_seam_luma(PitchedSeamLuma first, const PitchedSeamLuma* second,
                             unsigned char* output, cudaStream_t stream) {
    return launch_seam_luma(first, second, output, stream);
}

cudaError_t sample_seam_luma(ArraySeamLuma first, const ArraySeamLuma* second,
                             unsigned char* output, cudaStream_t stream) {
    return launch_seam_luma(first, second, output, stream);
}

ProjectionFootprints prepare_footprints(const std::vector<float4>& geometry, int width, int height,
                                        int map_width, int map_height, bool try_ranges) {
    if (width <= 0 || height <= 0 || map_width <= 0 || map_height <= 0 ||
        size_t(width) * height != geometry.size() || size_t(map_width) * map_height > 65536) {
        throw std::invalid_argument("Unsupported projection footprint dimensions");
    }
    ProjectionFootprints plan{std::vector<unsigned char>(geometry.size()),
                              std::vector<AxisSample>(size_t(width) * 8),
                              std::vector<AxisSample>(size_t(height) * 4), {}};
    std::vector<unsigned> column_counts(width), row_counts(height);
    const auto add = [](AxisSample* table, unsigned& count, unsigned capacity, AxisSample sample) {
        unsigned i = 0;
        while (i < count) {
            const auto& current = table[i];
            if (current.low == sample.low && current.high == sample.high && current.weight == sample.weight) return i;
            ++i;
        }
        if (count == capacity) throw std::runtime_error("Too many projection footprints for one axis");
        table[count++] = sample;
        return i;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t index = size_t(y) * width + x;
            const auto coord = geometry[index];
            if (!(coord.z >= 0.0f && coord.z <= 1.0f && coord.w >= 0.0f && coord.w <= 1.0f)) {
                throw std::invalid_argument("Projection contains coordinates outside the unit square");
            }
            const float px = (coord.z + 0.5f / map_width) * map_width;
            const volatile float y_scaled = coord.w * (map_height - 1);
            const float py = y_scaled + 0.5f;
            const float fx = std::floor(px), fy = std::floor(py);
            const float dx = px - fx, dy = py - fy;
            int left = int(fx) - (dx < 0.5f);
            const int top = int(fy) - (dy < 0.5f);
            if (left < 0) left += map_width;
            if (left >= map_width) left -= map_width;
            const int right = left == map_width - 1 ? 0 : left + 1;
            const int top_row = std::max(0, std::min(map_height - 1, top)) * map_width;
            const int bottom_row = std::max(0, std::min(map_height - 1, top + 1)) * map_width;
            const unsigned col = add(plan.columns.data() + 8 * x, column_counts[x], 8,
                {dx < 0.5f ? 0.5f + dx : dx - 0.5f, static_cast<unsigned short>(left),
                 static_cast<unsigned short>(right)});
            const unsigned row = add(plan.rows.data() + 4 * y, row_counts[y], 4,
                {dy < 0.5f ? 0.5f + dy : dy - 0.5f, static_cast<unsigned short>(top_row),
                 static_cast<unsigned short>(bottom_row)});
            plan.selectors[index] = col | (row << 3);
        }
    }
    if (!try_ranges) return plan;
    std::vector<AxisRange> ranges(size_t(width) + height);
    std::vector<unsigned char> cols(plan.columns.size()), rows(plan.rows.size());
    if (!encode_ranges(plan.columns, column_counts, 8, ranges.data(), cols) ||
        !encode_ranges(plan.rows, row_counts, 4, ranges.data() + width, rows)) return plan;
    for (int y = 0; y < height; ++y) {
        auto* row = plan.selectors.data() + size_t(y) * width;
        for (int x = 0; x < width; ++x) {
            const unsigned code = row[x];
            row[x] = cols[size_t(x) * 8 + (code & 7)] | (rows[size_t(y) * 4 + (code >> 3)] << 4);
        }
    }
    return {std::move(plan.selectors), {}, {}, std::move(ranges)};
}

cudaError_t render_stitch(const StitchDraw& draw, uchar4* rgba, int width, int height, cudaStream_t stream) {
    if (!valid(draw, rgba, width, height)) return cudaErrorInvalidValue;
    if (draw.plane_uv && !fixed_box_size(draw)) {
        render<uchar4*, false, true><<<grid(width, height, lens_tile), lens_tile, 0, stream>>>(draw, rgba, width, height);
    } else if (draw.plane_uv) {
        render<uchar4*, true, true><<<grid(width, height, lens_tile), lens_tile, 0, stream>>>(draw, rgba, width, height);
    } else if (fixed_projection(draw)) {
        render<uchar4*, true><<<grid(width, height, lens_tile), lens_tile, 0, stream>>>(draw, rgba, width, height);
    } else {
        render<<<grid(width, height), tile, 0, stream>>>(draw, rgba, width, height);
    }
    return cudaGetLastError();
}

cudaError_t render_stitch_nv12(const StitchDraw& draw, Nv12Target nv12, int width, int height, cudaStream_t stream) {
    if (!valid(draw, nv12.y, width, height) || !nv12.uv || ((width | height) & 1) ||
        nv12.y_pitch < size_t(width) || nv12.uv_pitch < size_t(width)) return cudaErrorInvalidValue;
    if (draw.plane_uv && !fixed_box_size(draw)) {
        render<Nv12Target, false, true><<<grid(width, height, lens_tile), lens_tile, 0, stream>>>(draw, nv12, width, height);
    } else if (draw.plane_uv) {
        render<Nv12Target, true, true><<<grid(width, height, lens_tile), lens_tile, 0, stream>>>(draw, nv12, width, height);
    } else if (fixed_projection(draw)) {
        render<Nv12Target, true><<<grid(width, height, lens_tile), lens_tile, 0, stream>>>(draw, nv12, width, height);
    } else {
        render<<<grid(width, height), tile, 0, stream>>>(draw, nv12, width, height);
    }
    return cudaGetLastError();
}

cudaError_t render_plane_nv12(const PlaneDraw& draw, Nv12Target nv12, int width, int height, cudaStream_t stream) {
    if (!draw.y || !draw.uv || !nv12.y || !nv12.uv || width <= 0 || height <= 0 || ((width | height) & 1) ||
        nv12.y_pitch < size_t(width) || nv12.uv_pitch < size_t(width)) return cudaErrorInvalidValue;
    render_plane<<<grid(width, height), tile, 0, stream>>>(draw, nv12, width, height);
    return cudaGetLastError();
}

cudaError_t probe_stitch_yuv(const StitchDraw& draw, float4* yuv, int width, int height,
                             bool left, cudaStream_t stream) {
    if (!valid(draw, yuv, width, height)) return cudaErrorInvalidValue;
    if (draw.plane_uv && !fixed_box_size(draw)) {
        probe_yuv<false, true><<<grid(width, height), tile, 0, stream>>>(draw, yuv, width, height, left);
    } else if (draw.plane_uv) {
        probe_yuv<true, true><<<grid(width, height), tile, 0, stream>>>(draw, yuv, width, height, left);
    } else if (fixed_projection(draw)) {
        probe_yuv<true><<<grid(width, height), tile, 0, stream>>>(draw, yuv, width, height, left);
    } else {
        probe_yuv<<<grid(width, height), tile, 0, stream>>>(draw, yuv, width, height, left);
    }
    return cudaGetLastError();
}

}  // namespace x5
