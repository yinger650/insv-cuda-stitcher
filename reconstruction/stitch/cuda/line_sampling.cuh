#pragma once

#include <cuda_runtime.h>

namespace x5::line {
constexpr unsigned first_row = 51, second_row = 1022, band_rows = 5;

// Each row in the 2-degree seam is paired with the row 360 degrees
// away. Both receive the same linear combination. Preserve SSE rounding.
__device__ inline float2 flow_at(const float2* flow, int x, int y) {
    if (unsigned(y - first_row) >= band_rows && unsigned(y - second_row) >= band_rows)
        return flow[y * 60 + x];
    const int row = y >= second_row ? y - second_row + first_row : y;
    const float angle = __fadd_rn(__fmul_rn(float(row), 400.f / 1079.f), -200.f);
    const float w = fminf(fabsf(angle + 181.f) * 0.5f, 1.f);
    const float2 a = flow[row * 60 + x];
    const float2 b = flow[(row + second_row - first_row) * 60 + x];
    return make_float2(__fadd_rn(__fmul_rn(a.x, w), __fmul_rn(b.x, 1.f - w)),
                       __fadd_rn(__fmul_rn(a.y, w), __fmul_rn(b.y, 1.f - w)));
}

// Same FP32 operations as the two line samplers at 0x5a73ef0 and
// 0x5a73ba0. In particular the fourth weight is obtained by subtraction.
__device__ inline float weighted(float a, float b, float c, float d, float4 w) {
    float z = __fadd_rn(__fmul_rn(a, w.x), __fmul_rn(b, w.y));
    z = __fadd_rn(z, __fmul_rn(c, w.z));
    return __fadd_rn(z, __fmul_rn(d, w.w));
}
template<bool line, bool wrapped = false>
__device__ inline float2 sample(const float2* input, float2 point) {
    const int x = int(point.x), y = int(point.y);
    const int nx = min(x + 1, 59), ny = min(y + 1, 1079);
    const float u = (1.f - point.x) + float(x), v = (1.f - point.y) + float(y);
    const float uv = __fmul_rn(u, v);
    const float4 w = make_float4(uv, v - uv, u - uv, ((1.f - u) - v) + uv);
    float2 a, b, c, d;
    if constexpr (line || wrapped) {
        a = input[y * 60 + x]; b = input[y * 60 + nx];
        c = input[ny * 60 + x]; d = input[ny * 60 + nx];
        if (line && (double(a.x) < 1e-8 || double(b.x) < 1e-8 ||
            double(c.x) < 1e-8 || double(d.x) < 1e-8)) return make_float2(0.f, 0.f);
    } else {
        a = flow_at(input, x, y); b = flow_at(input, nx, y);
        c = flow_at(input, x, ny); d = flow_at(input, nx, ny);
    }
    return make_float2(weighted(a.x, b.x, c.x, d.x, w), weighted(a.y, b.y, c.y, d.y, w));
}

} // namespace x5::line
