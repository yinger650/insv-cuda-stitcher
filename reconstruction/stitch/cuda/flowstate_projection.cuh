#pragma once

#include "render_stitch.cuh"

namespace x5::flowstate {

// Match the FP32 instruction sequence of the NVIDIA GLSL map_plane_uv path.
// libdevice acosf/atan2f and accurate division change interpolation weights.
inline constexpr float pi = 3.14159274101257324f;

__device__ inline float reciprocal(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ inline float3 ray(float2 uv) {
    const float phi = __fmaf_rn(-uv.y, pi, pi);
    const float theta = __fmul_rn(uv.x, 2 * pi);
    float sp, cp, st, ct;
    asm("sin.approx.ftz.f32 %0, %1;" : "=f"(sp) : "f"(phi));
    asm("cos.approx.ftz.f32 %0, %1;" : "=f"(cp) : "f"(phi));
    asm("sin.approx.ftz.f32 %0, %1;" : "=f"(st) : "f"(theta));
    asm("cos.approx.ftz.f32 %0, %1;" : "=f"(ct) : "f"(theta));
    return make_float3(-__fmul_rn(sp, st), cp, __fmul_rn(sp, ct));
}

__device__ inline float component(float3 v, float a, float b, float c) {
    return __fmaf_rn(v.z, c, __fmaf_rn(v.x, a, __fmul_rn(v.y, b)));
}

__device__ inline float3 rotate(float3 v, const SphereRotation& rotation) {
    const auto& a = rotation.columns[0];
    const auto& b = rotation.columns[1];
    const auto& c = rotation.columns[2];
    const float x = component(v, a.x, b.x, c.x);
    const float y = component(v, a.y, b.y, c.y);
    const float z = component(v, a.z, b.z, c.z);
    const float norm2 = __fmaf_rn(z, z, __fmaf_rn(y, y, __fmul_rn(x, x)));
    float scale;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(scale) : "f"(norm2));
    return make_float3(__fmul_rn(x, scale), __fmul_rn(y, scale), __fmul_rn(z, scale));
}

__device__ inline float polar_angle(float y) {
    const float t = fabsf(y);
    float p = __fmaf_rn(t, -0.0187292993f, 0.0742610022f);
    p = __fmaf_rn(t, p, -0.212114394f);
    p = __fmaf_rn(t, p, 1.57072878f);
    float root;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(1.0f - t));
    const float angle = __fmul_rn(p, root);
    return y < 0 ? pi - angle : angle;
}

// atan(-x,z) for a normalized ray, folded into the first octant.
__device__ inline float azimuth(float x, float z) {
    const float a = fabsf(x), b = fabsf(z);
    const float largest = fmaxf(a, b);
    const float u = largest == 0 ? 0 : __fmul_rn(fminf(a, b), reciprocal(largest));
    const float t = __fmul_rn(u, u);
    const float num = __fmaf_rn(t, __fmaf_rn(t, -0.823362947f, -5.67486715f), -6.5655551f);
    const float den = __fmaf_rn(t, __fmaf_rn(t, t + 11.3353882f, 28.8424683f), 19.6966705f);
    float angle = __fmaf_rn(__fmul_rn(__fmul_rn(num, t), u), reciprocal(den), u);
    if (a > b) angle = pi * 0.5f - angle;
    if (z < 0) angle = pi - angle;
    if (x > 0) angle = -angle;
    return angle <= 0 ? angle + 2 * pi : angle;
}

__device__ inline float2 project(float2 uv, const SphereRotation& rotation) {
    const float3 v = rotate(ray(uv), rotation);
    return make_float2(__saturatef(azimuth(v.x, v.z) * 0.159154937f),
                       __saturatef(polar_angle(v.y) * 0.318309873f));
}

}  // namespace x5::flowstate
