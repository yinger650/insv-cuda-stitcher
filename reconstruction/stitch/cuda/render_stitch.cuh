#pragma once

#include <cuda_runtime.h>
#include <vector>

namespace x5 {

inline constexpr int seam_lens_size = 2880;
inline constexpr int seam_width = 60, seam_height = 1080;
inline constexpr int seam_pixels = seam_width * seam_height;

struct PitchedSeamLuma {
    const unsigned char* y;
    int pitch;
    const float2* map;
    int side = seam_lens_size;
};

struct ArraySeamLuma {
    // An R8 plane bound with unnormalized, point, element-type texture access.
    cudaTextureObject_t y;
    const float2* map;
    int side = seam_lens_size;
};

// Each map has seam_pixels normalized coordinates. The caller owns the input
// buffers and textures until the stream completes.
cudaError_t sample_seam_luma(PitchedSeamLuma first, const PitchedSeamLuma* second,
                             unsigned char* output, cudaStream_t stream);
cudaError_t sample_seam_luma(ArraySeamLuma first, const ArraySeamLuma* second,
                             unsigned char* output, cudaStream_t stream);

struct AxisSample {
    float weight;
    unsigned short low, high;
};

// One vector load per axis. The weight's FP32 bits are base + code * step.
struct alignas(16) AxisRange {
    unsigned base, step;
    int low, high;
};

struct ProjectionFootprints {
    std::vector<unsigned char> selectors;
    std::vector<AxisSample> columns, rows;
    // When present, columns followed by rows. Selectors use one nibble per axis.
    std::vector<AxisRange> ranges;
};

ProjectionFootprints prepare_footprints(const std::vector<float4>& geometry, int width, int height,
                                        int map_width, int map_height, bool try_ranges = false);

// Column-major 3x3 part of the SDK's FSParam. Each draw owns its matrix,
// so a later pose cannot overwrite one still executing on the render stream.
struct SphereRotation {
    float4 columns[3];
};

struct StitchDraw {
    cudaTextureObject_t left_y, left_uv, right_y, right_uv;
    const float4* uv;
    const float* alpha;
    int map_width, map_height;
    int lens_width, lens_height;
    float2 box;
    float chroma_center;
    float r_v, g_u, g_v, b_u;
    const float2* projected = nullptr; // Optional SDK projection for each GL output pixel.
    const short2* projection_delta = nullptr;
    const unsigned* projection_cols = nullptr;
    const unsigned* projection_rows = nullptr;
    const unsigned char* footprint_selectors = nullptr;
    const AxisSample* footprint_columns = nullptr;
    const AxisSample* footprint_rows = nullptr;
    const AxisRange* footprint_ranges = nullptr;
    const float2* plane_uv = nullptr; // Unprojected GL raster coordinates for FlowState.
    SphereRotation rotation{};
};

// Equirectangular, two-texture NV12 shader path with neutral
// gain/masks and identity texture transform. Output rows use GL's origin.
cudaError_t render_stitch(const StitchDraw& draw, uchar4* rgba, int width, int height,
                          cudaStream_t stream);

struct Nv12Target {
    unsigned char* y;
    unsigned char* uv;
    size_t y_pitch, uv_pitch;
    bool reverse_rows = false;
};

// Preserve the RGBA8 attachment's quantization before the SDK's BT.709
// full-range conversion. UV is cosited with the even row/column luma pixel.
cudaError_t render_stitch_nv12(const StitchDraw& draw, Nv12Target nv12, int width, int height,
                               cudaStream_t stream);

struct PlaneDraw {
    cudaTextureObject_t y, uv;
    float chroma_center;
    float r_v, g_u, g_v, b_u;
};

// The identity second render pass consumes top-origin YUV420 and performs
// full-resolution chroma filtering, RGB8 quantization, then an NV12 write.
cudaError_t render_plane_nv12(const PlaneDraw& draw, Nv12Target nv12, int width, int height,
                              cudaStream_t stream);

// Diagnostic output stores the selected lens's uncentered YUV and the blend weight.
cudaError_t probe_stitch_yuv(const StitchDraw& draw, float4* yuv, int width, int height,
                             bool left, cudaStream_t stream);

}  // namespace x5
