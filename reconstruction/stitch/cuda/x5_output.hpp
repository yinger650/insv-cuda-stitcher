#pragma once

// Compile all three consumers of the SDK's output AVFrames for the same
// viewport. The input lenses and the blender's 200x100 maps stay unchanged.
namespace x5::output {
#ifdef X5_SOURCE_QUALITY
inline constexpr int width = 5760, height = 2880;
#else
inline constexpr int width = 1920, height = 960;
#endif
// SDK CUDA AVFrame strides observed for both profiles, checked on handoff.
inline constexpr int pitch = (width + 511) / 512 * 512;
inline constexpr float box = 5760.0f / width;
}
