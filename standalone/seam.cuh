#pragma once
#include <cuda_runtime.h>

namespace insv {
constexpr int belt_width = 60, belt_height = 1080, belt_count = belt_width * belt_height;
constexpr int columns = 8, rows = 178, patches = columns * rows;
template <int W, int H> struct Level {
    static constexpr int w = W, h = H, nx = (W - 8) / 3 + 1, ny = (H - 8) / 3 + 1;
    static constexpr int area = w * h, count = nx * ny;
    unsigned char image[2 * area], mask[area], motion[area];
    short2 gradient[2 * area];
    float strength[2 * area], weight[2 * count];
    unsigned char weak[2 * ny];
    float2 patch[2 * count], hint[2 * count], field[2 * area];
};
using Fine = Level<30, 540>;
using Coarse = Level<15, 270>;
struct FlowStorage {
    unsigned char luma[2 * belt_count], blurred[2 * belt_count];
    float offset[Fine::h];
    unsigned char mask[belt_count], background[2 * belt_count], motion[belt_count], region[belt_count];
    unsigned char small[2 * rows];
    bool adjust_right;
    Fine fine;
    Coarse coarse;
    int2 history[2 * patches];
    float2 dense[2 * belt_count];
};
cudaError_t estimate(FlowStorage* flow, unsigned frame, cudaStream_t stream);
} // namespace insv
