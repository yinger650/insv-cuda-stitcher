#pragma once

#include "insv.hpp"
#include <memory>

namespace insv {
// NV12 planes in CUDA memory. The two strides can differ.
struct Surface {
    unsigned char *y, *uv;
    int pitch, chroma_pitch;
};

class Stitcher {
    struct State;
    std::unique_ptr<State> state;

  public:
    Stitcher(const Recording& rec, int side);
    ~Stitcher();
    Stitcher(const Stitcher&) = delete;
    Stitcher& operator=(const Stitcher&) = delete;
    void render(const Surface& left, const Surface& right, const Sweep& sweep, Surface dst);
};
} // namespace insv
