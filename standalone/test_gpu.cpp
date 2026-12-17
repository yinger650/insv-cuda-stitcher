// Exercise the CUDA pipeline without a codec, reference data or camera hardware.
#include "stitch.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Image {
    unsigned char* ptr;
    size_t pitch;
    int width, height;
    Image(int width, int height) : width(width), height(height) {
        check(cudaMallocPitch(reinterpret_cast<void**>(&ptr), &pitch, width + 64, height * 3 / 2));
        check(cudaMemset(ptr, 0x5a, pitch * height * 3 / 2));
    }
    ~Image() { cudaFree(ptr); }
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    insv::Surface surface() const { return {ptr, ptr + pitch * height, int(pitch), int(pitch)}; }
    void fill(unsigned char luma) {
        check(cudaMemset2D(ptr, pitch, luma, width, height));
        check(cudaMemset2D(ptr + pitch * height, pitch, 128, width, height / 2));
    }
    std::vector<unsigned char> read() const {
        std::vector<unsigned char> all(pitch * height * 3 / 2);
        check(cudaMemcpy(all.data(), ptr, all.size(), cudaMemcpyDeviceToHost));
        for (int j = 0; j < height * 3 / 2; ++j) {
            auto row = all.begin() + j * pitch;
            if (!std::all_of(row + width, row + pitch, [](int x) { return x == 0x5a; }))
                throw std::runtime_error("output wrote into pitch padding");
        }
        all.resize(height * pitch);
        return all;
    }
};
} // namespace

void gpu_test(const insv::Recording& r) {
    const int n = int(r.lenses[0].projection[16]);
    Image a(n, n), b(n, n), output(2 * n, n);
    insv::Stitcher renderer(r, n);
    insv::Sweep sweep;
    auto render = [&] { renderer.render(a.surface(), b.surface(), sweep, output.surface()); };
    a.fill(40);
    b.fill(200);
    render();
    auto level = output.read();
    int dark = 0, bright = 0;
    for (int x = 0; x < 2 * n; ++x) {
        int y = level[output.pitch * (n / 2) + x];
        dark += std::abs(y - 40) <= 1;
        bright += std::abs(y - 200) <= 1;
    }
    if (dark < n * .85 || bright < n * .85) throw std::runtime_error("expected both lenses on the equator");
    // Exercise three-frame history, periodic refinement and the moving mask.
    for (int j = 0; j < 10; ++j)
        render();
    sweep.rows.fill({{0, 0, 1}, 0});
    render();
    auto turned = output.read();
    int wrong = 0;
    for (int x = 0; x < 2 * n; ++x) {
        int i = output.pitch * (n / 2);
        wrong += std::abs(turned[i + x] - level[i + (x + n) % (2 * n)]) > 2;
    }
    if (wrong > n / 20) throw std::runtime_error("180 degree yaw did not exchange the two hemispheres");
    a.fill(92);
    b.fill(92);
    render();
    auto flat = output.read();
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < 2 * n; ++x)
            if (std::abs(flat[y * output.pitch + x] - 92) > 1)
                throw std::runtime_error("constant input has a visible seam or hole");
}
