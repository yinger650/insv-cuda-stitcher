#include <cuda_runtime.h>
#ifdef X5_FDS_STEP_GRAPH
#include "sdk_fds_step.hpp"
#endif

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

namespace {
constexpr int fine_rows = 178;
constexpr int coarse_rows = 88;
constexpr int coarse_image_height = 270;

using Success = void (*)(void*, const std::string&, const std::string&);
Success make_success = nullptr;
std::atomic<unsigned> updates{0};

template <typename T>
T field(const unsigned char* base, size_t offset) {
    T value;
    std::memcpy(&value, base + offset, sizeof(value));
    return value;
}

__global__ void promote_work_rows(const unsigned char* fine, unsigned char* coarse) {
    const int row = threadIdx.x;
    if (row >= coarse_rows) return;

    // Coarse row y intersects an active fine run exactly when that run
    // contains a fine row from 2*y through 2*y+2. The last coarse row also
    // covers the fine rows past that interval after the native edge clamp.
    const int first = 2 * row;
    const int end = row + 1 == coarse_rows ? fine_rows : first + 3;
    for (int i = first; i < end; ++i) {
        if (fine[i]) {
            coarse[row] = 1;
            return;
        }
    }
}
}  // namespace

extern "C" void x5_configure_weight_rows(Success success) {
    make_success = success;
}

extern "C" unsigned x5_weight_rows_updates() {
    return updates.load(std::memory_order_relaxed);
}

extern "C" int x5_apply_weight_rows(void* result, const unsigned char* fds) {
    if (field<int>(fds, 0x4c) != 8 || field<int>(fds, 0x50) != fine_rows ||
        field<int>(fds, 8) != 1 || field<int>(fds, 12) != 2 ||
        field<int>(fds, 20) != 8 || field<int>(fds, 24) != 3) {
        return 0;
    }
    const auto* buffers = field<const unsigned char*>(fds, 0xe78);
    if (!buffers || field<uintptr_t>(fds, 0xe80) != reinterpret_cast<uintptr_t>(buffers) + 48) {
        return 0;
    }
    const auto* fine_buffer = field<const unsigned char*>(buffers, 16);
    const auto* coarse_buffer = field<const unsigned char*>(buffers, 32);
    if (!fine_buffer || !coarse_buffer ||
        field<unsigned>(fine_buffer, 8) != fine_rows || field<unsigned>(coarse_buffer, 8) != coarse_rows ||
        field<unsigned char>(fine_buffer, 12) || field<unsigned char>(coarse_buffer, 12)) {
        return 0;
    }
    const auto* pyramid = field<const unsigned char*>(fds, 0xbf8);
    if (!pyramid) return 0;
    const auto* coarse_image = field<const unsigned char*>(pyramid, 32);
    if (!coarse_image || field<int>(coarse_image, 12) != coarse_image_height) return 0;

    const auto* fine = field<const unsigned char*>(fine_buffer, 0);
    auto* coarse = field<unsigned char*>(coarse_buffer, 0);
    const auto stream = field<cudaStream_t>(fds, 0xec0);
    if (!fine || !coarse || fine == coarse || !stream) return 0;

    // Previous FDS launches and the following block search share this stream.
    void* arguments[] = {&fine, &coarse};
    bool replay = false;
#ifdef X5_FDS_STEP_GRAPH
    replay = x5_step_rows(stream, fine, coarse);
#endif
    if (!replay && cudaLaunchKernel(reinterpret_cast<const void*>(promote_work_rows), dim3(1), dim3(128),
                         arguments, 0, stream) != cudaSuccess) {
        return 0;
    }
    make_success(result, std::string(), std::string("bcv"));
    updates.fetch_add(1, std::memory_order_relaxed);
    return 1;
}
