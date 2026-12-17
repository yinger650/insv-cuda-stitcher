#pragma once

#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstring>

namespace x5::map_delta {

constexpr unsigned uv_bytes = 200 * 100 * sizeof(float4);
constexpr unsigned alpha_bytes = 200 * 100 * sizeof(float);
constexpr unsigned total = uv_bytes + alpha_bytes;
constexpr unsigned chunk = 128; // One warp of 32-bit words.
constexpr unsigned record = chunk + sizeof(unsigned);
constexpr unsigned limit = (total - 1) / record;
static_assert(uv_bytes % chunk == 0 && alpha_bytes % chunk == 0);

struct Stats {
    std::uint64_t full = 0, partial = 0, unchanged = 0, chunks = 0;
};

// Compare against the last submitted pair of maps, independent of which GL
// names or encoder surfaces were used. Pack contiguous payloads then indices.
struct History {
    std::array<unsigned char, total> previous;
    std::array<unsigned, limit> indices;
    Stats stats;

    unsigned pack(const unsigned char* uv, const unsigned char* alpha, unsigned char* packet) {
        unsigned count = 0;
        const auto append = [&](const unsigned char* src, unsigned start, unsigned bytes) {
            for (unsigned i = 0; i < bytes; i += chunk) {
                auto* dst = previous.data() + start + i;
                if (!std::memcmp(src + i, dst, chunk)) continue;
                if (count == limit) return false;
                std::memcpy(dst, src + i, chunk);
                std::memcpy(packet + count * chunk, src + i, chunk);
                indices[count++] = (start + i) / chunk;
            }
            return true;
        };
        if (!stats.full || !append(uv, 0, uv_bytes) || !append(alpha, uv_bytes, alpha_bytes)) {
            std::memcpy(previous.data(), uv, uv_bytes);
            std::memcpy(previous.data() + uv_bytes, alpha, alpha_bytes);
            std::memcpy(packet, previous.data(), total);
            ++stats.full;
            return total;
        }
        if (!count) {
            ++stats.unchanged;
            return 0;
        }
        std::memcpy(packet + count * chunk, indices.data(), count * sizeof(unsigned));
        ++stats.partial;
        stats.chunks += count;
        return count * record;
    }
};

static __global__ void scatter(const unsigned* packet, unsigned count, unsigned* maps) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned slot = i / 32;
    if (slot >= count) return;
    const unsigned dest = packet[count * 32 + slot];
    maps[dest * 32 + i % 32] = packet[i];
}

// All draws and updates share one stream. The scratch buffer can be reused
// there immediately. The caller retains the pinned packet until draw completion.
inline cudaError_t upload(const unsigned char* packet, unsigned bytes, unsigned char* scratch,
                          float4* maps, cudaStream_t stream) {
    if (bytes == 0) return cudaSuccess;
    if (bytes == total) return cudaMemcpyAsync(maps, packet, total, cudaMemcpyHostToDevice, stream);
    if (bytes > total || bytes % record) return cudaErrorInvalidValue;
    const auto status = cudaMemcpyAsync(scratch, packet, bytes, cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    const unsigned count = bytes / record;
    scatter<<<(count + 3) / 4, 128, 0, stream>>>(reinterpret_cast<const unsigned*>(scratch),
                                                 count, reinterpret_cast<unsigned*>(maps));
    return cudaGetLastError();
}

}  // namespace x5::map_delta
