#include "stitch_map_deltas.cuh"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace x5::map_delta;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// The SDK archive contains two float2 planes, alpha and 20 bytes of rotation
// metadata per draw. Compare raw map bytes before interpolation or quantization.
void check_archive(const char* path, cudaStream_t stream, unsigned char* scratch,
                   float4* maps, unsigned char* packet, unsigned char* copy) {
    std::ifstream input(path, std::ios::binary);
    std::vector<unsigned char> raw(total + 20), interleaved(uv_bytes);
    History history;
    for (unsigned frame = 0; frame < 12084; ++frame) {
        if (!input.read(reinterpret_cast<char*>(raw.data()), raw.size()))
            throw std::runtime_error("Missing or short X5 map archive");
        for (unsigned i = 0; i < uv_bytes / 2; i += 8) {
            std::memcpy(interleaved.data() + 2 * i, raw.data() + i, 8);
            std::memcpy(interleaved.data() + 2 * i + 8, raw.data() + uv_bytes / 2 + i, 8);
        }
        const auto* alpha = raw.data() + uv_bytes;
        const unsigned bytes = history.pack(interleaved.data(), alpha, packet);
        check(upload(packet, bytes, scratch, maps, stream));
        check(cudaMemcpyAsync(copy, maps, total, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (std::memcmp(copy, interleaved.data(), uv_bytes) || std::memcmp(copy + uv_bytes, alpha, alpha_bytes)) {
            std::fprintf(stderr, "Map discrepancy at source frame %u\n", frame);
            throw std::runtime_error("Restored maps differ from archive");
        }
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad())
        throw std::runtime_error("Invalid X5 map archive length or read failure");
    const auto& s = history.stats;
    std::printf("All 12084 archived UV and alpha maps match. Uploaded %llu of %llu bytes.\n",
                static_cast<unsigned long long>(s.full * total + s.chunks * record), 12084ULL * total);
}

int main(int argc, char** argv) try {
    if (argc > 2) throw std::runtime_error("usage: test_stitch_map_deltas [map-archive.bin]");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned char *scratch, *packets, *copies;
    float4* maps;
    constexpr unsigned frames = 8;
    check(cudaMalloc(&maps, total));
    check(cudaMalloc(&scratch, total));
    check(cudaMallocHost(&packets, frames * total));
    check(cudaMallocHost(&copies, frames * total));
    std::vector<unsigned char> input(total), expected(frames * total);
    History history;
    unsigned next = 0;
    auto submit = [&](unsigned wanted) {
        if (next >= frames) throw std::runtime_error("Too many submissions");
        const auto offset = next++ * total;
        std::memcpy(expected.data() + offset, input.data(), total);
        auto* data = packets + offset;
        const unsigned bytes = history.pack(input.data(), input.data() + uv_bytes, data);
        if (bytes != wanted) throw std::runtime_error("Wrong patch length");
        check(upload(data, bytes, scratch, maps, stream));
        check(cudaMemcpyAsync(copies + offset, maps, total, cudaMemcpyDeviceToHost, stream));
    };
    submit(total); // Even all-zero input must initialize both device maps.
    submit(0);
    for (unsigned i : {0u, uv_bytes - 1, uv_bytes, total - 1}) input[i] ^= 0x80;
    submit(4 * record);
    input[uv_bytes + 3] ^= 0x80; // Change the sign bit of an alpha value.
    submit(record);
    for (unsigned i = 0; i < limit; ++i) input[i * chunk] ^= 1;
    submit(limit * record);
    for (unsigned i = 0; i <= limit; ++i) input[i * chunk] ^= 2;
    submit(total);
    submit(0); // Dense fallback must have replaced the entire history.
    input.back() ^= 1;
    submit(record);
    check(cudaStreamSynchronize(stream));
    const auto& s = history.stats;
    if (next != frames || s.full != 2 || s.partial != 4 || s.unchanged != 2 || s.chunks != limit + 6 ||
        std::memcmp(copies, expected.data(), expected.size())) throw std::runtime_error("Stitch map mismatch");
    if (argc == 2) check_archive(argv[1], stream, scratch, maps, packets, copies);
    check(cudaFreeHost(packets));
    check(cudaFreeHost(copies));
    check(cudaFree(scratch));
    check(cudaFree(maps));
    check(cudaStreamDestroy(stream));
    std::puts("All eight queued UV and alpha map updates match byte for byte.");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
