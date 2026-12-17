#include "temporal_median.cuh"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<typename T>
class Buffer {
public:
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data = nullptr;
};

std::vector<float2> read_flow(const std::filesystem::path& path, size_t count) {
    std::vector<float2> flow(count);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = std::streamsize(count * sizeof(float2));
    if (!file || file.tellg() != bytes ||
        !file.seekg(0).read(reinterpret_cast<char*>(flow.data()), bytes)) {
        throw std::runtime_error("Invalid flow fixture " + path.string());
    }
    return flow;
}

size_t compare_flow(const std::filesystem::path& prefix, const x5::ActiveMedianBand& band, size_t count) {
    auto expected = read_flow(prefix.string() + "-output.bin", count);
    std::vector<float2> actual(count);
    check(cudaMemcpy(actual.data(), band.flow, count * sizeof(float2), cudaMemcpyDeviceToHost));
    size_t mismatches = 0;
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(float2)) != 0) {
            if (mismatches == 0) {
                std::fprintf(stderr, "%s index %zu expected (%a, %a), got (%a, %a)\n", prefix.c_str(), i,
                             expected[i].x, expected[i].y, actual[i].x, actual[i].y);
            }
            ++mismatches;
        }
    }
    return mismatches;
}

float benchmark(const std::array<x5::ActiveMedianBand, 2>& bands) {
    constexpr int repetitions = 2000;
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    for (int i = 0; i < repetitions; ++i) {
        check(x5::temporal_median_active(bands[0], bands[1], nullptr));
    }
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return milliseconds * 1000 / repetitions;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 12) {
        std::fprintf(stderr, "usage: %s CAPTURE WIDTH HEIGHT STRIDE COUNT ORIGIN0 SCALE0 BINS0 ORIGIN1 SCALE1 BINS1\n",
                     argv[0]);
        return 2;
    }
    try {
        const std::filesystem::path root = argv[1];
        const int width = std::stoi(argv[2]);
        const int height = std::stoi(argv[3]);
        const int stride = std::stoi(argv[4]);
        const int calls = std::stoi(argv[5]);
        if (width <= 0 || height <= 0 || stride < width || stride > 8192 || height > 8192 ||
            calls <= 0 || calls > 256) throw std::runtime_error("Unsupported capture shape or count");
        const size_t points = size_t(width) * height;
        const size_t elements = size_t(height - 1) * stride + width;
        Buffer<float2> flow0(elements), flow1(elements);
        Buffer<int2> history0(points), history1(points);
        check(cudaMemset(history0.data, 255, points * sizeof(int2)));
        check(cudaMemset(history1.data, 255, points * sizeof(int2)));
        const std::array<x5::ActiveMedianBand, 2> bands{{
            {flow0.data, history0.data, width, height, stride,
             std::stof(argv[6]), std::stof(argv[7]), std::stoi(argv[8])},
            {flow1.data, history1.data, width, height, stride,
             std::stof(argv[9]), std::stof(argv[10]), std::stoi(argv[11])},
        }};
        size_t mismatches = 0;
        for (int call = 0; call < calls; ++call) {
            std::array<std::filesystem::path, 2> prefixes;
            for (size_t id = 0; id < bands.size(); ++id) {
                const auto prefix = root / ("median-" + std::to_string(id) + "-" + std::to_string(call));
                const auto input = read_flow(prefix.string() + "-input.bin", elements);
                check(cudaMemcpy(bands[id].flow, input.data(), elements * sizeof(float2), cudaMemcpyHostToDevice));
                prefixes[id] = prefix;
            }
            check(x5::temporal_median_active(bands[0], bands[1], nullptr));
            for (size_t id = 0; id < bands.size(); ++id) {
                mismatches += compare_flow(prefixes[id], bands[id], elements);
            }
        }
        std::printf("%zu/%zu float2 entries differ across %d consecutive calls per band\n",
                    mismatches, calls * elements * bands.size(), calls);
        std::printf("resident CUDA median for two bands %.3f us\n", benchmark(bands));
        return mismatches ? 1 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
