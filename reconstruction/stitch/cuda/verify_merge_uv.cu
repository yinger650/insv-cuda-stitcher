#include "merge_uv.cuh"

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace arvrender {
// SDK export, used as the oracle for the CV_32FC2 branch.
void MergeUVMap(const cv::Mat& left, const cv::Mat& right, float* output);
}

namespace {

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename Element>
struct DeviceMap {
    Element* data = nullptr;
    size_t pitch = 0;

    DeviceMap(int width, int height) {
        check(cudaMallocPitch(&data, &pitch, size_t(width) * sizeof(Element), height));
    }

    ~DeviceMap() { cudaFree(data); }
};

void fill_map(cv::Mat& map, std::mt19937& rng) {
    for (int y = 0; y < map.rows; ++y) {
        auto* row = map.ptr<unsigned char>(y);
        for (int component = 0; component < 2 * map.cols; ++component) {
            // Also exercises NaN payloads, infinities and signed zero as opaque bits.
            const uint32_t bits = rng();
            std::memcpy(row + component * sizeof(bits), &bits, sizeof(bits));
        }
    }
    const uint32_t edge_values[] = {0x80000000, 0x7fc12345, 0xff800000, 0x00000001};
    const size_t edge_bytes = std::min(sizeof(edge_values), size_t(map.cols) * sizeof(float2));
    std::memcpy(map.ptr(), edge_values, edge_bytes);
}

void verify(const cv::Mat& left, const cv::Mat& right,
            std::vector<float>& expected, int iterations) {
    const int width = left.cols;
    const int height = left.rows;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DeviceMap<float2> device_left(width, height), device_right(width, height);
    DeviceMap<float4> device_output(width, height);
    const size_t input_row_bytes = size_t(width) * sizeof(float2);
    const size_t output_row_bytes = size_t(width) * sizeof(float4);
    check(cudaMemcpy2DAsync(device_left.data, device_left.pitch, left.data, left.step[0],
                            input_row_bytes, height, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpy2DAsync(device_right.data, device_right.pitch, right.data, right.step[0],
                            input_row_bytes, height, cudaMemcpyHostToDevice, stream));

    const auto launch = [&] {
        check(x5::merge_uv(device_left.data, device_left.pitch, device_right.data,
                           device_right.pitch, device_output.data, device_output.pitch,
                           width, height, stream));
    };
    launch();
    check(cudaStreamSynchronize(stream));
    std::vector<float> actual(expected.size());
    check(cudaMemcpy2D(actual.data(), output_row_bytes, device_output.data,
                       device_output.pitch, output_row_bytes, height, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < expected.size(); ++i) {
        uint32_t reference, candidate;
        std::memcpy(&reference, &expected[i], sizeof(reference));
        std::memcpy(&candidate, &actual[i], sizeof(candidate));
        if (reference != candidate) {
            std::fprintf(stderr, "%dx%d: differs at (%zu,%zu), channel %zu: %08x != %08x\n",
                         width, height, i / 4 % width, i / 4 / width, i % 4,
                         reference, candidate);
            std::exit(EXIT_FAILURE);
        }
    }
    std::printf("%dx%d: exact match (%zu bytes)", width, height, output_row_bytes * height);
    if (iterations > 0) {
        const auto cpu_start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) arvrender::MergeUVMap(left, right, expected.data());
        const auto cpu_end = std::chrono::steady_clock::now();
        const double cpu_us = std::chrono::duration<double, std::micro>(cpu_end - cpu_start).count();
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(start, stream));
        for (int i = 0; i < iterations; ++i) launch();
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float gpu_ms;
        check(cudaEventElapsedTime(&gpu_ms, start, end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        std::printf(" | CPU %.3f us, resident CUDA %.3f us per call",
                    cpu_us / iterations, 1000.0 * gpu_ms / iterations);
    }
    std::puts("");
    check(cudaStreamDestroy(stream));
}

void verify_generated(int width, int height, int iterations) {
    cv::Mat left_storage(height, width + 3, CV_32FC2);
    cv::Mat right_storage(height, width + 7, CV_32FC2);
    cv::Mat left = left_storage.colRange(1, width + 1);
    cv::Mat right = right_storage.colRange(2, width + 2);
    std::mt19937 rng(42);
    fill_map(left, rng);
    fill_map(right, rng);
    std::vector<float> expected(size_t(width) * height * 4);
    arvrender::MergeUVMap(left, right, expected.data());
    verify(left, right, expected, iterations);
}

void verify_capture(const char* path) {
    std::ifstream input(path, std::ios::binary);
    uint32_t dimensions[2];
    if (!input.read(reinterpret_cast<char*>(dimensions), sizeof(dimensions)) ||
        !dimensions[0] || !dimensions[1] || uint64_t(dimensions[0]) * dimensions[1] > 2000000) {
        std::fprintf(stderr, "Invalid capture dimensions: %s\n", path);
        std::exit(EXIT_FAILURE);
    }
    const int width = dimensions[0], height = dimensions[1];
    cv::Mat left(height, width, CV_32FC2), right(height, width, CV_32FC2);
    std::vector<float> expected(size_t(width) * height * 4);
    const size_t bytes = size_t(width) * height * sizeof(float2);
    if (!input.read(reinterpret_cast<char*>(left.data), bytes) ||
        !input.read(reinterpret_cast<char*>(right.data), bytes) ||
        !input.read(reinterpret_cast<char*>(expected.data()), 2 * bytes) || input.peek() != EOF) {
        std::fprintf(stderr, "Invalid capture length: %s\n", path);
        std::exit(EXIT_FAILURE);
    }
    std::printf("%s: ", path);
    verify(left, right, expected, 0);
}

}  // namespace

int main(int argc, char** argv) {
    verify_generated(1, 1, 0);
    verify_generated(259, 131, 0);
    verify_generated(200, 100, 10000);
    verify_generated(1920, 960, 1000);
    for (int i = 1; i < argc; ++i) verify_capture(argv[i]);
}
