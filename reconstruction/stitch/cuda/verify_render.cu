#include "render_stitch.cuh"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

void check_driver(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(message ? message : "CUDA driver operation failed");
}

template<class Launch>
float benchmark(Launch launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    check(cudaEventRecord(start));
    constexpr int iterations = 100;
    for (int i = 0; i < iterations; ++i) launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float milliseconds;
    check(cudaEventElapsedTime(&milliseconds, start, end));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return milliseconds / iterations;
}

template<class T>
std::vector<T> read(const std::string& path, size_t count) {
    std::ifstream stream(path, std::ios::binary);
    std::vector<T> buffer(count);
    if (!stream.read(reinterpret_cast<char*>(buffer.data()), count * sizeof(T)) || stream.peek() != EOF) {
        throw std::runtime_error("Invalid binary size: " + path);
    }
    return buffer;
}

template<class T>
void write(const std::string& path, const std::vector<T>& buffer) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream.write(reinterpret_cast<const char*>(buffer.data()), buffer.size() * sizeof(T))) {
        throw std::runtime_error("Could not write: " + path);
    }
}

template<class T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const std::vector<T>& source) {
        check(cudaMemcpy(data, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

uint32_t float_bits(float x) {
    uint32_t word;
    std::memcpy(&word, &x, sizeof(word));
    return word;
}

struct PackedProjection {
    std::vector<unsigned> cols, rows;
    std::vector<short2> data;
};

PackedProjection pack_projection(const std::vector<float4>& captured, int width, int height) {
    PackedProjection packed{std::vector<unsigned>(width), std::vector<unsigned>(height),
                            std::vector<short2>(captured.size())};
    for (int x = 0; x < width; ++x) packed.cols[x] = float_bits(captured[x].z);
    for (int y = 0; y < height; ++y) packed.rows[y] = float_bits(captured[size_t(y) * width].w);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t i = size_t(y) * width + x;
            const auto u = float_bits(captured[i].z), v = float_bits(captured[i].w);
            const int64_t dx = int64_t(u) - packed.cols[x], dy = int64_t(v) - packed.rows[y];
            if (dx < -32768 || dx > 32767 || dy < -32768 || dy > 32767) {
                throw std::runtime_error("Projection is not representable by 16-bit deltas");
            }
            packed.data[i] = make_short2(short(dx), short(dy));
        }
    }
    return packed;
}

template<class T>
struct Texture {
    cudaArray_t data = nullptr;
    cudaTextureObject_t handle = 0;
    Texture(const std::string& path, int width, int height, bool normalized_filter = true,
            bool reverse_rows = false) {
        auto source = read<T>(path, size_t(width) * height);
        if (reverse_rows) {
            for (int y = 0; y < height / 2; ++y) {
                auto first = source.begin() + size_t(y) * width;
                std::swap_ranges(first, first + width, source.begin() + size_t(height - 1 - y) * width);
            }
        }
        const auto format = cudaCreateChannelDesc<T>();
        check(cudaMallocArray(&data, &format, width, height));
        try {
            const size_t pitch = sizeof(T) * width;
            check(cudaMemcpy2DToArray(data, 0, 0, source.data(), pitch, pitch, height,
                                      cudaMemcpyHostToDevice));
            cudaResourceDesc resource{};
            resource.resType = cudaResourceTypeArray;
            resource.res.array.array = data;
            cudaTextureDesc sampler{};
            sampler.normalizedCoords = normalized_filter;
            sampler.filterMode = normalized_filter ? cudaFilterModeLinear : cudaFilterModePoint;
            sampler.readMode = normalized_filter ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
            sampler.addressMode[0] = sampler.addressMode[1] = cudaAddressModeClamp;
            check(cudaCreateTextureObject(&handle, &resource, &sampler, nullptr));
        } catch (...) {
            cudaFreeArray(data);
            throw;
        }
    }
    ~Texture() { cudaDestroyTextureObject(handle); cudaFreeArray(data); }
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
};

template<class T>
struct PitchedTexture {
    T* data = nullptr;
    size_t pitch = 0;
    cudaTextureObject_t handle = 0;

    PitchedTexture(int width, int height) {
        check(cudaMallocPitch(&data, &pitch, size_t(width) * sizeof(T), height));
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypePitch2D;
        resource.res.pitch2D.devPtr = data;
        resource.res.pitch2D.desc = cudaCreateChannelDesc<T>();
        resource.res.pitch2D.width = width;
        resource.res.pitch2D.height = height;
        resource.res.pitch2D.pitchInBytes = pitch;
        cudaTextureDesc sampler{};
        sampler.normalizedCoords = true;
        sampler.filterMode = cudaFilterModeLinear;
        sampler.readMode = cudaReadModeNormalizedFloat;
        sampler.addressMode[0] = sampler.addressMode[1] = cudaAddressModeClamp;
        try { check(cudaCreateTextureObject(&handle, &resource, &sampler, nullptr)); }
        catch (...) { cudaFree(data); throw; }
    }

    ~PitchedTexture() { cudaDestroyTextureObject(handle); cudaFree(data); }
    PitchedTexture(const PitchedTexture&) = delete;
    PitchedTexture& operator=(const PitchedTexture&) = delete;
};

struct Comparison {
    size_t pixels = 0, channels = 0, above = 0, below = 0;
    std::array<size_t, 256> errors{};
    double mse = 0;
};

Comparison compare(const std::vector<uchar4>& result, const std::vector<uchar4>& expected,
                   int width, int height) {
    Comparison stats;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const uchar4 a = result[size_t(y) * width + x];
            const uchar4 b = expected[size_t(y) * width + x];
            const int delta[] = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
            int maximum = 0;
            for (int d : delta) {
                stats.channels += d != 0;
                stats.above += d > 0;
                stats.below += d < 0;
                stats.mse += d * d;
                maximum = std::max(maximum, abs(d));
            }
            ++stats.errors[maximum];
            stats.pixels += maximum != 0;
        }
    }
    stats.mse /= double(expected.size()) * 4.0;
    return stats;
}

bool verify_nv12(const x5::StitchDraw& draw, const std::string& oracle_ptx,
                 const std::string& oracle_rgba, int width, int height, const char* output_path,
                 bool reverse_rows) {
    if ((width | height) & 1) throw std::runtime_error("NV12 dimensions must be even");
    const int y_pitch = width + 32, uv_pitch = width + 64;
    const size_t y_size = size_t(y_pitch) * height, uv_size = size_t(uv_pitch) * (height / 2);
    Buffer<unsigned char> y(y_size), uv(uv_size), expected_y(y_size), expected_uv(uv_size);
    Texture<uchar4> source(oracle_rgba, width, height, false, reverse_rows);
    const auto clear = [](auto& buffer, size_t size) { check(cudaMemset(buffer.data, 0xe5, size)); };
    clear(y, y_size);
    clear(uv, uv_size);
    clear(expected_y, y_size);
    clear(expected_uv, uv_size);
    const x5::Nv12Target target{y.data, uv.data, size_t(y_pitch), size_t(uv_pitch), reverse_rows};
    check(x5::render_stitch_nv12(draw, target, width, height, nullptr));
    CUmodule module;
    check_driver(cuModuleLoad(&module, oracle_ptx.c_str()));
    try {
        CUfunction kernel;
        check_driver(cuModuleGetFunction(&kernel, module, "_Z18rgb2nv12_fullrangePhS_yiiiiN9arvrender10ColorSpaceE"));
        int count = width * height, pitch_y = y_pitch, pitch_uv = uv_pitch, color_space = 1;
        void* arguments[] = {&expected_y.data, &expected_uv.data, &source.handle,
                             &count, &width, &pitch_y, &pitch_uv, &color_space};
        check_driver(cuLaunchKernel(kernel, (count + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, arguments, nullptr));
        check(cudaDeviceSynchronize());
    } catch (...) {
        cuModuleUnload(module);
        throw;
    }
    check_driver(cuModuleUnload(module));
    const auto differences = [](const auto& candidate, const auto& reference, size_t bytes) {
        std::vector<unsigned char> a(bytes), b(bytes);
        check(cudaMemcpy(a.data(), candidate.data, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), reference.data, bytes, cudaMemcpyDeviceToHost));
        size_t count = 0;
        for (size_t i = 0; i < bytes; ++i) count += a[i] != b[i];
        return count;
    };
    const size_t y_diff = differences(y, expected_y, y_size);
    const size_t uv_diff = differences(uv, expected_uv, uv_size);
    std::printf("NV12 vs SDK PTX: %zu Y bytes, %zu UV bytes differ (including pitch padding)\n", y_diff, uv_diff);
    if (output_path) {
        const size_t luma = size_t(width) * height;
        std::vector<unsigned char> packed(luma + luma / 2);
        check(cudaMemcpy2D(packed.data(), width, y.data, y_pitch, width, height, cudaMemcpyDeviceToHost));
        check(cudaMemcpy2D(packed.data() + luma, width, uv.data, uv_pitch, width, height / 2,
                           cudaMemcpyDeviceToHost));
        write(output_path, packed);
    }
    const float milliseconds = benchmark([&] { check(x5::render_stitch_nv12(draw, target, width, height, nullptr)); });
    std::printf("resident CUDA fused NV12 %.3f ms\n", milliseconds);
    return y_diff == 0 && uv_diff == 0;
}

size_t count_differences(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    if (a.size() != b.size()) throw std::runtime_error("Plane length mismatch");
    size_t count = 0;
    for (size_t i = 0; i < a.size(); ++i) count += a[i] != b[i];
    return count;
}

std::vector<unsigned char> download(const void* src, size_t pitch, int width, int height) {
    std::vector<unsigned char> bytes(size_t(width) * height);
    check(cudaMemcpy2D(bytes.data(), width, src, pitch, width, height, cudaMemcpyDeviceToHost));
    return bytes;
}

bool verify_encoder(const x5::StitchDraw& draw, const std::string& encoder_prefix,
                    const std::string& plane_prefix, int width, int height) {
    if ((width | height) & 1) throw std::runtime_error("Encoder dimensions must be even");
    PitchedTexture<unsigned char> y(width, height);
    PitchedTexture<uchar2> uv(width / 2, height / 2);
    const x5::Nv12Target intermediate{y.data, reinterpret_cast<unsigned char*>(uv.data), y.pitch, uv.pitch, true};
    const size_t size = size_t(width) * height;
    Buffer<unsigned char> output_y(size), output_uv(size / 2);
    const x5::Nv12Target output{output_y.data, output_uv.data, size_t(width), size_t(width)};
    const x5::PlaneDraw plane{y.handle, uv.handle, draw.chroma_center, draw.r_v, draw.g_u, draw.g_v, draw.b_u};
    const auto launch = [&] {
        check(x5::render_stitch_nv12(draw, intermediate, width, height, nullptr));
        check(x5::render_plane_nv12(plane, output, width, height, nullptr));
    };
    launch();
    const auto middle_y = download(y.data, y.pitch, width, height);
    const auto middle_uv = download(uv.data, uv.pitch, width, height / 2);
    const auto ref_y = read<unsigned char>(plane_prefix + "-samplerImage.bin", size);
    const auto ref_u = read<unsigned char>(plane_prefix + "-samplerImage_sub0.bin", size / 4);
    const auto ref_v = read<unsigned char>(plane_prefix + "-samplerImage_sub1.bin", size / 4);
    const size_t middle_y_diff = count_differences(middle_y, ref_y);
    size_t u_diff = 0, v_diff = 0;
    for (size_t i = 0; i < ref_u.size(); ++i) {
        u_diff += middle_uv[i * 2] != ref_u[i];
        v_diff += middle_uv[i * 2 + 1] != ref_v[i];
    }
    const size_t encoder_y_diff = count_differences(download(output_y.data, width, width, height),
        read<unsigned char>(encoder_prefix + "-plane-0.bin", size));
    const size_t encoder_uv_diff = count_differences(download(output_uv.data, width, width, height / 2),
        read<unsigned char>(encoder_prefix + "-plane-1.bin", size / 2));
    std::printf("Intermediate vs SDK textures: %zu Y, %zu U, %zu V bytes differ\n", middle_y_diff, u_diff, v_diff);
    std::printf("Two-pass NV12 vs SDK encoder: %zu Y, %zu UV bytes differ\n", encoder_y_diff, encoder_uv_diff);
    std::printf("resident CUDA two-pass NV12 %.3f ms\n", benchmark(launch));
    return !(middle_y_diff || u_diff || v_diff || encoder_y_diff || encoder_uv_diff);
}

void verify_array_seam(const std::string& prefix) {
    const Texture<unsigned char> left(prefix + "-left-luma.bin", x5::seam_lens_size,
                                      x5::seam_lens_size, false);
    const Texture<unsigned char> right(prefix + "-right-luma.bin", x5::seam_lens_size,
                                       x5::seam_lens_size, false);
    Buffer<float2> left_map(x5::seam_pixels), right_map(x5::seam_pixels);
    left_map.upload(read<float2>(prefix + "-left-map.bin", x5::seam_pixels));
    right_map.upload(read<float2>(prefix + "-right-map.bin", x5::seam_pixels));
    const auto expected_left = read<unsigned char>(prefix + "-left-strip.bin", x5::seam_pixels);
    const auto expected_right = read<unsigned char>(prefix + "-right-strip.bin", x5::seam_pixels);
    const x5::ArraySeamLuma inputs[] = {{left.handle, left_map.data}, {right.handle, right_map.data}};
    Buffer<unsigned char> output(2 * x5::seam_pixels);
    check(x5::sample_seam_luma(inputs[0], &inputs[1], output.data, nullptr));
    if (download(output.data, x5::seam_width, x5::seam_width, x5::seam_height) != expected_left ||
        download(output.data + x5::seam_pixels, x5::seam_width, x5::seam_width, x5::seam_height) !=
            expected_right) {
        throw std::runtime_error("Array seam samples differ from SDK samples: " + prefix);
    }
    check(x5::sample_seam_luma(inputs[1], nullptr, output.data, nullptr));
    if (download(output.data, x5::seam_width, x5::seam_width, x5::seam_height) != expected_right) {
        throw std::runtime_error("Single array seam differs from SDK samples: " + prefix);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--seam-ref") == 0) {
        try {
            for (int i = 2; i < argc; ++i) verify_array_seam(argv[i]);
            std::printf("CUDA array seam samples matched the SDK for %d frame pairs\n", argc - 2);
            return 0;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
    const bool use_footprints = argc > 1 && std::strcmp(argv[argc - 1], "--footprints") == 0;
    if (use_footprints) --argc;
    const bool use_packed = argc > 1 && std::strcmp(argv[argc - 1], "--packed-projection") == 0;
    if (use_packed) --argc;
    const char* encoder_prefix = nullptr;
    const char* plane_prefix = nullptr;
    if (argc > 3 && std::strcmp(argv[argc - 3], "--encoder-ref") == 0) {
        encoder_prefix = argv[argc - 2];
        plane_prefix = argv[argc - 1];
        argc -= 3;
    }
    const bool reverse_nv12 = argc > 1 && std::strcmp(argv[argc - 1], "--reverse-nv12-rows") == 0;
    if (reverse_nv12) --argc;
    const char* nv12_output = nullptr;
    if (argc > 2 && std::strcmp(argv[argc - 2], "--nv12-output") == 0) {
        nv12_output = argv[argc - 1];
        argc -= 2;
    }
    const char* oracle = nullptr;
    if (argc > 2 && std::strcmp(argv[argc - 2], "--nv12-ptx") == 0) {
        oracle = argv[argc - 1];
        argc -= 2;
    }
    if (argc < 14 || argc > 17) {
        std::fprintf(stderr, "usage: %s PREFIX WIDTH HEIGHT MAP_W MAP_H LENS_W LENS_H BOX CENTER RV GU GV BU [OUTPUT [GL_GEOMETRY [YUV_PREFIX]]] [--nv12-ptx PTX_PATH] [--nv12-output FILE] [--reverse-nv12-rows] [--encoder-ref ENCODER_PREFIX PLANE_PREFIX] [--packed-projection | --footprints]\n", argv[0]);
        return 2;
    }
    try {
        if (use_packed && argc < 16) throw std::runtime_error("Packed projection needs GL_GEOMETRY");
        if (use_footprints && (use_packed || argc < 16)) {
            throw std::runtime_error("Footprints need GL_GEOMETRY and exclude packed projection");
        }
        if ((nv12_output || reverse_nv12) && !oracle) throw std::runtime_error("NV12 options require --nv12-ptx");
        const std::string prefix = argv[1];
        const int width = std::stoi(argv[2]), height = std::stoi(argv[3]);
        const int map_width = std::stoi(argv[4]), map_height = std::stoi(argv[5]);
        const int lens_width = std::stoi(argv[6]), lens_height = std::stoi(argv[7]);
        for (int size : {width, height, map_width, map_height, lens_width, lens_height}) {
            if (size <= 0 || size > 8192) throw std::runtime_error("Unsupported dimensions");
        }
        const float box = std::stof(argv[8]);
        if (!std::isfinite(box) || box < 0 || box > 16) throw std::runtime_error("Unsupported filter box");
        if (use_footprints && (box != 3 || lens_width != 2880 || lens_height != 2880)) {
            throw std::runtime_error("Footprints require the X5 2880x2880 lenses and a 3x3 filter box");
        }
        Texture<unsigned char> left_y(prefix + "-samplerImage.bin", lens_width, lens_height);
        Texture<uchar2> left_uv(prefix + "-samplerImage_sub0.bin", lens_width / 2, lens_height / 2);
        Texture<unsigned char> right_y(prefix + "-samplerImageRight.bin", lens_width, lens_height);
        Texture<uchar2> right_uv(prefix + "-samplerImageRight_sub0.bin", lens_width / 2, lens_height / 2);
        Buffer<float4> uv(size_t(map_width) * map_height);
        Buffer<float> alpha(size_t(map_width) * map_height);
        uv.upload(read<float4>(prefix + "-leftUVLookupMap.bin", size_t(map_width) * map_height));
        alpha.upload(read<float>(prefix + "-leftAlphaLookupMap.bin", size_t(map_width) * map_height));
        x5::StitchDraw draw{left_y.handle, left_uv.handle, right_y.handle, right_uv.handle,
            uv.data, alpha.data, map_width, map_height, lens_width, lens_height, make_float2(box, box),
            std::stof(argv[9]), std::stof(argv[10]), std::stof(argv[11]), std::stof(argv[12]), std::stof(argv[13])};
        const size_t count = size_t(width) * height;
        Buffer<float2> projected(argc >= 16 && !use_packed && !use_footprints ? count : 1);
        Buffer<short2> projection_delta(use_packed ? count : 1);
        Buffer<unsigned> projection_cols(use_packed ? width : 1), projection_rows(use_packed ? height : 1);
        Buffer<unsigned char> footprint_selectors(use_footprints ? count : 1);
        Buffer<x5::AxisSample> footprint_columns(use_footprints ? size_t(width) * 8 : 1);
        Buffer<x5::AxisSample> footprint_rows(use_footprints ? size_t(height) * 4 : 1);
        Buffer<x5::AxisRange> footprint_ranges(use_footprints ? size_t(width) + height : 1);
        if (argc >= 16) {
            const auto geometry = read<float4>(argv[15], count);
            if (use_packed) {
                const auto packed = pack_projection(geometry, width, height);
                projection_delta.upload(packed.data);
                projection_cols.upload(packed.cols);
                projection_rows.upload(packed.rows);
                draw.projection_delta = projection_delta.data;
                draw.projection_cols = projection_cols.data;
                draw.projection_rows = projection_rows.data;
            } else if (use_footprints) {
                const auto plan = x5::prepare_footprints(geometry, width, height, map_width, map_height, true);
                footprint_selectors.upload(plan.selectors);
                draw.footprint_selectors = footprint_selectors.data;
                if (!plan.ranges.empty()) {
                    footprint_ranges.upload(plan.ranges);
                    draw.footprint_ranges = footprint_ranges.data;
                } else {
                    footprint_columns.upload(plan.columns);
                    footprint_rows.upload(plan.rows);
                    draw.footprint_columns = footprint_columns.data;
                    draw.footprint_rows = footprint_rows.data;
                }
                std::printf("Projection footprint ranges: %zu\n", plan.ranges.size());
            } else {
                std::vector<float2> coordinates(count);
                std::transform(geometry.begin(), geometry.end(), coordinates.begin(), [](float4 value) {
                    return make_float2(value.z, value.w);
                });
                projected.upload(coordinates);
                draw.projected = projected.data;
            }
        }
        Buffer<uchar4> rendered(count);
        const auto launch = [&] { check(x5::render_stitch(draw, rendered.data, width, height, nullptr)); };
        launch();
        check(cudaDeviceSynchronize());

        std::vector<uchar4> result(count);
        check(cudaMemcpy(result.data(), rendered.data, count * sizeof(uchar4), cudaMemcpyDeviceToHost));
        if (argc >= 15) write(argv[14], result);
        if (argc >= 17) {
            Buffer<float4> sampled(count);
            std::vector<float4> values(count);
            for (bool left : {true, false}) {
                check(x5::probe_stitch_yuv(draw, sampled.data, width, height, left, nullptr));
                check(cudaGetLastError());
                check(cudaMemcpy(values.data(), sampled.data, count * sizeof(float4), cudaMemcpyDeviceToHost));
                write(std::string(argv[16]) + (left ? "-left.float4" : "-right.float4"), values);
            }
        }
        const auto expected = read<uchar4>(prefix + "-output.rgba", count);
        const auto stats = compare(result, expected, width, height);
        std::printf("%zu/%zu pixels differ, %zu channels; PSNR %.3f dB; exact %zu, ±1 %zu, ±2 %zu\n",
                    stats.pixels, count, stats.channels, 10 * log10(255.0 * 255.0 / stats.mse),
                    stats.errors[0], stats.errors[1], stats.errors[2]);
        std::printf("channel deviations: %zu above SDK, %zu below SDK\n", stats.above, stats.below);
        for (int i = 255; i > 0; --i) {
            if (!stats.errors[i]) continue;
            std::printf("maximum absolute difference %d (%zu pixels)\n", i, stats.errors[i]);
            break;
        }
        std::printf("resident CUDA render %.3f ms\n", benchmark(launch));
        const bool nv12_matches = !oracle || verify_nv12(draw, oracle, prefix + "-output.rgba", width, height,
                                                        nv12_output, reverse_nv12);
        const bool encoder_matches = !encoder_prefix || verify_encoder(draw, encoder_prefix, plane_prefix, width, height);
        return stats.pixels || !nv12_matches || !encoder_matches ? 1 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
