// Measure a continuous X5 encode with preloaded CUDA windows, then optionally
// test each independent IDR restart against the same length-prefixed packets.
#include "x5_nvenc_stats.hpp"
#include "x5_nvenc_device.hpp"
#include "x5_idr.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace {
using namespace x5_nvenc;
using Clock = std::chrono::steady_clock;
constexpr unsigned gop = 60, batch = 10 * gop, history = 2 * gop;
constexpr unsigned capacity = batch + history, pictures = frame_count + 1;
using Packet = std::vector<uint8_t>;

// Preserve just the IDR and its first P picture from each resident GOP.
// A packet comparison alone cannot distinguish quantizer changes from
// different coding decisions made at the same block quantizers.
struct BoundaryStats {
    struct Picture {
        unsigned ordinal = pictures;
        Encoder::BlockStats blocks;
    };
    static_assert(capacity % gop == 0);
    std::array<Picture, 2 * (capacity / gop)> baseline;
    Encoder::BlockStats current;

    Picture& at(unsigned i) {
        return baseline.at(2 * ((i % capacity) / gop) + (i % gop));
    }
    void save(unsigned i) {
        if (i % gop < 2) {
            auto& pic = at(i);
            pic.ordinal = i;
            pic.blocks = current;
        }
    }
    void compare(unsigned start, unsigned i, bool same, bool aligned) {
        if (i % gop >= 2) return;
        const auto& pic = at(i);
        if (pic.ordinal != i) throw std::runtime_error("Wrong resident statistics window");
        const BlockDiff diff(pic.blocks, current);
        if (!start && diff.first >= 0)
            throw std::runtime_error("Frame-zero block statistics differ");
        std::printf("{\"frame\":%u,\"start\":%u,\"same\":%s,\"aligned\":%s,\"blocks\":%zu,"
                    "\"qpDiff\":%u,\"bitsDiff\":%u,\"satdDiff\":%u,\"firstBlock\":%d}\n",
                    i, start, same ? "true" : "false", aligned ? "true" : "false", current.size(),
                    diff.qp, diff.bits, diff.satd, diff.first);
    }
};

void open_encoder(Encoder& enc, CUcontext ctx, bool stats) {
    enc.open(ctx, [&](NV_ENC_INITIALIZE_PARAMS& init) {
        if (!stats) return;
        enable_block_stats(enc, init);
    });
}

struct Window {
    std::array<Packet, capacity> reference;
    std::vector<uint8_t> host = std::vector<uint8_t>(bytes);
    CUdeviceptr base{};
    std::ifstream packets, pixels;
    char** paths;

    Window(const char* archive, char** files) : packets(archive, std::ios::binary), paths(files) {
        if (!packets) throw std::runtime_error("Cannot open packet archive");
        uint64_t size = 0;
        for (auto file = paths; *file; ++file) {
            auto length = std::filesystem::file_size(*file);
            if (!length || length % bytes) throw std::runtime_error("Invalid NV12 file size");
            size += length;
        }
        if (size != uint64_t(frame_count) * bytes) throw std::runtime_error("Expected all X5 NV12 frames");
        check(cuMemAlloc(&base, size_t(capacity) * pitch * rows), "allocate CUDA window");
    }
    ~Window() { cuMemFree(base); }
    CUdeviceptr address(unsigned i) const { return base + size_t(i % capacity) * pitch * rows; }

    void load(unsigned i) {
        // The SDK submits the last image twice with distinct timestamps.
        if (i < frame_count) {
            if (!pixels.is_open() || pixels.peek() == EOF) {
                if (pixels.bad() || !*paths) throw std::runtime_error("Missing NV12 input");
                if (pixels.is_open()) pixels.close();
                pixels.open(*paths++, std::ios::binary);
            }
            if (!pixels.read(reinterpret_cast<char*>(host.data()), bytes))
                throw std::runtime_error("Truncated NV12 input");
        }
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = host.data();
        copy.srcPitch = width;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = address(i);
        copy.dstPitch = pitch;
        copy.WidthInBytes = width;
        copy.Height = rows;
        check(cuMemcpy2D(&copy), "upload window frame");

        uint32_t size;
        if (!packets.read(reinterpret_cast<char*>(&size), sizeof size) || !size || size > 2 * bytes)
            throw std::runtime_error("Invalid packet length");
        auto& ref = reference[i % capacity];
        ref.resize(size);
        if (!packets.read(reinterpret_cast<char*>(ref.data()), size))
            throw std::runtime_error("Truncated reference packet");
    }
    bool matches(unsigned i, const void* data, unsigned size) const {
        const auto& ref = reference[i % capacity];
        return ref.size() == size && std::memcmp(ref.data(), data, size) == 0;
    }
};

// This specific IP configuration has no B pictures or lookahead. Drain each
// batch before timing stops. Only send EOS at the actual end of the session.
template<class Sink>
void run(Encoder& enc, const Window& w, unsigned first, unsigned end, bool final, BoundaryStats* stats, Sink sink) {
    auto* blocks = stats ? &stats->current : nullptr;
    for (unsigned i = first; i < end; ++i) {
        enc.submit(w.address(i), i, [](NV_ENC_PIC_PARAMS&) {});
        if (enc.submitted - enc.received == depth) enc.receive(sink, blocks);
    }
    if (final) enc.flush();
    while (enc.received != enc.submitted) enc.receive(sink, blocks);
}

struct Matches {
    unsigned count = 0, prefix = 0;
    void add(unsigned offset, bool same) {
        if (same) {
            ++count;
            if (offset == prefix) ++prefix;
        }
    }
};

void scan(CUcontext ctx, const Window& w, unsigned start, BoundaryStats* stats) {
    Encoder trial;
    open_encoder(trial, ctx, stats != nullptr);
    std::array<Matches, 1 + history / gop> hits{};
    const unsigned end = std::min(start + history + gop, pictures);
    run(trial, w, start, end, true, stats, [&](const void* data, unsigned size, unsigned i) {
        const bool same = w.matches(i, data, size);
        hits[(i - start) / gop].add(i % gop, same);
        if (stats && i % gop < 2) {
            bool aligned = same;
            if (i % gop == 0) {
                const auto packet = align_idr(data, size, start, i);
                aligned = w.matches(i, packet.data(), packet.size());
                if (!start && !aligned) throw std::runtime_error("Frame-zero IDR alignment failed");
            }
            stats->compare(start, i, same, aligned);
        }
    });
    trial.close();
    for (unsigned cut = start; cut < end; cut += gop) {
        const auto& match = hits[(cut - start) / gop];
        const unsigned length = std::min(gop, end - cut);
        if (!start && match.count != length) throw std::runtime_error("Frame-zero restart failed");
        std::printf("{\"cut\":%u,\"preroll\":%u,\"length\":%u,\"matches\":%u,\"prefix\":%u}\n",
                    cut, cut - start, length, match.count, match.prefix);
    }
}

void verify(CUcontext ctx, const char* archive, char** files, bool restarts, bool collect_stats, bool device_output) {
    Window window(archive, files);
    auto stats = collect_stats ? std::make_unique<BoundaryStats>() : nullptr;
    Encoder continuous;
    std::unique_ptr<DeviceBitstreams<batch>> device;
    if (device_output) {
        continuous.open(ctx, [](auto& init) { init.enableOutputInVidmem = 1; });
        device = std::make_unique<DeviceBitstreams<batch>>(continuous);
        device->open();
    } else {
        open_encoder(continuous, ctx, collect_stats);
    }
    unsigned next = 0;
    double seconds = 0, device_seconds = 0;
    for (unsigned first = 0; first < pictures; first += batch) {
        const unsigned end = std::min(first + batch, pictures);
        for (unsigned i = first; i < end; ++i) window.load(i);
        check(cuCtxSynchronize(), "wait for resident inputs");
        const auto begin = Clock::now();
        const auto compare = [&](const void* data, unsigned size, unsigned i) {
            if (!window.matches(i, data, size))
                throw std::runtime_error("Continuous packet mismatch at " + std::to_string(i));
            if (stats) stats->save(i);
        };
        if (device) {
            for (unsigned i = first; i < end; ++i) device->submit(window.address(i), i);
            device->drain(end == pictures);
            device_seconds += std::chrono::duration<double>(Clock::now() - begin).count();
            for (unsigned i = first; i < end; ++i) device->read(i, compare);
        } else {
            run(continuous, window, first, end, end == pictures, stats.get(), compare);
        }
        seconds += std::chrono::duration<double>(Clock::now() - begin).count();
        if (restarts) {
            while (next < end && (end == pictures || next + history + gop <= end)) {
                scan(ctx, window, next, stats.get());
                next += gop;
            }
        }
        std::fprintf(stderr, "%u packets verified, %.6f s resident\n", end, seconds);
    }
    if (window.packets.peek() != EOF || window.packets.bad())
        throw std::runtime_error("Unexpected reference tail");
    if (device) {
        if (device->corrections != (pictures + gop - 1) / gop || device->payload_bytes != 2003838604ULL)
            throw std::runtime_error("Incomplete X5 device bitstreams");
        device->close();
        std::printf("{\"deviceSeconds\":%.6f,\"correctedIdrs\":%u,\"payloadBytes\":%llu}\n",
                    device_seconds, device->corrections, static_cast<unsigned long long>(device->payload_bytes));
    }
    continuous.close();
    std::printf("{\"continuous\":%u,\"seconds\":%.6f,\"restarts\":%u}\n", pictures, seconds, next / gop);
    if (std::fflush(stdout) || std::ferror(stdout)) throw std::runtime_error("Write results");
}
} // namespace

int main(int argc, char** argv) try {
    const bool stats = argc > 1 && !std::strcmp(argv[1], "--scan-blocks");
    const bool restarts = stats || (argc > 1 && !std::strcmp(argv[1], "--scan"));
    const bool device_output = argc > 1 && !std::strcmp(argv[1], "--device-output");
    const int offset = 1 + (restarts || device_output);
    if (argc < offset + 2)
        throw std::runtime_error("usage: verify_nvenc_restarts [--scan|--scan-blocks|--device-output] AVPACKETS NV12_FILE [...]");
    check(cuInit(0), "initialize CUDA");
    CUdevice device;
    check(cuDeviceGet(&device, 0), "choose GPU");
    CUcontext ctx;
    check(cuCtxCreate(&ctx, CU_CTX_SCHED_AUTO, device), "create context");
    verify(ctx, argv[offset], argv + offset + 1, restarts, stats, device_output);
    check(cuCtxDestroy(ctx), "destroy context");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "NVENC restart test: %s\n", error.what());
    return 1;
}
