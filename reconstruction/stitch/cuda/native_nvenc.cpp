// Feed archived X5 CUDA stitch outputs through one continuous NVENC session.
#include "x5_nvenc.hpp"
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>

namespace {
using namespace x5_nvenc;
using Clock = std::chrono::steady_clock;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

constexpr unsigned ahead = 6;
struct Upload {
    CUdeviceptr address{};
    void* host{};
    CUevent ready{};
};

// The loader publishes a slot after enqueueing both the DMA and its
// completion event. Release the slot only after draining the encoded packet.
struct Pipeline {
    std::array<Upload, depth + ahead> slots{};
    CUstream stream{};
    unsigned input_waits = 0;
    std::unique_ptr<Encoder> encoder = std::make_unique<Encoder>();
    void open(CUcontext ctx, bool device_wait, NV_ENC_TUNING_INFO tuning) {
        encoder->tuning = tuning;
        encoder->open(ctx);
        if (device_wait) encoder->use_io_streams();
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "upload stream");
        for (auto& s : slots) {
            check(cuMemAllocHost(&s.host, bytes), "allocate pinned NV12");
            check(cuEventCreate(&s.ready, CU_EVENT_DISABLE_TIMING), "allocate upload event");
            check(cuMemAlloc(&s.address, pitch * rows), "allocate CUDA NV12");
        }
    }
    void upload(unsigned index, FILE* input) {
        auto& s = slots[index % slots.size()];
        if (input) {
            if (std::fread(s.host, 1, bytes, input) != bytes) throw std::runtime_error("Short NV12 frame");
        } else {
            std::memcpy(s.host, slots[(index - 1) % slots.size()].host, bytes);
        }
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = s.host;
        copy.srcPitch = width;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = s.address;
        copy.dstPitch = pitch;
        copy.WidthInBytes = width;
        copy.Height = rows;
#ifdef X5_NVENC_DELAY_PROBE
        // Force the encoder to encounter unfinished inputs, including after
        // ring wrap. Both the sentinel and the final upload use this stream.
        if (index % 37 == 0) {
            check(cuMemsetD8Async(s.address, 0xee, pitch * rows, stream), "set sentinel pixels");
            check(cuLaunchHostFunc(stream, [](void*) {
                std::this_thread::sleep_for(std::chrono::milliseconds(110));
            }, nullptr), "delay NV12 upload");
        }
#endif
        check(cuMemcpy2DAsync(&copy, stream), "upload NV12");
        check(cuEventRecord(s.ready, stream), "record NV12 ready");
    }

    void submit(unsigned index) {
        auto& s = slots[index % slots.size()];
#ifdef X5_NVENC_DELAY_PROBE
        if (index % 37 == 0 && cuEventQuery(s.ready) != CUDA_ERROR_NOT_READY)
            throw std::runtime_error("Probe did not encounter the delayed frame");
#endif
        if (encoder->input_stream) {
            encoder->wait_input(s.ready);
            ++input_waits;
        } else {
            check(cuEventSynchronize(s.ready), "wait for NV12");
        }
        encoder->submit(s.address);
    }
    void receive(FILE* file) {
        encoder->receive([file](const void* packet, uint32_t size, unsigned) {
            if (std::fwrite(&size, sizeof size, 1, file) != 1 || std::fwrite(packet, 1, size, file) != size)
                throw std::runtime_error("Write H.264 packet");
        });
    }
    ~Pipeline() {
        if (stream) cuStreamSynchronize(stream);
        encoder.reset();
        for (auto& s : slots) {
            if (s.ready) cuEventDestroy(s.ready);
            if (s.address) cuMemFree(s.address);
            if (s.host) cuMemFreeHost(s.host);
        }
        if (stream) cuStreamDestroy(stream);
    }
};
} // namespace

int main(int argc, char** argv) try {
    bool device_wait = false;
    auto tuning = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    while (argc > 1 && std::strncmp(argv[1], "--", 2) == 0) {
        if (std::strcmp(argv[1], "--nvenc-events") == 0) device_wait = true;
        else if (std::strcmp(argv[1], "--nvenc-tuning") == 0 && argc > 2) {
            tuning = tuning_mode(argv[2]);
            ++argv; --argc;
        } else throw std::runtime_error("Unknown or incomplete NVENC option");
        ++argv; --argc;
    }
    if (argc < 4) throw std::runtime_error(
        "usage: native [--nvenc-events] [--nvenc-tuning hq|ll|ull] OUTPUT_DIR COUNT NV12_FILE [...]");
    unsigned count = 0;
    const auto end = argv[2] + std::strlen(argv[2]);
    auto parsed = std::from_chars(argv[2], end, count);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::runtime_error("Expected an unsigned frame count");
    if (!count || count > frame_count) throw std::runtime_error("Bad frame count");
    const bool duplicate = count == frame_count;
    if (!std::filesystem::create_directory(argv[1])) throw std::runtime_error("Output already exists");
    std::filesystem::path dir = argv[1];
    check(cuInit(0), "initialize CUDA");
    CUdevice device;
    check(cuDeviceGet(&device, 0), "choose CUDA device");
    CUcontext ctx;
    check(cuCtxCreate(&ctx, CU_CTX_SCHED_AUTO, device), "create CUDA context");
    {
        Pipeline enc;
        enc.open(ctx, device_wait, tuning);
        File file(std::fopen((dir / "avpackets.bin").c_str(), "wb"), std::fclose);
        File in(nullptr, std::fclose);
        if (!file) throw std::runtime_error("Cannot create packet file");
        int next = 3;
        unsigned left = 0;
        unsigned received = 0;
        const auto start = Clock::now();
        const unsigned pictures = count + duplicate;
        std::condition_variable changed;
        std::mutex mutex;
        unsigned ready = 0, released = 0;
        std::exception_ptr error;
        bool stop = false;
        std::thread loader([&] {
            try {
                check(cuCtxSetCurrent(ctx), "activate upload context");
                for (unsigned i = 0; i < pictures; ++i) {
                    {
                        std::unique_lock lock(mutex);
                        changed.wait(lock, [&] { return stop || i < released + enc.slots.size(); });
                        if (stop) break;
                    }
                    if (i < count) {
                        if (!left) {
                            if (next >= argc) throw std::runtime_error("Ran out of NV12 files");
                            auto size = std::filesystem::file_size(argv[next]);
                            if (!size || size % bytes || size / bytes > frame_count)
                                throw std::runtime_error("Bad NV12 size");
                            left = size / bytes;
                            in.reset(std::fopen(argv[next++], "rb"));
                            if (!in) throw std::runtime_error("Cannot open NV12 file");
                        }
                        enc.upload(i, in.get());
                        --left;
                    } else
                        enc.upload(i, nullptr);
                    std::lock_guard lock(mutex);
                    ++ready;
                    changed.notify_all();
                }
                check(cuCtxSetCurrent(nullptr), "release upload context");
            } catch (...) {
                std::lock_guard lock(mutex);
                error = std::current_exception();
                changed.notify_all();
            }
        });
        try {
            for (unsigned i = 0; i < pictures; ++i) {
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&] { return error || i < ready; });
                    if (error) std::rethrow_exception(error);
                }
                enc.submit(i);
                if (i + 1 >= depth) {
                    enc.receive(file.get());
                    ++received;
                    std::lock_guard lock(mutex);
                    ++released;
                    changed.notify_all();
                }
            }
        } catch (...) {
            {
                std::lock_guard lock(mutex);
                stop = true;
                changed.notify_all();
            }
            loader.join();
            throw;
        }
        loader.join();
        if (error) std::rethrow_exception(error);
        enc.encoder->flush();
        while (received < pictures) {
            enc.receive(file.get());
            ++received;
        }
        if (std::fclose(file.release())) throw std::runtime_error("Close packet file");
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        enc.encoder->close();
        File report(std::fopen((dir / "encoder-timing.json").c_str(), "w"), std::fclose);
        if (!report) throw std::runtime_error("Cannot create timing file");
        int written = std::fprintf(
            report.get(), "{\"packets\":%u,\"encodedPackets\":%u,\"totalBytes\":%llu,"
                          "\"seconds\":%.6f,\"inputWaits\":%u,\"tuning\":\"%s\"}\n", received,
            received, static_cast<unsigned long long>(enc.encoder->total), seconds, enc.input_waits,
            tuning_name(enc.encoder->tuning));
        if (std::fclose(report.release()) || written < 0) throw std::runtime_error("Write timing file");
        std::printf("Encoded %u frames in %.3f s\n", received, seconds);
    }
    check(cuCtxDestroy(ctx), "release CUDA context");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "X5 encoder: %s\n", error.what());
    return 1;
}
