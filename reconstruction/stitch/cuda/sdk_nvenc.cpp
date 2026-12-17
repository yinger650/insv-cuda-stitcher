// Replace only the X5 H.264 video submissions. The SDK still supplies the
// stream descriptor, audio, clock and muxer. FFmpeg ABI: MediaSDK 3.1.5 Linux x86-64.
#include "x5_nvenc.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

namespace {
using namespace x5_nvenc;
using Codec = int (*)(void*, void*);
struct Functions {
    Codec send, receive;
    void* (*clone)(const void*);
    void (*release)(void**);
    void (*unref)(void*);
    int (*allocate)(void*, int);
} ff;
static_assert(sizeof(Functions) == 6 * sizeof(void*));
constexpr int again = -11, eof = -541478725;
std::mutex mutex;
void* video{};
CUcontext context{};
std::unique_ptr<Encoder> encoder;
std::array<void*, depth> frames{};
uint64_t report[5]{};
using ReadyEvent = CUevent (*)(const unsigned char*);
ReadyEvent ready_event{};
unsigned input_waits{};
NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_HIGH_QUALITY;
template <typename T> T field(void* frame, unsigned pos) {
    T value;
    std::memcpy(&value, static_cast<unsigned char*>(frame) + pos, sizeof(value));
    return value;
}
template <typename T> void put(void* packet, unsigned pos, T value) {
    std::memcpy(static_cast<unsigned char*>(packet) + pos, &value, sizeof(value));
}
[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "X5 CUDA encoder: %s\n", message);
    std::abort();
}

struct Current {
    Current() { check(cuCtxPushCurrent(context), "activate encoder context"); }
    ~Current() {
        CUcontext old;
        if (cuCtxPopCurrent(&old) != CUDA_SUCCESS || old != context) fail("release encoder context");
    }
};
} // namespace

extern "C" void x5_nvenc_setup(const Functions* table) { ff = *table; }

extern "C" int x5_nvenc_set_tuning(const char* name) {
    std::lock_guard lock(mutex);
    if (!name || video) return 0;
    try {
        tuning = tuning_mode(name);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}

extern "C" const char* x5_nvenc_tuning() {
    std::lock_guard lock(mutex);
    return report[4] ? tuning_name(tuning) : nullptr;
}

extern "C" void x5_nvenc_events(ReadyEvent callback) {
    if (!callback || ready_event || video) fail("invalid NVENC event setup");
    ready_event = callback;
}

extern "C" unsigned x5_nvenc_waits() {
    std::lock_guard lock(mutex);
    return input_waits;
}

extern "C" int x5_nvenc_send(void* codec, void* frame) try {
    if (field<int>(codec, 12) != 0 || field<int>(codec, 24) != 27) return ff.send(codec, frame);
    std::lock_guard lock(mutex);
    if (video && codec != video) fail("unexpected second H.264 encoder");
    if (!frame) {
        if (video && (!encoder || encoder->flushed)) return eof;
        if (!encoder || encoder->submitted != frame_count + 1) fail("early flush");
        Current active;
        encoder->flush();
        return 0;
    }
    if (video && !encoder) fail("submission after drain");
    const CUdeviceptr y = field<CUdeviceptr>(frame, 0);
    if (!y || field<unsigned>(frame, 0x74) != 117 || field<unsigned>(frame, 0x68) != width ||
        field<unsigned>(frame, 0x6c) != height || field<unsigned>(frame, 0x40) != pitch ||
        field<unsigned>(frame, 0x44) != pitch || field<CUdeviceptr>(frame, 8) != y + pitch * height)
        fail("expected contiguous rendered CUDA NV12");
    if (!video) {
        video = codec;
        check(cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, y), "identify render context");
    }
    Current active;
    if (!encoder) {
        encoder = std::make_unique<Encoder>();
        encoder->tuning = tuning;
        encoder->open(context);
        if (encoder->tuning != tuning) fail("unexpected NVENC tuning mode");
        if (ready_event) encoder->use_io_streams();
    }
    const auto index = encoder->submitted;
    if (index > frame_count || field<uint64_t>(frame, 0x88) != index * 1001ULL) fail("render PTS changed");
    auto& ref = frames[index % depth];
    if (ref || !(ref = ff.clone(frame))) fail("retain rendered NV12");
    if (ready_event) {
        encoder->wait_input(ready_event(static_cast<const unsigned char*>(frame)));
        ++input_waits;
    }
    encoder->submit(y);
    return 0;
} catch (const std::exception& error) {
    fail(error.what());
}

extern "C" int x5_nvenc_receive(void* codec, void* packet) try {
    if (field<int>(codec, 12) != 0 || field<int>(codec, 24) != 27) return ff.receive(codec, packet);
    std::lock_guard lock(mutex);
    ff.unref(packet);
    if (!video) return again;
    if (codec != video) fail("unexpected H.264 packet source");
    if (!encoder) return eof;
    if (!encoder->flushed && encoder->submitted - encoder->received < depth) return again;
    Current active;
    encoder->receive([packet](const void* data, uint32_t size, unsigned index) {
        if (ff.allocate(packet, size) < 0) fail("allocate H.264 output");
        std::memcpy(field<void*>(packet, 0x18), data, size);
        put(packet, 8, index * 1001LL);
        put(packet, 16, index * 1001LL);
        put(packet, 0x28, int(index % 60 == 0));
    });
    // Return the AVFrame after NVENC has released the corresponding mapping.
    ff.release(&frames[(encoder->received - 1) % depth]);
    if (encoder->flushed && encoder->submitted == encoder->received) {
        for (auto* f : frames)
            if (f) fail("live frame after flush");
        report[0] = encoder->submitted;
        report[1] = encoder->received;
        report[2] = encoder->total;
        report[3] = encoder->inputs.size();
        encoder->close();
        encoder.reset();
        report[4] = 1;
    }
    return 0;
} catch (const std::exception& error) {
    fail(error.what());
}

extern "C" void x5_nvenc_counts(void* data) {
    std::lock_guard lock(mutex);
    std::memcpy(data, report, sizeof(report));
}
