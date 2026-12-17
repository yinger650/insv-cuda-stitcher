#include "hybrid_decode_ring.hpp"
#include <cuda.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
#ifdef X5_PLANAR_RING
// One upload stream per lens serializes the two chroma planes and their
// interleave, so all in-flight frames can share a single scratch buffer.
__global__ void interleave_chroma(const unsigned char* source, unsigned char* uv, size_t pitch) {
    using namespace hybrid;
    const unsigned x = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dimension / 2 || y >= dimension / 2) return;
    const auto* row = source + y * chroma_pitch + x;
    const unsigned u = *reinterpret_cast<const unsigned*>(row);
    const unsigned v = *reinterpret_cast<const unsigned*>(row + (v_offset - u_offset));
    *reinterpret_cast<uint2*>(uv + y * pitch + x * 2) =
        make_uint2(__byte_perm(u, v, 0x5140), __byte_perm(u, v, 0x7362));
}
#endif
[[noreturn]] void fail(const char* reason) {
    std::fprintf(stderr, "X5 hybrid upload: %s\n", reason);
    std::abort();
}

void check(CUresult status, const char* action) {
    if (status == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(status, &name);
    std::fprintf(stderr, "X5 hybrid upload: %s: %s\n", action, name ? name : "unknown CUDA error");
    std::abort();
}

template <typename T>
T field(const unsigned char* frame, std::size_t offset) {
    T value;
    std::memcpy(&value, frame + offset, sizeof(value));
    return value;
}

class Current {
public:
    explicit Current(CUcontext context) { check(cuCtxPushCurrent(context), "activate upload context"); }
    ~Current() {
        CUcontext old;
        check(cuCtxPopCurrent(&old), "restore calling context");
    }
};

using RecordFrame = void (*)(CUdeviceptr, CUstream);
using CloneFrame = void* (*)(const void*);
using FreeFrame = void (*)(void**);

using Clock = std::chrono::steady_clock;
std::uint64_t elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Stage {
    void* host = nullptr;
    void* frame = nullptr;
    CUevent done = nullptr;
    std::uint32_t sequence = 0;
};

class Upload {
public:
    Upload(const char* path, const unsigned char* frame, RecordFrame record, CloneFrame clone, FreeFrame release,
           bool pin_ring)
        : mapping_(path, false), record_(record), clone_(clone), release_(release) {
        check(cuPointerGetAttribute(&context_, CU_POINTER_ATTRIBUTE_CONTEXT, field<CUdeviceptr>(frame, 0)),
              "identify SDK decoder pool");
        if (!context_) fail("missing decoder CUDA context");
        const Current context(context_);
        check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "allocate CPU upload stream");
#ifdef X5_PLANAR_RING
        check(cuMemAlloc(&chroma_, hybrid::pixel_bytes - hybrid::u_offset), "allocate planar chroma");
#endif
        if (pin_ring) {
            const auto pin = cuMemHostRegister(mapping_.address(), sizeof(hybrid::Ring), CU_MEMHOSTREGISTER_PORTABLE);
            registered_ = pin == CUDA_SUCCESS;
            if (!registered_) {
                const char* name = nullptr;
                cuGetErrorName(pin, &name);
                std::fprintf(stderr, "X5 hybrid upload: shared ring registration returned %s\n",
                             name ? name : "unknown CUDA error");
            }
        }
        for (auto& stage : stages_) {
            if (!registered_) check(cuMemAllocHost(&stage.host, hybrid::pixel_bytes), "allocate pinned decoder staging");
            check(cuEventCreate(&stage.done, CU_EVENT_DISABLE_TIMING), "allocate upload event");
        }
    }

    void read(const unsigned char* frame, std::int64_t pts, int* properties) {
        using namespace hybrid;
        auto& state = mapping_.state();
        const auto begin = Clock::now();
        while (true) {
            const auto produced = load(state.produced);
            if (read_ < produced) break;
            if (load(state.status) != running) {
                if (read_ < load(state.produced)) continue;
                fail("CPU producer ended before the next scheduled frame");
            }
            if (Clock::now() - begin > std::chrono::seconds(30)) {
                fail("CPU producer stalled before the next scheduled frame");
            }
            wait(state.produced, produced);
        }
        ring_ns_ += elapsed_ns(begin);
        const auto& slot = mapping_.slot(read_);
        if (slot.pts != pts || field<int>(frame, 0x68) != dimension || field<int>(frame, 0x6c) != dimension ||
            field<int>(frame, 0x74) != 117) {
            fail("unexpected upload surface or source timestamp");
        }
        properties[0] = slot.flags;
        properties[1] = slot.picture;
        const Current context(context_);
        auto& stage = stages_[read_ % stages_.size()];
        const auto ready = Clock::now();
        retire(stage);
        wait_ns_ += elapsed_ns(ready);
        const void* source = slot.pixels;
        stage.sequence = read_++;
        if (!registered_) {
            const auto copying = Clock::now();
            std::memcpy(stage.host, source, pixel_bytes);
            copy_ns_ += elapsed_ns(copying);
            set(state.consumed, read_);
            source = stage.host;
        }
        stage.frame = clone_(frame);
        if (!stage.frame) fail("could not retain an in-flight decoder upload");
        for (unsigned plane = 0; plane < 2; ++plane) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_HOST;
            copy.srcHost = static_cast<const unsigned char*>(source) + (plane ? y_bytes : 0);
            copy.srcPitch = dimension;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = field<CUdeviceptr>(frame, plane * 8);
            copy.dstPitch = field<int>(frame, 0x40 + plane * 4);
            copy.WidthInBytes = dimension;
            copy.Height = plane ? dimension / 2 : dimension;
            if (!copy.dstDevice || copy.dstPitch < dimension) fail("invalid AVFrame CUDA planes");
#ifdef X5_PLANAR_RING
            if (plane) {
                if ((copy.dstDevice | copy.dstPitch) & 7) fail("unaligned interleaved chroma surface");
                check(cuMemcpyHtoDAsync(chroma_, static_cast<const unsigned char*>(source) + u_offset,
                                        pixel_bytes - u_offset, stream_), "upload planar chroma");
                const dim3 block(128, 2);
                const dim3 grid((dimension / 8 + block.x - 1) / block.x, dimension / 2 / block.y);
                interleave_chroma<<<grid, block, 0, stream_>>>(
                    reinterpret_cast<const unsigned char*>(chroma_),
                    reinterpret_cast<unsigned char*>(copy.dstDevice), copy.dstPitch);
                if (cudaGetLastError() != cudaSuccess) fail("interleave planar chroma");
                continue;
            }
#endif
            check(cuMemcpy2DAsync(&copy, stream_), "upload CPU NV12 plane");
        }
        record_(field<CUdeviceptr>(frame, 0), stream_);
        const auto waiting = Clock::now();
        check(cuEventRecord(stage.done, stream_), "publish pinned buffer completion");
        wait_ns_ += elapsed_ns(waiting);
    }

    ~Upload() {
        const Current context(context_);
        for (unsigned i = 0; i < stages_.size(); ++i) retire(stages_[(read_ + i) % stages_.size()]);
        for (auto& stage : stages_) {
            if (stage.done) check(cuEventDestroy(stage.done), "release upload event");
            if (stage.host) check(cuMemFreeHost(stage.host), "release pinned decoder staging");
        }
        if (registered_) check(cuMemHostUnregister(mapping_.address()), "release pinned shared decoder ring");
#ifdef X5_PLANAR_RING
        check(cuMemFree(chroma_), "release planar chroma");
#endif
        check(cuStreamDestroy(stream_), "release upload stream");
    }

    void metrics(std::uint64_t* output) const {
        output[0] = read_;
        output[1] = ring_ns_;
        output[2] = copy_ns_;
        output[3] = wait_ns_;
        output[4] = registered_;
    }

private:
    void retire(Stage& stage) {
        if (!stage.frame) return;
        check(cuEventSynchronize(stage.done), "wait before reusing pinned upload storage");
        release_(&stage.frame);
        if (registered_) {
            auto& consumed = mapping_.state().consumed;
            if (hybrid::load(consumed) != stage.sequence) fail("shared slots were retired out of order");
            hybrid::set(consumed, stage.sequence + 1);
        }
    }

    hybrid::Mapping mapping_;
    RecordFrame record_;
    CloneFrame clone_;
    FreeFrame release_;
    bool registered_ = false;
    CUcontext context_ = nullptr;
    CUstream stream_ = nullptr;
#ifdef X5_PLANAR_RING
    CUdeviceptr chroma_ = 0;
#endif
    std::array<Stage, 4> stages_{};
    std::uint32_t read_ = 0;
    std::uint64_t ring_ns_ = 0;
    std::uint64_t copy_ns_ = 0;
    std::uint64_t wait_ns_ = 0;
};
}  // namespace

extern "C" Upload* x5_hybrid_upload_open(const char* path, const unsigned char* frame, RecordFrame record,
                                        CloneFrame clone, FreeFrame release, unsigned pin_ring) {
    try {
        return new Upload(path, frame, record, clone, release, pin_ring != 0);
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

extern "C" void x5_hybrid_upload_read(Upload* upload, const unsigned char* frame, std::int64_t pts, int* properties) {
    try {
        upload->read(frame, pts, properties);
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

extern "C" void x5_hybrid_upload_close(Upload* upload) {
    delete upload;
}

extern "C" void x5_hybrid_upload_metrics(const Upload* upload, std::uint64_t* output) {
    upload->metrics(output);
}
