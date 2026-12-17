#include <cuda.h>

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int width = 1920, height = 960;
constexpr size_t y_bytes = size_t(width) * height;
constexpr size_t frame_bytes = y_bytes * 3 / 2;

[[noreturn]] void fail(const char* operation, const char* reason) {
    std::fprintf(stderr, "X5 NV12 upload: %s (%s)\n", operation, reason);
    std::abort();
}

void check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(status, &name);
    fail(operation, name ? name : "unknown CUDA error");
}

template <typename T>
T field(const void* frame, size_t offset) {
    T value;
    std::memcpy(&value, static_cast<const unsigned char*>(frame) + offset, sizeof(value));
    return value;
}

// Verified Linux x86-64 AVFrame and AVBufferRef layouts in MediaSDK 3.1.5.
const void* surface_pool(const void* frame) {
    const auto* reference = field<const void*>(frame, 0x188);
    return reference ? field<const void*>(reference, 8) : nullptr;
}

class CurrentContext {
public:
    explicit CurrentContext(CUcontext context) { check(cuCtxPushCurrent(context), "push encoder CUDA context"); }
    ~CurrentContext() {
        CUcontext restored;
        check(cuCtxPopCurrent(&restored), "pop encoder CUDA context");
    }
};

struct Slot {
    void* host = nullptr;
    CUevent uploaded = nullptr;
    bool ready = false;
};

class ResidentCopy {
public:
    explicit ResidentCopy(const void* frame) : pool_(surface_pool(frame)) {
        if (!pool_) fail("configure resident copy", "missing SDK encoder pool");
        check(cuPointerGetAttribute(&context_, CU_POINTER_ATTRIBUTE_CONTEXT, field<CUdeviceptr>(frame, 0)),
              "get resident copy context");
        const CurrentContext current(context_);
        check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create resident copy stream");
    }

    ~ResidentCopy() {
        const CurrentContext current(context_);
        check(cuStreamDestroy(stream_), "destroy resident copy stream");
    }

    void copy(const void* source, const void* target) {
        if (surface_pool(source) != pool_ || surface_pool(target) != pool_ ||
                field<std::int64_t>(source, 0x88) != field<std::int64_t>(target, 0x88)) {
            fail("copy resident NV12 frame", "encoder pool or frame timestamp changed");
        }
        const CurrentContext current(context_);
        for (unsigned plane = 0; plane < 2; ++plane) {
            CUDA_MEMCPY2D region{};
            region.srcMemoryType = region.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            region.srcDevice = field<CUdeviceptr>(source, plane * sizeof(CUdeviceptr));
            region.dstDevice = field<CUdeviceptr>(target, plane * sizeof(CUdeviceptr));
            region.srcPitch = field<int>(source, 0x40 + plane * sizeof(int));
            region.dstPitch = field<int>(target, 0x40 + plane * sizeof(int));
            if (!region.srcDevice || !region.dstDevice || region.srcPitch < width || region.dstPitch < width) {
                fail("copy resident NV12 plane", "missing storage or invalid pitch");
            }
            region.WidthInBytes = width;
            region.Height = plane ? height / 2 : height;
            check(cuMemcpy2DAsync(&region, stream_), "queue resident NV12 plane copy");
        }
        check(cuStreamSynchronize(stream_), "wait for the pooled encoder input");
    }

private:
    const void* pool_;
    CUcontext context_ = nullptr;
    CUstream stream_ = nullptr;
};

class UploadPipeline {
public:
    UploadPipeline(const void* frame, const char* const* paths, const unsigned* counts, unsigned parts, unsigned depth)
        : slots_(depth), pool_(surface_pool(frame)) {
        if (!pool_ || !parts || depth < 2 || depth > 32) fail("configure pipeline", "invalid surface pool or queue");
        for (unsigned part = 0; part < parts; ++part) {
            if (!counts[part]) fail("configure pipeline", "empty NV12 archive part");
            paths_.emplace_back(paths[part]);
            counts_.push_back(counts[part]);
            frame_count_ += counts[part];
        }
        check(cuPointerGetAttribute(&context_, CU_POINTER_ATTRIBUTE_CONTEXT, field<CUdeviceptr>(frame, 0)),
              "get encoder surface context");
        if (!context_) fail("configure pipeline", "encoder surface has no CUDA context");
        const CurrentContext current(context_);
        check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create NV12 upload stream");
        for (auto& slot : slots_) {
            check(cuMemAllocHost(&slot.host, frame_bytes), "allocate pinned NV12 frame");
            check(cuEventCreate(&slot.uploaded, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC), "create upload event");
        }
        reader_ = std::thread([this] { read_inputs(); });
    }

    ~UploadPipeline() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        reader_.join();
        const CurrentContext current(context_);
        check(cuStreamSynchronize(stream_), "finish pending NV12 uploads");
        for (const auto& slot : slots_) {
            check(cuEventDestroy(slot.uploaded), "destroy upload event");
            check(cuMemFreeHost(slot.host), "free pinned frame");
        }
        check(cuStreamDestroy(stream_), "destroy upload stream");
    }

    void schedule(const void* frame, unsigned ordinal) {
        if (ordinal != scheduled_ || ordinal > frame_count_ || ordinal - consumed_ >= slots_.size() ||
            surface_pool(frame) != pool_ || field<int>(frame, 0x68) != width || field<int>(frame, 0x6c) != height ||
            field<int>(frame, 0x74) != 0x75 || field<std::int64_t>(frame, 0x88) != std::int64_t(ordinal) * 1001) {
            fail("schedule upload", "unexpected encoder frame or order");
        }
        auto& slot = slots_[ordinal % slots_.size()];
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [&slot] { return slot.ready; });
        }
        const CurrentContext current(context_);
        copy_plane(frame, 0, slot.host, height);
        copy_plane(frame, 1, static_cast<const unsigned char*>(slot.host) + y_bytes, height / 2);
        check(cuEventRecord(slot.uploaded, stream_), "publish NV12 upload");
        ++scheduled_;
    }

    void wait(unsigned ordinal) {
        if (ordinal != consumed_ || ordinal >= scheduled_) fail("wait for upload", "unexpected encoder frame order");
        auto& slot = slots_[ordinal % slots_.size()];
        check(cuEventSynchronize(slot.uploaded), "wait for encoder input");
        {
            std::lock_guard<std::mutex> lock(mutex_);
            slot.ready = false;
        }
        ++consumed_;
        changed_.notify_all();
    }

private:
    void read_inputs() {
        std::unique_ptr<FILE, decltype(&std::fclose)> input(nullptr, &std::fclose);
        size_t part = 0;
        unsigned left = 0;
        for (unsigned ordinal = 0; ordinal <= frame_count_; ++ordinal) {
            auto& slot = slots_[ordinal % slots_.size()];
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [this, &slot] { return stopping_ || !slot.ready; });
                if (stopping_) return;
            }
            if (ordinal == frame_count_) {
                // The original exporter encodes a repeated final frame at the next PTS.
                const auto& previous = slots_[(ordinal - 1) % slots_.size()];
                std::memcpy(slot.host, previous.host, frame_bytes);
            } else {
                if (!left) {
                    input.reset(std::fopen(paths_[part].c_str(), "rb"));
                    if (!input) fail("open NV12 shard", paths_[part].c_str());
                    left = counts_[part++];
                }
                --left;
                if (std::fread(slot.host, 1, frame_bytes, input.get()) != frame_bytes) {
                    fail("read NV12 frame", "truncated archive or I/O error");
                }
                if (!left && (std::fgetc(input.get()) != EOF || std::ferror(input.get()))) {
                    fail("finish NV12 shard", "unexpected trailing data or I/O error");
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                slot.ready = true;
            }
            changed_.notify_all();
        }
    }

    void copy_plane(const void* frame, unsigned plane, const void* source, size_t rows) {
        const auto destination = field<CUdeviceptr>(frame, plane * sizeof(CUdeviceptr));
        const auto pitch = field<int>(frame, 0x40 + plane * sizeof(int));
        if (!destination || pitch < width) fail("validate NV12 plane", "missing storage or invalid pitch");
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = source;
        copy.srcPitch = width;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = destination;
        copy.dstPitch = pitch;
        copy.WidthInBytes = width;
        copy.Height = rows;
        check(cuMemcpy2DAsync(&copy, stream_), "queue pinned NV12 plane");
    }

    std::vector<Slot> slots_;
    const void* pool_;
    std::vector<std::string> paths_;
    std::vector<unsigned> counts_;
    unsigned frame_count_ = 0, scheduled_ = 0, consumed_ = 0;
    CUcontext context_ = nullptr;
    CUstream stream_ = nullptr;
    std::thread reader_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopping_ = false;
};

}  // namespace

extern "C" ResidentCopy* x5_nv12_resident_copy_open(const void* frame) {
    return new ResidentCopy(frame);
}

extern "C" void x5_nv12_resident_copy_frame(ResidentCopy* copier, const void* source, const void* target) {
    copier->copy(source, target);
}

extern "C" void x5_nv12_resident_copy_close(ResidentCopy* copier) {
    delete copier;
}

extern "C" UploadPipeline* x5_nv12_upload_open(const void* frame, const char* const* paths,
                                                const unsigned* counts, unsigned parts, unsigned depth) {
    return new UploadPipeline(frame, paths, counts, parts, depth);
}

extern "C" void x5_nv12_upload_schedule(UploadPipeline* pipeline, const void* frame, unsigned ordinal) {
    pipeline->schedule(frame, ordinal);
}

extern "C" void x5_nv12_upload_wait(UploadPipeline* pipeline, unsigned ordinal) {
    pipeline->wait(ordinal);
}

extern "C" void x5_nv12_upload_close(UploadPipeline* pipeline) {
    delete pipeline;
}
