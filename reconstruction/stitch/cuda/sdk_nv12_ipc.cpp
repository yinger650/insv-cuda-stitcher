#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <sys/ioctl.h>
#include <thread>
#include <vector>
#include "x5_output.hpp"

namespace {
using x5::output::width;
using x5::output::height;
constexpr size_t luma_bytes = size_t(width) * height;
constexpr size_t frame_bytes = luma_bytes * 3 / 2;
constexpr unsigned slots = 4;
constexpr size_t alignment = 2 * 1024 * 1024;
constexpr size_t allocation_bytes = (slots * frame_bytes + alignment - 1) / alignment * alignment;
constexpr unsigned default_shared_slots = 32;
constexpr unsigned max_shared_slots = 1024;
constexpr int shared_pitch = x5::output::pitch;
constexpr size_t shared_frame_bytes = size_t(shared_pitch) * height * 3 / 2;

bool valid_shared_depth(unsigned depth) {
    return depth >= default_shared_slots && depth <= max_shared_slots;
}

[[noreturn]] void fail(const char* action, const char* reason) {
    std::fprintf(stderr, "X5 NV12 CUDA IPC: %s (%s)\n", action, reason);
    std::abort();
}

void check(CUresult status, const char* action) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorName(status, &message);
    fail(action, message ? message : "unknown CUDA error");
}

template <typename T>
T field(const void* frame, size_t offset) {
    T value;
    std::memcpy(&value, static_cast<const unsigned char*>(frame) + offset, sizeof(value));
    return value;
}

template <typename T>
void store_field(void* frame, size_t offset, T value) {
    std::memcpy(static_cast<unsigned char*>(frame) + offset, &value, sizeof(value));
}

CUcontext frame_context(const void* frame) {
    for (unsigned plane = 0; plane < 2; ++plane) {
        if (!field<CUdeviceptr>(frame, plane * sizeof(CUdeviceptr)) ||
            field<int>(frame, 0x40 + plane * sizeof(int)) < width) {
            fail("verify AVFrame", "missing CUDA planes or invalid pitch");
        }
    }
    if (field<int>(frame, 0x68) != width || field<int>(frame, 0x6c) != height || field<int>(frame, 0x74) != 117) {
        fail("verify AVFrame", "expected SDK CUDA NV12 output");
    }
    CUcontext context;
    check(cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, field<CUdeviceptr>(frame, 0)),
          "identify AVFrame context");
    return context;
}

class CurrentContext {
public:
    explicit CurrentContext(CUcontext context) { check(cuCtxPushCurrent(context), "activate CUDA context"); }
    ~CurrentContext() {
        CUcontext old;
        check(cuCtxPopCurrent(&old), "restore previous CUDA context");
    }
};

FILE* open_pipe(const std::string& path, const char* mode) {
    FILE* pipe = std::fopen(path.c_str(), mode);
    if (!pipe) fail("open control FIFO", path.c_str());
    return pipe;
}

template <typename T>
T read_message(FILE* pipe) {
    T message;
    if (std::fread(&message, sizeof(message), 1, pipe) != 1) fail("read control message", "unexpected end or I/O failure");
    return message;
}

template <typename T>
void send_message(FILE* pipe, const T& message) {
    if (std::fwrite(&message, sizeof(message), 1, pipe) != 1 || std::fflush(pipe)) {
        fail("write control message", "I/O failure");
    }
}

struct Header {
    CUipcMemHandle memory;
    unsigned count;
};

struct SharedCapacity {
    unsigned count;
    unsigned slots;
};

void copy_frame(CUdeviceptr packed, const void* frame, bool publish, CUstream stream, int packed_pitch = width) {
    for (unsigned plane = 0; plane < 2; ++plane) {
        const auto address = field<CUdeviceptr>(frame, plane * sizeof(CUdeviceptr));
        const auto pitch = field<int>(frame, 0x40 + plane * sizeof(int));
        const auto storage = packed + (plane == 0 ? 0 : size_t(packed_pitch) * height);
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = publish ? address : storage;
        copy.dstDevice = publish ? storage : address;
        copy.srcPitch = publish ? pitch : packed_pitch;
        copy.dstPitch = publish ? packed_pitch : pitch;
        copy.WidthInBytes = width;
        copy.Height = plane == 0 ? height : height / 2;
        check(cuMemcpy2DAsync(&copy, stream), "copy device NV12 plane");
    }
}

void copy_validation_pixels(void* host, const void* frame, CUstream stream) {
    for (unsigned plane = 0; plane < 2; ++plane) {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = field<CUdeviceptr>(frame, plane * sizeof(CUdeviceptr));
        copy.srcPitch = field<int>(frame, 0x40 + plane * sizeof(int));
        copy.dstMemoryType = CU_MEMORYTYPE_HOST;
        copy.dstHost = static_cast<unsigned char*>(host) + (plane == 0 ? 0 : luma_bytes);
        copy.dstPitch = width;
        copy.WidthInBytes = width;
        copy.Height = plane == 0 ? height : height / 2;
        check(cuMemcpy2DAsync(&copy, stream), "read back NV12 for validation");
    }
}

class Sender {
public:
    Sender(const char* path, unsigned count, const void* frame, bool shared = false)
        : Sender(path, count, frame_context(frame), shared, false) {}

    Sender(const char* path, unsigned count, CUcontext context, bool shared, bool rendered,
           bool render_readback = false)
        : context_(context), count_(count), depth_(shared ? default_shared_slots : slots),
          shared_(shared), rendered_(rendered), render_readback_(render_readback), data_(open_pipe(path, "wb")) {
        Header header{};
        header.count = count;
        if (shared_) {
            ack_ = open_pipe(std::string(path) + ".ack", "rb");
            header = read_message<Header>(ack_);
            // The original header carries a nonzero frame count and implies 32 slots.
            const auto capacity = header.count ? SharedCapacity{header.count, default_shared_slots}
                                               : read_message<SharedCapacity>(ack_);
            if (capacity.count != count || !valid_shared_depth(capacity.slots)) {
                fail("import encoder IPC ring", "unexpected frame count or depth");
            }
            depth_ = capacity.slots;
        }
        {
            const CurrentContext current(context_);
            if (!render_readback_) {
                check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create producer copy stream");
            }
            if (shared_) {
                check(cuIpcOpenMemHandle(&buffer_, header.memory, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
                      "import encoder IPC ring");
                if (!render_readback_) {
                    check(cuMemAllocHost(&validation_, frame_bytes), "allocate pinned NV12 validation buffer");
                }
            } else {
                check(cuMemAlloc(&buffer_, allocation_bytes), "allocate IPC NV12 ring");
                check(cuIpcGetMemHandle(&header.memory, buffer_), "export IPC NV12 ring");
            }
        }
        if (!shared_) {
            send_message(data_, header);
            ack_ = open_pipe(std::string(path) + ".ack", "rb");
        }
    }

    unsigned char* reserve(unsigned ordinal) {
        if (!rendered_ || ordinal != reserved_ || ordinal >= count_) {
            fail("reserve rendered IPC slot", "unexpected render order");
        }
        if (ordinal - released_ == depth_) wait_release();
        ++reserved_;
        return reinterpret_cast<unsigned char*>(shared_slot(ordinal));
    }

    const void* send(unsigned ordinal, const void* frame, const void* render_readback = nullptr) {
        if (ordinal != sent_ || ordinal >= count_) fail("publish NV12 frame", "unexpected source order");
        if (render_readback_ != (render_readback != nullptr)) {
            fail("publish NV12 frame", "unexpected render readback");
        }
        if (rendered_) {
            const auto address = shared_slot(ordinal);
            if (field<CUdeviceptr>(frame, 0) != address ||
                field<CUdeviceptr>(frame, sizeof(CUdeviceptr)) != address + size_t(shared_pitch) * height ||
                field<int>(frame, 0x40) != shared_pitch || field<int>(frame, 0x44) != shared_pitch) {
                fail("publish rendered IPC frame", "AVFrame does not reference the reserved slot");
            }
        } else {
            if (frame_context(frame) != context_) fail("publish NV12 frame", "unexpected CUDA context");
            if (sent_ - released_ == depth_) wait_release();
        }
        if (!render_readback) {
            const CurrentContext current(context_);
            if (!rendered_) {
                const auto stride = shared_ ? shared_frame_bytes : frame_bytes;
                copy_frame(buffer_ + (ordinal % depth_) * stride, frame, true, stream_, shared_ ? shared_pitch : width);
            }
            if (validation_) copy_validation_pixels(validation_, frame, stream_);
            check(cuStreamSynchronize(stream_), "finish publishing NV12");
        }
        send_message(data_, ordinal);
        ++sent_;
        return render_readback ? render_readback : validation_;
    }

    ~Sender() {
        if (sent_ != count_) fail("finish NV12 producer", "incomplete source frame range");
        if (!shared_) {
            while (released_ < sent_) wait_release();
            if (read_message<unsigned>(ack_) != count_) fail("finish NV12 producer", "reader still owns IPC memory");
        }
        const CurrentContext current(context_);
        if (stream_) check(cuStreamDestroy(stream_), "destroy producer copy stream");
        if (shared_) {
            check(cuIpcCloseMemHandle(buffer_), "release imported encoder IPC ring");
            if (validation_) check(cuMemFreeHost(validation_), "free pinned NV12 validation buffer");
        } else {
            check(cuMemFree(buffer_), "free IPC NV12 ring");
        }
        std::fclose(data_);
        std::fclose(ack_);
    }

private:
    CUdeviceptr shared_slot(unsigned ordinal) const {
        return buffer_ + (ordinal % depth_) * shared_frame_bytes;
    }

    void wait_release() {
        if (read_message<unsigned>(ack_) != released_) fail("reuse IPC slot", "unexpected reader acknowledgment");
        ++released_;
    }
    CUcontext context_;
    unsigned count_, sent_ = 0, released_ = 0, reserved_ = 0;
    unsigned depth_;
    bool shared_, rendered_, render_readback_;
    FILE* data_;
    FILE* ack_;
    CUstream stream_ = nullptr;
    CUdeviceptr buffer_;
    void* validation_ = nullptr;
};

class RenderSender {
public:
    RenderSender(const char* path, unsigned count, bool readback = false)
        : path_(path), count_(count), readback_(readback) {}

    unsigned char* reserve(unsigned ordinal) {
        auto* sender = sender_.load(std::memory_order_relaxed);
        if (!sender) {
            CUcontext context;
            check(cuCtxGetCurrent(&context), "identify CUDA render context");
            if (!context) fail("open rendered IPC producer", "no current CUDA context");
            sender = new Sender(path_.c_str(), count_, context, true, true, readback_);
            sender_.store(sender, std::memory_order_release);
        }
        return sender->reserve(ordinal);
    }

    const void* send(unsigned ordinal, const void* frame, const void* readback = nullptr) {
        auto* sender = sender_.load(std::memory_order_acquire);
        if (!sender) fail("publish rendered IPC frame", "renderer has no IPC ring");
        return sender->send(ordinal, frame, readback);
    }

    ~RenderSender() {
        auto* sender = sender_.load(std::memory_order_acquire);
        if (!sender) fail("close rendered IPC producer", "no frames were rendered");
        delete sender;
    }

private:
    std::string path_;
    unsigned count_;
    bool readback_;
    std::atomic<Sender*> sender_{nullptr};
};

class Receiver {
public:
    Receiver(const char* path, unsigned count, const void* frame)
        : context_(frame_context(frame)), count_(count), data_(open_pipe(path, "rb")) {
        const auto header = read_message<Header>(data_);
        if (header.count != count) fail("import IPC NV12 ring", "unexpected producer frame range");
        {
            const CurrentContext current(context_);
            check(cuIpcOpenMemHandle(&buffer_, header.memory, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
                  "import IPC NV12 ring");
            check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create encoder copy stream");
        }
        ack_ = open_pipe(std::string(path) + ".ack", "wb");
    }

    void receive(unsigned ordinal, const void* frame, bool repeat) {
        if (ordinal >= count_ || frame_context(frame) != context_ ||
            (repeat ? (received_ != count_ || ordinal + 1 != count_) : ordinal != received_)) {
            fail("receive NV12 frame", "unexpected input order or CUDA context");
        }
        if (!repeat && read_message<unsigned>(data_) != ordinal) fail("receive NV12 frame", "out-of-order IPC slot");
        {
            const CurrentContext current(context_);
            copy_frame(buffer_ + (ordinal % slots) * frame_bytes, frame, false, stream_);
            check(cuStreamSynchronize(stream_), "finish receiving NV12");
        }
        if (!repeat) {
            send_message(ack_, ordinal);
            ++received_;
        }
    }

    ~Receiver() {
        if (received_ != count_) fail("finish NV12 receiver", "incomplete frame range");
        {
            const CurrentContext current(context_);
            check(cuStreamDestroy(stream_), "destroy encoder copy stream");
            check(cuIpcCloseMemHandle(buffer_), "release imported IPC NV12 ring");
        }
        send_message(ack_, count_);
        if (std::fgetc(data_) != EOF || std::ferror(data_)) fail("finish NV12 receiver", "unexpected trailing data");
        std::fclose(ack_);
        std::fclose(data_);
    }

private:
    CUcontext context_;
    unsigned count_, received_ = 0;
    FILE* data_;
    FILE* ack_;
    CUstream stream_;
    CUdeviceptr buffer_;
};

using CreateBuffer = void* (*)(unsigned char*, size_t, void (*)(void*, unsigned char*), void*, int);
using RefBuffer = void* (*)(void*);
using UnrefBuffer = void (*)(void**);
using Sha256 = unsigned char* (*)(const unsigned char*, size_t, unsigned char*);

using WaitReadback = void (*)(void*);

class FrameDigests {
    struct Task {
        unsigned ordinal;
        const unsigned char* pixels;
        void* buffer;
        WaitReadback wait;
        void* surface;
    };

public:
    FrameDigests(unsigned count, Sha256 hash, RefBuffer ref, UnrefBuffer unref)
        : hash_(hash), ref_(ref), unref_(unref), digests_(count), worker_(&FrameDigests::run, this) {}

    void submit(unsigned ordinal, const void* frame, const unsigned char* pixels,
                WaitReadback wait = nullptr, void* surface = nullptr) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (ordinal != submitted_ || ordinal >= digests_.size() || !pixels || closed_) {
            fail("queue NV12 digest", "unexpected frame order or readback");
        }
        space_.wait(lock, [this] { return submitted_ - finished_ < queue_depth; });
        auto* buffer = ref_(field<void*>(frame, 0xe0));
        if (!buffer) fail("retain NV12 readback", "could not reference render frame");
        pending_.push_back({ordinal, pixels, buffer, wait, surface});
        ++submitted_;
        peak_ = std::max(peak_, submitted_ - finished_);
        lock.unlock();
        work_.notify_one();
    }

    unsigned finish(unsigned char* output, std::uint64_t* timings = nullptr) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (submitted_ != digests_.size()) fail("finish NV12 digests", "incomplete frame range");
            closed_ = true;
        }
        work_.notify_one();
        worker_.join();
        if (timings) {
            timings[0] = waits_;
            timings[1] = wait_ns_;
            timings[2] = hash_ns_;
        }
        std::memcpy(output, digests_.data(), digests_.size() * digest_size);
        return peak_;
    }

private:
    void run() {
        for (;;) {
            Task task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_.wait(lock, [this] { return closed_ || !pending_.empty(); });
                if (pending_.empty()) return;
                task = pending_.front();
                pending_.pop_front();
            }
            // The AVBufferRef keeps the render surface and its pinned readback
            // alive while the device slot advances independently.
            using Clock = std::chrono::steady_clock;
            if (task.wait) {
                const auto start = Clock::now();
                task.wait(task.surface);
                wait_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                ++waits_;
            }
            const auto start = Clock::now();
            if (!hash_(task.pixels, frame_bytes, digests_[task.ordinal].data())) {
                fail("compute NV12 SHA-256", "digest failed");
            }
            hash_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            unref_(&task.buffer);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++finished_;
            }
            space_.notify_one();
        }
    }

    static constexpr unsigned queue_depth = 4;
    static constexpr size_t digest_size = 32;
    Sha256 hash_;
    RefBuffer ref_;
    UnrefBuffer unref_;
    std::vector<std::array<unsigned char, digest_size>> digests_;
    std::mutex mutex_;
    std::condition_variable work_, space_;
    std::deque<Task> pending_;
    unsigned submitted_ = 0, finished_ = 0, peak_ = 0;
    std::uint64_t waits_ = 0, wait_ns_ = 0, hash_ns_ = 0;
    bool closed_ = false;
    std::thread worker_;
};

class SharedReceiver {
    struct Slot {
        std::atomic<unsigned> references{0};
    };

    struct Ring {
        CUdeviceptr address = 0;
        CUipcMemHandle handle{};
        std::unique_ptr<Slot[]> slots;

        void require_idle(unsigned depth) const {
            for (unsigned i = 0; slots && i < depth; ++i) {
                if (slots[i].references.load(std::memory_order_acquire)) {
                    fail("reuse encoder ring", "NVENC still references an earlier frame");
                }
            }
        }
    };

    struct Connection {
        std::string path;
        unsigned count;
        Ring* ring;
        FILE* data = nullptr;
        FILE* ack = nullptr;
        std::thread opener;

        void open(unsigned depth) {
            data = open_pipe(path, "rb");
            ack = open_pipe(path + ".ack", "wb");
            Header header{};
            header.memory = ring->handle;
            header.count = depth == default_shared_slots ? count : 0;
            send_message(ack, header);
            if (!header.count) send_message(ack, SharedCapacity{count, depth});
        }
    };

public:
    SharedReceiver(const void* frame, CreateBuffer create, UnrefBuffer unref,
                   unsigned ahead = 0, unsigned depth = default_shared_slots)
        : context_(frame_context(frame)), create_(create), unref_(unref),
          ahead_(ahead), depth_(depth), rings_(size_t(ahead) + 2) {
        if (!valid_shared_depth(depth_)) fail("configure encoder IPC rings", "invalid depth");
    }

    void prepare_part(const char* path, unsigned count) {
        if (!count || prepared_.size() > ahead_) fail("prepare shared NV12 part", "invalid lookahead window");
        // A spare ring keeps the preceding part's NVENC references independent
        // of the rings reserved for the current and upcoming parts.
        auto* ring = &rings_[prepared_parts_++ % rings_.size()];
        ring->require_idle(depth_);
        if (!ring->address) {
            const CurrentContext current(context_);
            ring->slots = std::make_unique<Slot[]>(depth_);
            const size_t bytes = (depth_ * shared_frame_bytes + alignment - 1) / alignment * alignment;
            check(cuMemAlloc(&ring->address, bytes), "allocate encoder IPC ring");
            check(cuIpcGetMemHandle(&ring->handle, ring->address), "export encoder IPC ring");
        }
        prepared_.emplace_back(Connection{path, count, ring, nullptr, nullptr, {}});
        auto& connection = prepared_.back();
        if (ahead_) {
            connection.opener = std::thread([&connection, depth = depth_] { connection.open(depth); });
        } else {
            connection.open(depth_);
        }
    }

    void start_part(const char* path, unsigned count) {
        if (data_ || count == 0) fail("start shared NV12 part", "unexpected part transition");
        if (!ahead_) prepare_part(path, count);
        if (prepared_.empty() || prepared_.front().path != path || prepared_.front().count != count) {
            fail("start shared NV12 part", "unexpected preconnected part");
        }
        auto& connection = prepared_.front();
        if (connection.opener.joinable()) connection.opener.join();
        active_ = connection.ring;
        count_ = count;
        received_ = 0;
        data_ = connection.data;
        ack_ = connection.ack;
        prepared_.pop_front();
    }

    unsigned queued_frames() const {
        int bytes = 0;
        if (!data_ || ioctl(fileno(data_), FIONREAD, &bytes) != 0 || bytes < 0 || bytes % sizeof(unsigned)) {
            fail("inspect shared NV12 queue", "unexpected control FIFO size");
        }
        return bytes / sizeof(unsigned);
    }

    void receive(unsigned ordinal, void* frame, bool repeat) {
        if (!data_ || ordinal >= count_ ||
            (repeat ? (received_ != count_ || ordinal + 1 != count_) : ordinal != received_)) {
            fail("receive shared NV12 frame", "unexpected input order");
        }
        auto& slot = active_->slots[ordinal % depth_];
        if (!repeat) {
            if (slot.references.load(std::memory_order_acquire)) {
                fail("release encoder slot", "NVENC retained a frame past the shared ring depth");
            }
            // The worker only needs acknowledgments for slots it will write again.
            if (ordinal >= depth_) send_message(ack_, ordinal - depth_);
            if (read_message<unsigned>(data_) != ordinal) fail("receive shared NV12 frame", "out-of-order IPC slot");
            ++received_;
        }
        if (frame_context(frame) != context_ || field<int>(frame, 0x40) != shared_pitch ||
            field<int>(frame, 0x44) != shared_pitch || field<void*>(frame, 0x60) != frame ||
            !field<void*>(frame, 0xe0) || field<void*>(frame, 0xe8)) {
            fail("attach shared NV12", "unexpected encoder context or AVFrame layout");
        }
        auto* luma = reinterpret_cast<unsigned char*>(active_->address + (ordinal % depth_) * shared_frame_bytes);
        auto* chroma = luma + size_t(shared_pitch) * height;
        ++slot.references;
        auto* buffer = create_(luma, shared_frame_bytes, release, &slot, 1);
        if (!buffer) fail("attach shared NV12", "could not reference encoder buffer");
        unref_(reinterpret_cast<void**>(static_cast<unsigned char*>(frame) + 0xe0));
        store_field(frame, 0xe0, buffer);
        store_field(frame, 0, luma);
        store_field(frame, sizeof(luma), chroma);
    }

    void finish_part() {
        if (!data_ || received_ != count_) fail("finish shared NV12 part", "incomplete frame range");
        if (std::fgetc(data_) != EOF || std::ferror(data_)) fail("finish shared NV12 part", "unexpected trailing data");
        std::fclose(ack_);
        std::fclose(data_);
        data_ = nullptr;
    }

    ~SharedReceiver() {
        if (data_ || !prepared_.empty()) fail("close encoder IPC rings", "unfinished NV12 part");
        const CurrentContext current(context_);
        for (auto& ring : rings_) {
            ring.require_idle(depth_);
            if (ring.address) check(cuMemFree(ring.address), "free encoder IPC ring");
        }
    }

private:
    static void release(void* opaque, unsigned char*) {
        static_cast<Slot*>(opaque)->references.fetch_sub(1, std::memory_order_release);
    }

    CUcontext context_;
    CreateBuffer create_;
    UnrefBuffer unref_;
    unsigned ahead_, depth_;
    std::vector<Ring> rings_;
    std::deque<Connection> prepared_;
    Ring* active_ = nullptr;
    FILE* data_ = nullptr;
    FILE* ack_ = nullptr;
    unsigned prepared_parts_ = 0, count_ = 0, received_ = 0;
};
} // namespace

extern "C" Sender* x5_nv12_ipc_open_sender(const char* path, unsigned count, const void* frame) {
    return new Sender(path, count, frame);
}
extern "C" void x5_nv12_ipc_send(Sender* sender, unsigned ordinal, const void* frame) {
    sender->send(ordinal, frame);
}
extern "C" void x5_nv12_ipc_close_sender(Sender* sender) {
    delete sender;
}
extern "C" Receiver* x5_nv12_ipc_open_receiver(const char* path, unsigned count, const void* frame) {
    return new Receiver(path, count, frame);
}
extern "C" void x5_nv12_ipc_receive(Receiver* receiver, unsigned ordinal, const void* frame, bool repeat) {
    receiver->receive(ordinal, frame, repeat);
}
extern "C" void x5_nv12_ipc_close_receiver(Receiver* receiver) {
    delete receiver;
}
extern "C" Sender* x5_nv12_ipc_open_shared_sender(const char* path, unsigned count, const void* frame) {
    return new Sender(path, count, frame, true);
}
extern "C" const void* x5_nv12_ipc_send_shared(Sender* sender, unsigned ordinal, const void* frame) {
    return sender->send(ordinal, frame);
}
extern "C" RenderSender* x5_nv12_ipc_create_render_sender(const char* path, unsigned count) {
    return new RenderSender(path, count);
}
extern "C" RenderSender* x5_nv12_ipc_create_readback_sender(const char* path, unsigned count) {
    return new RenderSender(path, count, true);
}
extern "C" unsigned char* x5_nv12_ipc_reserve_render_slot(void* sender, unsigned ordinal) {
    return static_cast<RenderSender*>(sender)->reserve(ordinal);
}
extern "C" const void* x5_nv12_ipc_send_rendered(RenderSender* sender, unsigned ordinal, const void* frame) {
    return sender->send(ordinal, frame);
}
extern "C" const void* x5_nv12_ipc_send_readback(
    RenderSender* sender, unsigned ordinal, const void* frame, const void* readback) {
    return sender->send(ordinal, frame, readback);
}
extern "C" void x5_nv12_ipc_close_render_sender(RenderSender* sender) {
    delete sender;
}
extern "C" FrameDigests* x5_nv12_ipc_open_digests(unsigned count, Sha256 hash, RefBuffer ref, UnrefBuffer unref) {
    return new FrameDigests(count, hash, ref, unref);
}
extern "C" void x5_nv12_ipc_submit_digest(
    FrameDigests* digests, unsigned ordinal, const void* frame, const unsigned char* pixels) {
    digests->submit(ordinal, frame, pixels);
}
extern "C" void x5_nv12_submit_pending_digest(
    FrameDigests* digests, unsigned ordinal, const void* frame, const unsigned char* pixels,
    WaitReadback wait, void* surface) {
    if (!wait || !surface) fail("queue pending digest", "missing readback event");
    digests->submit(ordinal, frame, pixels, wait, surface);
}
extern "C" unsigned x5_nv12_ipc_finish_digests(FrameDigests* digests, unsigned char* output) {
    const auto peak = digests->finish(output);
    delete digests;
    return peak;
}
extern "C" unsigned x5_nv12_finish_pending_digests(
    FrameDigests* digests, unsigned char* output, std::uint64_t* timings) {
    const auto peak = digests->finish(output, timings);
    delete digests;
    return peak;
}
extern "C" SharedReceiver* x5_nv12_ipc_open_shared_receiver(const void* frame, CreateBuffer create, UnrefBuffer unref) {
    return new SharedReceiver(frame, create, unref);
}
extern "C" SharedReceiver* x5_nv12_ipc_open_prefetched_receiver(
    const void* frame, CreateBuffer create, UnrefBuffer unref, unsigned ahead, unsigned depth) {
    return new SharedReceiver(frame, create, unref, ahead, depth);
}
extern "C" void x5_nv12_ipc_prepare_shared_part(SharedReceiver* receiver, const char* path, unsigned count) {
    receiver->prepare_part(path, count);
}
extern "C" unsigned x5_nv12_ipc_queued_shared_frames(const SharedReceiver* receiver) {
    return receiver->queued_frames();
}
extern "C" void x5_nv12_ipc_start_shared_part(SharedReceiver* receiver, const char* path, unsigned count) {
    receiver->start_part(path, count);
}
extern "C" void x5_nv12_ipc_receive_shared(SharedReceiver* receiver, unsigned ordinal, void* frame, bool repeat) {
    receiver->receive(ordinal, frame, repeat);
}
extern "C" void x5_nv12_ipc_finish_shared_part(SharedReceiver* receiver) {
    receiver->finish_part();
}
extern "C" void x5_nv12_ipc_close_shared_receiver(SharedReceiver* receiver) {
    delete receiver;
}

#include "sdk_encoder_dispatch.hpp"
