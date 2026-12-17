// X5 MediaSDK 3.1.5 Linux x86-64. Drive the SDK's HEVC decoder and optional
// hybrid upload from each reader thread, without crossing the JS runtime per packet.
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef X5_NVDEC_LANES
#include <memory>
#include <cuda.h>
#include <ffnvcodec/dynlink_nvcuvid.h>
extern "C" {
tcuvidCreateVideoParser cuvidCreateVideoParser;
tcuvidParseVideoData cuvidParseVideoData;
tcuvidDestroyVideoParser cuvidDestroyVideoParser;
tcuvidCreateDecoder cuvidCreateDecoder;
tcuvidDecodePicture cuvidDecodePicture;
tcuvidDestroyDecoder cuvidDestroyDecoder;
tcuvidGetDecodeStatus cuvidGetDecodeStatus;
tcuvidMapVideoFrame64 cuvidMapVideoFrame64;
tcuvidUnmapVideoFrame64 cuvidUnmapVideoFrame64;
}
#endif

namespace {
constexpr int again = -11, eof = -541478725, frames = 12084, ticks = 1001;
using Byte = unsigned char;
using Codec = int (*)(void*, void*);
using Clone = void* (*)(const void*);
using Free = void (*)(void**);
using Ready = void (*)(std::uint64_t, void*);
struct Functions {
    Codec send, receive;
    void (*prefetch)(const Byte*, unsigned);
    Clone clone;
    Free release;
    void (*unref)(void*);
    int (*allocate)(void*, void*, int);
    int (*copy_props)(void*, const void*);
    Ready ready;
    void* (*open)(const char*, const Byte*, Ready, Clone, Free, unsigned);
    void (*read)(void*, const Byte*, std::int64_t, int*);
    void (*metrics)(void*, std::uint64_t*);
    void (*close)(void*);
    Byte* (*alloc_frame)();
    void (*move_frame)(void*, void*);
    Byte* (*alloc_packet)();
    int (*new_packet)(void*, int);
    void (*unref_packet)(void*);
    void (*free_packet)(Byte**);
};
static_assert(sizeof(Functions) == 19 * sizeof(void*));
Functions fn{};
unsigned pin;

[[noreturn]] void fail(const char* reason, int track, int index) {
    std::fprintf(stderr, "X5 native decoder: %s (track %d, frame %d)\n", reason, track, index);
    std::abort();
}

template<class T>
T get(const void* p, size_t offset) {
    T result;
    std::memcpy(&result, static_cast<const Byte*>(p) + offset, sizeof(result));
    return result;
}

template<class T>
void put(void* p, size_t offset, T value) {
    std::memcpy(static_cast<Byte*>(p) + offset, &value, sizeof(value));
}

// FFmpeg always owns the first GOP. A read-ahead worker either continues
// that codec or drains it when separate NVDEC lanes own the remaining GOPs.
// Only the first frame template is needed to start those independent lanes.
constexpr int first_async = 120;
struct Sample { unsigned offset, size, key; };
static_assert(sizeof(Sample) == 12);
std::array<std::array<Sample, frames>, 2> samples{};
const Byte* source;
unsigned depth;
unsigned upload_depth;
bool early_seams;
#ifdef X5_NVDEC_LANES
bool early_lanes;
#endif

struct Ahead {
    std::thread worker;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Byte*> ready;
    std::int64_t submitted = -1;
    bool stopped = false, done = false;
    unsigned peak = 0;
    std::uint64_t wait_ns = 0;
    std::vector<Byte> parameter_sets;

    // The SDK submits Annex B to avcodec, while the two INSV tracks use
    // four-byte NAL lengths. Take VPS/SPS/PPS from this track's first
    // indexed IDR and compare the conversion against every real packet.
    template<bool verify>
    void convert(int track, int index, Byte* dst) const {
        const auto& sample = samples[track][index];
        constexpr Byte start[] = {0, 0, 0, 1};
        const auto prefix = sample.key ? parameter_sets.size() : 0;
        auto consume = [&](const Byte* data, size_t size) {
            if constexpr (verify) {
                if (std::memcmp(dst, data, size)) fail("indexed NAL differs from SDK", track, index);
            } else {
                std::memcpy(dst, data, size);
            }
            dst += size;
        };
        if (prefix) consume(parameter_sets.data(), prefix);
        const Byte* src = source + sample.offset;
        for (unsigned pos = 0; pos < sample.size;) {
            if (sample.size - pos < 4) fail("truncated NAL size", track, index);
            const unsigned bytes = __builtin_bswap32(get<unsigned>(src, pos));
            pos += 4;
            if (!bytes || bytes > sample.size - pos) fail("invalid HEVC NAL", track, index);
            consume(start, sizeof(start));
            consume(src + pos, bytes);
            pos += bytes;
        }
    }

    void verify_packet(int track, int index, Byte* packet) {
        if (parameter_sets.empty()) {
            if (index != 0 && index != first_async) fail("missing initial key packet", track, index);
            const auto& sample = samples[track][index];
            const auto size = get<unsigned>(packet, 0x20);
            if (!sample.key || size <= sample.size || size - sample.size > 4096)
                fail("missing SDK IDR parameter sets", track, index);
            const auto* data = get<const Byte*>(packet, 0x18);
            parameter_sets.assign(data, data + (size - sample.size));
        }
        const auto& sample = samples[track][index];
        if (get<unsigned>(packet, 0x20) != sample.size + (sample.key ? parameter_sets.size() : 0) ||
            (get<unsigned>(packet, 0x28) & 1) != sample.key)
            fail("unexpected Annex B packet size or key flag", track, index);
        convert<true>(track, index, get<Byte*>(packet, 0x18));
    }

    void run(void* codec, int track, int next, const std::array<Byte, frames>& cpu, bool drain_only) {
        auto* packet = fn.alloc_packet();
        if (!packet) fail("allocate indexed packet", track, next);
        int sent = drain_only ? frames : first_async;
        for (;;) {
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return stopped || ready.size() < depth; });
                if (stopped) break;
            }
            auto* frame = fn.alloc_frame();
            if (!frame) fail("allocate read-ahead frame", track, next);
            const int status = fn.receive(codec, frame);
            if (!status) {
                while (!drain_only && next < frames && cpu[next]) ++next;
                if (next >= frames || get<std::int64_t>(frame, 0x88) != next * ticks ||
                    get<int>(frame, 0x74) != 117 || !get<void*>(frame, 0x188))
                    fail("unexpected read-ahead surface", track, next);
                ++next;
                std::lock_guard lock(mutex);
                ready.push_back(frame);
                if (ready.size() > peak) peak = ready.size();
                changed.notify_one();
                continue;
            }
            void* unused = frame;
            fn.release(&unused);
            if (status == eof) {
                while (!drain_only && next < frames && cpu[next]) ++next;
                if (next != (drain_only ? first_async : frames)) fail("short read-ahead decode", track, next);
                break;
            }
            if (status != again || sent > frames) fail("read-ahead receive", track, next);
            while (sent < frames && cpu[sent]) ++sent;
            if (sent == frames) {
                if (fn.send(codec, nullptr)) fail("flush read-ahead decoder", track, sent);
            } else {
                const auto& sample = samples[track][sent];
                const auto bytes = sample.size + (sample.key ? parameter_sets.size() : 0);
                if (fn.new_packet(packet, bytes)) fail("allocate HEVC data", track, sent);
                put(packet, 8, std::int64_t(sent) * ticks);
                put(packet, 16, std::int64_t(sent) * ticks);
                put(packet, 0x24, track);
                put(packet, 0x28, sample.key);
                put(packet, 0x40, std::int64_t(ticks));
                put(packet, 0x48, std::int64_t(sample.offset));
                convert<false>(track, sent, get<Byte*>(packet, 0x18));
                if (fn.send(codec, packet)) fail("submit indexed HEVC packet", track, sent);
                fn.unref_packet(packet);
            }
            ++sent;
        }
        fn.free_packet(&packet);
        std::lock_guard lock(mutex);
        done = true;
        changed.notify_all();
    }

    void take(Byte* target, int track, int index) {
        const auto start = std::chrono::steady_clock::now();
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return !ready.empty() || done; });
        wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
        if (ready.empty()) fail("read-ahead queue ended early", track, index);
        auto* frame = ready.front();
        ready.pop_front();
        // Only this reader removes frames. The producer may append, but
        // the AVFrames themselves stay valid until the next take().
        std::array<Byte*, 5> upcoming{};
        size_t count = 0;
        if (early_seams) {
            for (auto* item : ready) {
                const auto pts = get<std::int64_t>(item, 0x88);
                if (count == upcoming.size() || pts > (index + std::int64_t(upcoming.size())) * ticks) break;
                if (pts <= submitted) continue;
                upcoming[count++] = item;
                submitted = pts;
            }
        }
        lock.unlock();
        changed.notify_one();
        for (size_t i = 0; i < count; ++i) fn.prefetch(upcoming[i], 1 - track);
        if (get<std::int64_t>(frame, 0x88) != index * ticks) fail("queue PTS mismatch", track, index);
        fn.unref(target);
        fn.move_frame(target, frame);
        void* empty = frame;
        fn.release(&empty);
    }

    void stop() {
        if (!worker.joinable()) return;
        {
            std::lock_guard lock(mutex);
            stopped = true;
            changed.notify_all();
        }
        worker.join();
        for (void* frame : ready) fn.release(&frame);
        ready.clear();
    }
};

#ifdef X5_NVDEC_LANES
#include "sdk_nvdec_lanes.hpp"
#endif

struct Decoder {
    std::atomic<void*> context{nullptr};
    int track = -1;
    std::array<std::string, 2> paths;
    std::array<Byte, frames> cpu{};
    int input = 0, output = 0, cpu_count = 0;
    int first = 0, limit = frames;
    std::atomic<void*> reader{nullptr};
    bool cut = false;
    int cpu_start = -1, forwarded = 0, discarded = 0;
    bool ended = false;
    void* prototype = nullptr;
    std::array<void*, 2> uploads{};
    std::array<std::uint64_t, 5> metrics{};
    Ahead ahead;
    Ahead uploaded;
    bool split = false;
#ifdef X5_NVDEC_LANES
    std::vector<std::unique_ptr<NvdecLane>> lanes;
    std::array<NvdecLane*, frames> owner{};
    int launch_input = -1;
    std::chrono::steady_clock::time_point launch_time;
    std::uint64_t lead_ns = 0;

    void start_lanes() {
        if (!prototype || launch_input >= 0 || ahead.parameter_sets.empty())
            fail("invalid NVDEC launch", track, input);
        unsigned next = 0;
        for (int i = first_async; i < frames; ++i) {
            if (cpu[i]) continue;
            if (samples[track][i].key) ++next;
            auto& lane = lanes.at((next - 1) % lanes.size());
            owner[i] = lane.get();
            lane->indices.push_back(i);
        }
        launch_input = input;
        launch_time = std::chrono::steady_clock::now();
        for (auto& lane : lanes) lane->start(track, prototype, ahead.parameter_sets);
    }
#endif
    std::mutex lifecycle;

    void upload_frame(Byte* frame, int index) {
        if (!prototype) fail("missing decoder pool", track, index);
        fn.unref(frame);
        if (fn.allocate(get<void*>(prototype, 0x188), frame, 0) < 0 || fn.copy_props(frame, prototype) < 0)
            fail("allocate upload frame", track, index);
        const auto lane = cpu[index] - 1;
        auto& upload = uploads.at(lane);
        if (!upload) upload = fn.open(paths.at(lane).c_str(), frame, fn.ready, fn.clone, fn.release, pin);
        const std::int64_t pts = index * ticks;
        int props[2]{};
        fn.read(upload, frame, pts, props);
        put(frame, 0x88, pts);
        put(frame, 0x158, pts);
        put(frame, 0x78, props[0]);
        put(frame, 0x7c, props[1]);
    }

    // One consumer for both software rings of a track. The upload stream
    // retains its own frame reference and records readiness before enqueue.
    // Seam sampling and rendering retain the same decode-event dependencies.
    void upload_windows() {
        auto& q = uploaded;
        for (int index = 0; index < frames; ++index) {
            if (!cpu[index]) continue;
            std::unique_lock lock(q.mutex);
            q.changed.wait(lock, [&] { return q.stopped || q.ready.size() < upload_depth; });
            if (q.stopped) break;
            lock.unlock();
            auto* frame = fn.alloc_frame();
            if (!frame) fail("allocate queued software frame", track, index);
            upload_frame(frame, index);
            lock.lock();
            q.ready.push_back(frame);
            if (q.ready.size() > q.peak) q.peak = q.ready.size();
            q.changed.notify_one();
        }
        std::lock_guard lock(q.mutex);
        q.done = true;
        q.changed.notify_all();
    }

    int send(void* codec, Byte* packet) {
        if (!packet) {
            if (ended) return eof;
            const int status = ahead.worker.joinable() || (input && cpu[input - 1]) ? 0 : fn.send(codec, nullptr);
            if (!status) ended = true;
            return status;
        }
        if (input >= limit || ended || get<int>(packet, 0x24) != track ||
            get<std::int64_t>(packet, 8) != input * ticks || get<std::int64_t>(packet, 16) != input * ticks) {
            fail("packet track or PTS discontinuity", track, input);
        }
        if (input == first && first && !(get<unsigned>(packet, 0x28) & 1))
            fail("shard starts outside an IDR", track, input);
        if (input && cpu[input] != cpu[input - 1]) {
            if (!(get<unsigned>(packet, 0x28) & 1)) fail("cut outside an IDR", track, input);
            if (cpu[input]) cpu_start = input;
        }
#ifdef X5_NVDEC_LANES
        // Validate the first IDR (including the SDK's VPS/SPS/PPS) before
        // handing it to FFmpeg. Later IDRs must use the identical prefix.
        if (early_lanes && input < first_async) ahead.verify_packet(track, input, packet);
#endif
        if (depth && input >= first_async) {
            ahead.verify_packet(track, input, packet);
            if (input == first_async) {
#ifdef X5_NVDEC_LANES
                if (split && !early_lanes) start_lanes();
                if (early_lanes) {
                    if (launch_input < 1 || launch_input >= input) fail("late NVDEC start", track, input);
                    lead_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - launch_time).count();
                    for (auto& lane : lanes) {
                        std::lock_guard lock(lane->mutex);
                        lane->initial_queued = lane->ready.size();
                    }
                }
#endif
                ahead.worker = std::thread(&Ahead::run, &ahead, codec, track, output, std::cref(cpu), split);
            }
            ++input;
            return 0;
        }
        // NVDEC delays a few outputs. Feed it just enough of the next GOP
        // to drain the preceding one, then discard any duplicates on return.
        const bool forward = cpu[input] && output < cpu_start;
        const int status = !cpu[input] || forward ? fn.send(codec, packet) : 0;
        if (!status) {
            ++input;
            forwarded += forward;
        }
        return status;
    }

    int native(void* codec, Byte* frame) {
        for (;;) {
            const int status = fn.receive(codec, frame);
            if (status) return status;
            const auto pts = get<std::int64_t>(frame, 0x88);
            if (pts < 0 || pts >= frames * ticks || pts % ticks) fail("invalid hardware PTS", track, output);
            const auto index = pts / ticks;
            if (index < output && cpu[index] && discarded < forwarded) {
                fn.unref(frame);
                ++discarded;
                continue;
            }
            if (index != output || index >= input || get<int>(frame, 0x74) != 117 ||
                !get<void*>(frame, 0x188)) fail("unexpected hardware frame", track, output);
            return 0;
        }
    }

    int receive(void* codec, Byte* frame) {
        if (output >= input) {
            fn.unref(frame);
            if (ended) return eof;
            if (discarded < forwarded) return native(codec, frame);
            return again;
        }
        if (cpu[output]) {
            if (upload_depth) uploaded.take(frame, track, output);
            else upload_frame(frame, output);
            ++cpu_count;
#ifdef X5_NVDEC_LANES
        } else if (split && output >= first_async) {
            if (!owner[output]) fail("unassigned NVDEC surface", track, output);
            owner[output]->take(frame, track, output);
#endif
        } else if (ahead.worker.joinable()) {
            ahead.take(frame, track, output);
        } else {
            const int status = native(codec, frame);
            if (status == eof) fail("decoder drained early", track, output);
            if (status) return status;
            if ((split || !paths[0].empty()) && !prototype) {
                prototype = fn.clone(frame);
                if (!prototype) fail("retain frame template", track, output);
#ifdef X5_NVDEC_LANES
                if (early_lanes) start_lanes();
#endif
                if (upload_depth) uploaded.worker = std::thread(&Decoder::upload_windows, this);
            }
        }
        ++output;
        if (fn.prefetch) fn.prefetch(frame, 1 - track);
        return 0;
    }

    // Sum independent ring wait times and report "registered" only if all
    // active upload streams use registered host memory.
    void snapshot_uploads() {
        if (!uploads[0]) return;
        fn.metrics(uploads[0], metrics.data());
        if (uploads[1]) {
            std::array<std::uint64_t, 5> second{};
            fn.metrics(uploads[1], second.data());
            for (unsigned i = 0; i < 4; ++i) metrics[i] += second[i];
            metrics[4] &= second[4];
        }
    }

    void close() {
        std::lock_guard lock(lifecycle);
        ahead.stop();
        uploaded.stop();
#ifdef X5_NVDEC_LANES
        for (auto& lane : lanes) {
            lane->stop();
            lane->pool.reset();
        }
#endif
        snapshot_uploads();
        for (auto& upload : uploads) {
            if (!upload) continue;
            fn.close(upload);
            upload = nullptr;
        }
        if (prototype) fn.release(&prototype);
    }
};

std::array<Decoder, 2> decoders;
Decoder* find(void* codec) {
    for (auto& decoder : decoders) {
        if (decoder.context.load(std::memory_order_acquire) == codec) return &decoder;
    }
    return nullptr;
}
}  // namespace

extern "C" void x5_dispatch_configure(const Functions* functions, const char* left, const char* right,
                                       const Byte* plan, unsigned pinned) {
    fn = *functions;
    pin = pinned;
    for (int track = 0; track < 2; ++track) {
        auto& decoder = decoders[track];
        decoder.track = track;
        if (plan) {
            decoder.paths[0] = track ? right : left;
            std::memcpy(decoder.cpu.data(), plan + track * frames, frames);
            if (decoder.cpu[0]) fail("CPU cannot take the bootstrap GOP", track, 0);
            for (auto lane : decoder.cpu) if (lane > 2) fail("invalid CPU worker", track, -1);
        }
    }
}

static Codec read_packet;
extern "C" void x5_dispatch_upload_ahead(unsigned limit) {
    if (!limit || limit > 120 || !depth || !fn.open || !fn.ready || decoders[0].paths[0].empty())
        fail("invalid software upload read-ahead", -1, -1);
    upload_depth = limit;
}

extern "C" void x5_dispatch_upload_counts(unsigned track, std::uint64_t* stats) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    std::lock_guard queue_lock(d.uploaded.mutex);
    stats[0] = d.uploaded.peak;
    stats[1] = d.uploaded.wait_ns;
    stats[2] = d.uploaded.ready.size();
}

extern "C" void x5_dispatch_window(unsigned first, unsigned count, Codec read) {
    read_packet = read;
    if (first >= frames || first % 120 || !count || count > frames - first || depth)
        fail("invalid decoder window", -1, first);
    for (auto& d : decoders) {
        if (!d.paths[0].empty() || d.context.load()) fail("window requires idle NVDEC", d.track, first);
        d.input = d.output = d.first = first;
        d.limit = first + count;
    }
}

extern "C" void x5_dispatch_reader(unsigned track, void* reader) {
    if (!reader || decoders.at(track).reader.exchange(reader)) fail("duplicate demuxer", track, -1);
}

// Only truncate the two identified playback contexts. EOF at the packet
// reader lets the SDK flush delayed pictures through its normal path.
extern "C" int x5_dispatch_read(void* context, Byte* packet) {
    for (auto& d : decoders) {
        if (d.reader.load() != context || d.limit == frames) continue;
        if (d.cut) return eof;
        const int status = read_packet(context, packet);
        if (!status && get<int>(packet, 0x24) == d.track &&
            get<std::int64_t>(packet, 8) >= d.limit * ticks) {
            if (get<std::int64_t>(packet, 8) != d.limit * ticks) fail("missed shard end", d.track, d.limit);
            fn.unref_packet(packet);
            d.cut = true;
            return eof;
        }
        return status;
    }
    return read_packet(context, packet);
}

extern "C" unsigned x5_dispatch_cut(unsigned track) {
    return decoders.at(track).cut;
}

extern "C" void x5_dispatch_early_seams() {
    if (!depth || !fn.prefetch) fail("missing prefetch configuration", -1, -1);
    early_seams = true;
}

#ifdef X5_NVDEC_LANES
extern "C" void x5_dispatch_map_frames(unsigned limit, WrapNvdecBuffer wrap, DropNvdecBuffer drop) {
    if (!limit || limit > 63 || !wrap || !drop) fail("invalid surface configuration", -1, -1);
    mapped_limit = limit;
    wrap_nvdec = wrap;
    drop_nvdec = drop;
}

extern "C" void x5_dispatch_overlap_copy() {
    if (!mapped_limit || mapped_limit > 62) fail("need two NVDEC copy slots", -1, -1);
    overlap_copy = true;
}

extern "C" void x5_dispatch_add_lane(unsigned track, unsigned device) {
    auto& d = decoders.at(track);
    if (!depth || !fn.ready || d.lanes.size() >= 100) fail("invalid NVDEC lane configuration", track, -1);
    d.lanes.emplace_back(std::make_unique<NvdecLane>(device));
    d.split = true;
}

extern "C" void x5_dispatch_lane_counts(unsigned track, unsigned index, std::uint64_t* stats) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    auto& lane = *d.lanes.at(index);
    std::lock_guard queue_lock(lane.mutex);
    stats[0] = lane.delivered;
    stats[1] = lane.peak;
    stats[2] = lane.wait_ns;
    stats[3] = lane.destination_device;
    stats[4] = lane.peer_copies;
}

extern "C" void x5_dispatch_startup(unsigned track, unsigned index, std::uint64_t* stats) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    stats[0] = d.launch_input;
    stats[1] = d.lead_ns;
    stats[2] = d.lanes.at(index)->initial_queued;
}

extern "C" void x5_dispatch_producer_waits(unsigned track, unsigned index, std::uint64_t* stats) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    auto& lane = *d.lanes.at(index);
    std::lock_guard queue_lock(lane.mutex);
    stats[0] = depth;
    stats[1] = lane.full_waits;
    stats[2] = lane.full_ns;
    stats[3] = lane.startup_full_ns;
}

extern "C" void x5_dispatch_copy_counts(unsigned track, unsigned index, std::uint64_t* stats) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    auto& lane = *d.lanes.at(index);
    std::lock_guard queue_lock(lane.mutex);
    if (lane.delivered != lane.indices.size()) fail("incomplete NVDEC copy report", track, index);
    stats[0] = lane.retired_copies;
    stats[1] = lane.copy_waits;
    stats[2] = lane.retire_ns;
}

extern "C" void x5_dispatch_mapped_counts(unsigned track, unsigned index, std::uint64_t* stats) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    auto& lane = *d.lanes.at(index);
    std::lock_guard queue_lock(lane.mutex);
    stats[0] = lane.direct;
    stats[1] = lane.peak_direct;
    stats[2] = lane.returned->load();
}
#endif

extern "C" void x5_dispatch_parallel(const char* left, const char* right) {
    decoders[0].paths[1] = left;
    decoders[1].paths[1] = right;
}

extern "C" void x5_dispatch_index(const char* path, const Sample* index, unsigned count, unsigned limit) {
    unsigned leading = 5;
#ifdef X5_NVDEC_LANES
    // The full index includes both initial IDRs. The older mux-compatible
    // index omits the first five packets of each track.
    early_lanes = count == 2 * frames;
    if (early_lanes) leading = 0;
#endif
    const unsigned max_depth = leading == 0 ? 192 : 128;
    if (!limit || limit > max_depth || count != 2 * (frames - leading)) fail("invalid read-ahead plan", -1, -1);
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat info{};
    if (fd < 0 || fstat(fd, &info) || info.st_size <= 0) fail("open INSV", -1, -1);
    source = static_cast<const Byte*>(mmap(nullptr, info.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (source == MAP_FAILED) fail("map INSV", -1, -1);
    for (int track = 0; track < 2; ++track) {
        for (int i = leading; i < frames; ++i, ++index) {
            if (!index->size || index->size > 0x7fffefff || index->key != unsigned(i % 120 == 0) ||
                std::int64_t(index->offset) + index->size > info.st_size)
                fail("invalid HEVC sample extent", track, i);
            samples[track][i] = *index;
        }
    }
    depth = limit;
}

extern "C" int x5_dispatch_send(void* codec, Byte* packet) {
    if (get<int>(codec, 0xc) || get<int>(codec, 0x18) != 173) return fn.send(codec, packet);
    auto* decoder = find(codec);
    if (!decoder) {
        if (!packet) return fn.send(codec, nullptr);
        const int track = get<int>(packet, 0x24);
        if (track < 0 || track > 1) fail("unexpected HEVC track", track, -1);
        decoder = &decoders[track];
        void* empty = nullptr;
        if (!decoder->context.compare_exchange_strong(empty, codec)) fail("duplicate HEVC reader", track, -1);
    }
    return decoder->send(codec, packet);
}

extern "C" int x5_dispatch_receive(void* codec, Byte* frame) {
    if (auto* decoder = find(codec)) return decoder->receive(codec, frame);
    return fn.receive(codec, frame);
}

extern "C" void x5_dispatch_close(void* codec) {
    if (!codec) return;
    if (auto* decoder = find(codec)) {
        decoder->close();
        decoder->context.store(nullptr, std::memory_order_release);
    }
}

// Queried at FinishWriting, once both reader streams have completed.
extern "C" void x5_dispatch_counts(unsigned track, std::uint64_t* result) {
    auto& d = decoders.at(track);
    std::lock_guard lock(d.lifecycle);
    result[0] = d.input - d.first;
    result[1] = d.output - d.first;
    result[2] = d.cpu_count;
    result[3] = d.forwarded;
    result[4] = d.discarded;
    d.snapshot_uploads();
    std::memcpy(result + 5, d.metrics.data(), sizeof(d.metrics));
    std::lock_guard queue_lock(d.ahead.mutex);
    result[10] = d.ahead.peak;
    result[11] = d.ahead.wait_ns;
}
