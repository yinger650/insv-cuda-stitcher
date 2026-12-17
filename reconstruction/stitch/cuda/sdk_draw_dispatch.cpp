// Native dispatch for MediaSDK 3.1.5 Linux x86-64. Preserve the SDK's draw
// bookkeeping and FillSample metadata, substituting only validated GL passes.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include "x5_output.hpp"

namespace {
using Byte = unsigned char;
using Fill = Byte (*)(void*, const void*);
struct IdxTimed {
    std::int64_t index;
    double pts;
    std::int64_t base;
    std::uint64_t other[4];
};
static_assert(sizeof(IdxTimed) == 56);
struct Functions {
    Byte (*update)(void*, const void*, IdxTimed);
    Byte (*load)(void*, const void*, const void*, int);
    Byte (*read)(void*, const void*, const void*, const void*, const void*);
    Fill fill_cuda, fill_rgba;
    void (*resolve)(void*, const void*);
    Byte (*sample)(void*, const void*, const void*);
    void (*integer)(unsigned, int*);
    void (*arrays)(unsigned, int, int);
    void (*elements)(unsigned, int, unsigned, const void*);
    void (*arrays_instanced)(unsigned, int, int, int);
    void (*elements_instanced)(unsigned, int, unsigned, const void*, int);
    void (*scope)(bool);
    void (*record)(unsigned, unsigned, const Byte*);
    void (*render)(std::int64_t, unsigned, bool);
    void (*prepare)(Byte*, bool);
    int (*validate)(unsigned, int);
    int (*transfer)(Byte*, const Byte*, int);
    void* (*ref)(const void*);
    void (*unref)(void**);
};
static_assert(sizeof(Functions) == 20 * sizeof(void*));
Functions fn{};
using Maps = void (*)(std::int64_t, const Byte**);
using Digest = Byte* (*)(const Byte*, std::size_t, Byte*);
struct MapHistory {
    Maps maps = nullptr;
    Digest sha256 = nullptr;
    Byte* records = nullptr;
    unsigned first = 0, count = 0, written = 0;
};
MapHistory history;

enum class Stage { idle, stitch, plane };
struct State {
    bool pending_plane = false, pending_pts = false;
    std::int64_t pts = 0;
    unsigned plane_program = 0, stitch_program = 0;
    Stage draw = Stage::idle, read = Stage::idle, fill = Stage::idle;
};
thread_local State state;
std::atomic<unsigned> stitched{0}, planes{0}, draws{0}, host_fills{0};

[[noreturn]] void fail(const char* reason) {
    std::fprintf(stderr, "X5 native draw: %s\n", reason);
    std::abort();
}

template<class T>
T get(const void* p, unsigned offset = 0) {
    T value;
    std::memcpy(&value, static_cast<const Byte*>(p) + offset, sizeof(value));
    return value;
}

Byte fill_frame(Fill original, void* object, const void* shared) {
    if (state.fill == Stage::idle) return original(object, shared);
    const bool plane = state.fill == Stage::plane;
    fn.prepare(get<Byte*>(shared), plane);
    (plane ? planes : stitched).fetch_add(1, std::memory_order_relaxed);
    return 1;
}

// Retain the first host AVBuffer so FFmpeg treats its planar data as
// shared. The SDK still owns an independent AVFrame and metadata per PTS.
struct CompatibilityPlanes {
    std::mutex mutex;
    void* buffer = nullptr;
    Byte* pixels[3]{};
    int pitches[3]{};
    unsigned reused = 0;

    void fill(Byte* frame) {
        std::lock_guard lock(mutex);
        auto* ref = get<void*>(frame, 0xe0);
        bool supported = get<Byte*>(frame, 0x60) == frame;
        for (unsigned i = 1; i < 8; ++i) {
            if (get<void*>(frame, 0xe0 + 8 * i)) supported = false;
            if (i >= 3 && get<void*>(frame, 8 * i)) supported = false;
        }
        if (!supported || (buffer && std::memcmp(frame + 0x40, pitches, sizeof(pitches)))) {
            fn.prepare(frame, false);
            return;
        }
        if (!buffer) {
            fn.prepare(frame, false);
            buffer = fn.ref(ref);
            if (!buffer) fail("retain intermediate planes");
            std::memcpy(pixels, frame, sizeof(pixels));
            std::memcpy(pitches, frame + 0x40, sizeof(pitches));
            return;
        }
        auto* replacement = fn.ref(buffer);
        if (!replacement) fail("reference intermediate planes");
        std::memcpy(frame + 0xe0, &replacement, sizeof(replacement));
        std::memcpy(frame, pixels, sizeof(pixels));
        fn.unref(&ref);
        ++reused;
    }
};
CompatibilityPlanes compatibility;

bool skip() {
    if (state.draw == Stage::idle) return false;
    draws.fetch_add(1, std::memory_order_relaxed);
    return true;
}
}  // namespace

extern "C" void x5_draw_configure(const Functions* functions) { fn = *functions; }

extern "C" void x5_draw_history(Maps maps, Digest sha256, Byte* records, unsigned first, unsigned count) {
    if (!maps || !sha256 || !records || first >= 12084 || !count || count > 12084 - first || history.maps)
        fail("invalid map history window");
    history = {maps, sha256, records, first, count, 0};
}

extern "C" unsigned x5_draw_history_count() { return history.written; }

extern "C" Byte x5_draw_update(void* object, const void* frames, IdxTimed time) {
    fn.scope(true);
    const auto result = fn.update(object, frames, time);
    fn.scope(false);
    if (result) {
        if (time.base != 60000 || !(time.pts >= 0 && time.pts <= 12083 * 1001) ||
            std::trunc(time.pts) != time.pts) fail("unexpected source time");
        state.pts = static_cast<std::int64_t>(time.pts);
        state.pending_pts = true;
    }
    return result;
}

extern "C" Byte x5_draw_load(void* object, const void* sample_ptr, const void* texture_ptr, int index) {
    const auto* sample = get<const Byte*>(sample_ptr);
    const auto* texture = get<const Byte*>(texture_ptr);
    const auto* frame = sample ? get<const Byte*>(sample, 16) : nullptr;
    const auto* begin = texture ? get<const Byte*>(texture, 8) : nullptr;
    const bool valid = frame && begin && get<const Byte*>(texture, 16) == begin + 16;
    unsigned y = 0, uv = 0;
    if (valid) {
        y = get<unsigned>(get<const Byte*>(begin), 8);
        uv = get<unsigned>(get<const Byte*>(begin, 8), 8);
    }
    const auto result = fn.load(object, sample_ptr, texture_ptr, index);
    if (result && valid) fn.record(y, uv, frame);
    return result;
}

// Frida listeners have a single opaque GumInvocationContext argument.
extern "C" void x5_draw_plane(void*) { state.pending_plane = true; }
extern "C" void x5_draw_enter(void*) {
    if (!state.pending_plane && !state.pending_pts) return;
    if (state.draw != Stage::idle) fail("nested render dispatch");
    int current = 0;
    fn.integer(0x8b8d, &current);  // GL_CURRENT_PROGRAM
    const unsigned program = current;
    if (std::exchange(state.pending_plane, false)) {
        if (!program || (program != state.plane_program && fn.validate(program, 1) != 1))
            fail("unrecognized plane shader");
        state.plane_program = program;
        state.draw = Stage::plane;
    } else {
        if (!program) return;
        if (program != state.stitch_program) {
            const auto result = fn.validate(program, 0);
            if (!result) return;  // unrelated GL pass, keep the timestamp
            if (result != 1) fail("unrecognized stitch shader");
            state.stitch_program = program;
        }
        state.pending_pts = false;
        fn.render(state.pts, program, true);
        if (history.maps) {
            // Hash the exact host maps while this draw still owns both sources.
            if (history.written >= history.count || state.pts != (history.first + history.written) * 1001)
                fail("map history PTS mismatch");
            const Byte* maps[2]{};
            history.maps(state.pts, maps);
            auto* digest = history.records + 64 * history.written;
            if (!history.sha256(maps[0], 320000, digest) || !history.sha256(maps[1], 80000, digest + 32))
                fail("map digest failed");
            ++history.written;
        }
        state.draw = Stage::stitch;
    }
}

extern "C" void x5_draw_leave(void*) {
    if (state.draw == Stage::idle) return;
    if (state.read != Stage::idle) fail("overlapping readbacks");
    state.read = std::exchange(state.draw, Stage::idle);
}

extern "C" void x5_draw_arrays(unsigned mode, int first, int count) {
    if (!skip()) fn.arrays(mode, first, count);
}
extern "C" void x5_draw_elements(unsigned mode, int count, unsigned type, const void* indices) {
    if (!skip()) fn.elements(mode, count, type, indices);
}
extern "C" void x5_draw_arrays_instanced(unsigned mode, int first, int count, int instances) {
    if (!skip()) fn.arrays_instanced(mode, first, count, instances);
}
extern "C" void x5_draw_elements_instanced(unsigned mode, int count, unsigned type, const void* indices, int instances) {
    if (!skip()) fn.elements_instanced(mode, count, type, indices, instances);
}

extern "C" Byte x5_draw_read(void* object, const void* pass, const void* parameters,
                             const void* sample, const void* callback) {
    if (state.read == Stage::idle) return fn.read(object, pass, parameters, sample, callback);
    const auto stage = std::exchange(state.read, Stage::idle);
    alignas(16) Byte resolved[48];
    std::memcpy(resolved, parameters, sizeof(resolved));
    fn.resolve(resolved, sample);
    state.fill = stage;
    const auto result = fn.sample(object, sample, resolved);
    state.fill = Stage::idle;
    return result;
}
extern "C" Byte x5_draw_cuda(void* object, const void* frame) {
    return fill_frame(fn.fill_cuda, object, frame);
}
extern "C" Byte x5_draw_rgba(void* object, const void* frame) {
    return fill_frame(fn.fill_rgba, object, frame);
}

// Only called at FillSample's compatibility readback. The real encoder
// consumes the separately rendered CUDA NV12, never these YUV420P planes.
extern "C" int x5_draw_transfer(Byte* target, const Byte* source, int flags) {
    if (state.fill != Stage::stitch) return fn.transfer(target, source, flags);
    if (flags || get<int>(source, 0x74) != 117 || get<int>(target, 0x74) != 0 ||
        !get<void*>(target, 0xe0)) fail("unexpected intermediate readback");
    if (get<int>(target, 0x68) != x5::output::width || get<int>(target, 0x6c) != x5::output::height)
        fail("unexpected intermediate dimensions");
    compatibility.fill(target);
    host_fills.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

extern "C" unsigned x5_draw_host_fills() { return host_fills.load(std::memory_order_relaxed); }

extern "C" unsigned x5_draw_release_planes() {
    std::lock_guard lock(compatibility.mutex);
    if (compatibility.buffer) fn.unref(&compatibility.buffer);
    return compatibility.reused;
}

extern "C" void x5_draw_counts(unsigned* out) {
    out[0] = stitched.load(std::memory_order_relaxed);
    out[1] = planes.load(std::memory_order_relaxed);
    out[2] = draws.load(std::memory_order_relaxed);
}
