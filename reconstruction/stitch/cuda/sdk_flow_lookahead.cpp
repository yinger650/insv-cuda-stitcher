// X5 continuous export only. After both blendFlow calls, the next DIS
// invocation can run in parallel with the current frame's sphere mapping.
#include <cuda.h>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace {
using Byte = unsigned char;
using Calc = void (*)(void*, void*, void*, void*, void*);
using Blend = void (*)(void*, void*, float);
using Wrap = void (*)(void*, int, int, int, void*, size_t);
using Destroy = void (*)(void*);
using Clock = std::chrono::steady_clock;
constexpr int frames = 12084, width = 60, height = 1080, pixels = width * height;
constexpr size_t flow_size = pixels * 8;
using Strips = std::array<Byte, 2 * pixels>;
using Flows = std::array<Byte, 2 * flow_size>;
struct Offer { int index = -1; Strips raw; };
struct Header { alignas(16) Byte bytes[96]; };

Calc calculate;
Blend blend;
Wrap wrap;
Destroy destroy;
void* solver;
Byte* blender;
CUcontext context;
std::mutex mutex;
std::condition_variable changed;
std::thread worker;
std::array<Offer, 16> queue;
// One extra slot holds the preceding frame's seed until the consumer
// checks it. The worker never writes into the SDK's current matrices.
struct alignas(64) Prediction {
    Strips strips;
    Flows unblended, blended;
};
std::array<Prediction, 5> ring;
Prediction& prediction(int frame) { return ring[frame % ring.size()]; }
int calls, blends;
int next_frame = 2, producing = 2;
bool seeded, requested, stop;
uint64_t ahead, ready, wait_ns;

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "X5 flow lookahead: %s\n", message);
    std::abort();
}
template<class T> T get(const void* p, size_t offset) {
    T value;
    std::memcpy(&value, static_cast<const Byte*>(p) + offset, sizeof(value));
    return value;
}
Byte* plane(void* mat, bool flow) {
    auto* step = get<size_t*>(mat, 72);
    auto* ptr = get<Byte*>(mat, 16);
    if (!ptr || !step || *step != size_t(width * (flow ? 8 : 1)) ||
        (get<int>(mat, 0) & 4095) != (flow ? 13 : 0) ||
        get<int>(mat, 8) != height || get<int>(mat, 12) != width)
        fail("unexpected matrix type or stride");
    return ptr;
}
Offer& offer(int frame) { return queue[frame % queue.size()]; }

void solve() {
    if (cuCtxPushCurrent(context) != CUDA_SUCCESS) fail("push CUDA context");
    std::unique_lock lock(mutex);
    for (;;) {
        changed.wait(lock, [] {
            return stop || (seeded && producing < frames && producing - next_frame < int(ring.size()) - 1 &&
                            offer(producing).index == producing);
        });
        if (stop) break;
        const int frame = producing;
        ahead += frame != next_frame || !requested;
        lock.unlock();
        auto& item = prediction(frame);
        auto& strips = item.strips;
        auto& result = item.unblended;
        strips = offer(frame).raw;
        result = prediction(frame - 1).blended;
        Header views[4];
        Byte* data[] = {strips.data(), strips.data() + pixels, result.data(), result.data() + flow_size};
        for (int i = 0; i < 4; ++i)
            wrap(views[i].bytes, height, width, i < 2 ? 0 : 13, data[i], i < 2 ? width : 8 * width);
        calculate(solver, views[0].bytes, views[1].bytes, views[2].bytes, views[3].bytes);
        for (int i = 0; i < 4; ++i) {
            auto* ptr = plane(views[i].bytes, i >= 2);
            if (ptr != data[i]) std::memcpy(data[i], ptr, i < 2 ? pixels : flow_size);
            destroy(views[i].bytes);
        }
        // blendFlow reads only the checked angular grid fields on this
        // SDK build. Keep the consumer's own blend calls for comparison.
        item.blended = result;
        for (int i = 0; i < 2; ++i) {
            wrap(views[i].bytes, height, width, 13, item.blended.data() + i * flow_size, width * 8);
            blend(blender, views[i].bytes, 2.f);
            destroy(views[i].bytes);
        }
        lock.lock();
        ++producing;
        changed.notify_all();
    }
    CUcontext previous;
    if (cuCtxPopCurrent(&previous) != CUDA_SUCCESS) fail("pop CUDA context");
}
} // namespace

extern "C" void x5_ahead_configure(Calc calc, Blend combine, Wrap construct, Destroy release) {
    calculate = calc;
    blend = combine;
    wrap = construct;
    destroy = release;
}

// Never depend on the prefetcher's progress. The stitch thread can supply
// both current strips on demand when their prediction did not arrive.
extern "C" void x5_ahead_offer(int64_t pts, const Byte* data) {
    if (pts < 0 || pts % 1001 || pts / 1001 >= frames) return;
    const int frame = pts / 1001;
    std::lock_guard lock(mutex);
    if (frame < next_frame || size_t(frame - next_frame) >= queue.size()) return;
    auto& slot = queue[frame % queue.size()];
    if (slot.index == frame) return;
    std::memcpy(slot.raw.data(), data, slot.raw.size());
    slot.index = frame;
    if (frame == producing) changed.notify_all();
}

extern "C" void x5_ahead_calc(void* object, void* left, void* right, void* forward, void* backward) {
    if (!calls) {
        solver = object;
        blender = static_cast<Byte*>(forward) - 0xc58;
    }
    if (object != solver || forward != blender + 0xc58 || backward != blender + 0xcb8 ||
        get<int>(blender, 0x3cc) != height || get<float>(blender, 0x3e0) != -200.f ||
        get<float>(blender, 0x3e4) != 200.f || get<int>(blender, 0x4e8) != calls || calls != blends)
        fail("unexpected solver, geometry or frame order");
    if (++calls <= 2) {
        calculate(object, left, right, forward, backward);
        if (calls == 2) {
            if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) fail("no CUDA context");
            worker = std::thread(solve);
        }
        return;
    }
    auto* a = plane(left, false);
    auto* b = plane(right, false);
    auto* f = plane(forward, true);
    auto* g = plane(backward, true);
    std::unique_lock lock(mutex);
    if (!seeded || next_frame != calls - 1) fail("missing previous blend");
    auto& slot = offer(next_frame);
    ready += producing > next_frame;
    requested = true;
    if (slot.index != next_frame) {
        std::memcpy(slot.raw.data(), a, pixels);
        std::memcpy(slot.raw.data() + pixels, b, pixels);
        slot.index = next_frame;
        changed.notify_all();
    } else if (std::memcmp(a, slot.raw.data(), pixels) || std::memcmp(b, slot.raw.data() + pixels, pixels)) {
        fail("predicted luminance differs");
    }
    const int frame = next_frame;
    if (producing == frame) {
        auto start = Clock::now();
        changed.wait(lock, [frame] { return producing > frame; });
        wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }
    lock.unlock();
    const auto& seed = prediction(frame - 1).blended;
    if (std::memcmp(f, seed.data(), flow_size) || std::memcmp(g, seed.data() + flow_size, flow_size))
        fail("previous blended flow changed");
    const auto& strips = prediction(frame).strips;
    const auto& result = prediction(frame).unblended;
    std::memcpy(a, strips.data(), pixels);
    std::memcpy(b, strips.data() + pixels, pixels);
    std::memcpy(f, result.data(), flow_size);
    std::memcpy(g, result.data() + flow_size, flow_size);
    lock.lock();
    ++next_frame;
    requested = false;
    changed.notify_all();
}

extern "C" void x5_ahead_blend(void* object, void* mat, float degrees) {
    if (object != blender || mat != blender + 0xcb8 || degrees != 2.f || blends + 1 != calls)
        fail("unexpected second blend");
    blend(object, mat, degrees);
    if (++blends != 2) return;
    auto& seed = prediction(1).blended;
    std::memcpy(seed.data(), plane(blender + 0xc58, true), flow_size);
    std::memcpy(seed.data() + flow_size, plane(blender + 0xcb8, true), flow_size);
    std::lock_guard lock(mutex);
    if (seeded || next_frame != blends) fail("duplicate blend");
    seeded = true;
    changed.notify_one();
}

extern "C" void x5_ahead_finish(uint64_t* counts) {
    {
        std::lock_guard lock(mutex);
        stop = true;
        changed.notify_all();
    }
    if (worker.joinable()) worker.join();
    counts[0] = calls;
    counts[1] = blends;
    counts[2] = ahead;
    counts[3] = ready;
    counts[4] = wait_ns;
}
