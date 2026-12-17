// Included by sdk_nv12_ipc.cpp. The verified SDK's FFmpeg entry point is
// shared by audio and video. Only the X5 video stream owns the digest worker.
namespace {
namespace encoder_dispatch {
constexpr unsigned count = 12085;
struct Sample {
    std::int64_t pts;
    unsigned ordinal;
    int width, height, format;
    unsigned render[15], draw[3], median, flow[2], pairs, splits;
    int status;
};
static_assert(sizeof(Sample) == 120);

using Counter = unsigned (*)();
using Counts = void (*)(unsigned*);
struct Hooks {
    int (*send)(void*, unsigned char*);
    void (*deliver)(unsigned char*, unsigned*);
    const unsigned char* (*readback)(const unsigned char*, void**);
    WaitReadback wait;
    Sha256 hash;
    RefBuffer ref;
    UnrefBuffer unref;
    const unsigned* skipped_inputs;
    const unsigned* skipped_intermediate;
    Counts seam, downloads;
    Counter events;
    Counts draw;
    Counter median;
    Counts flow;
    Counter pairs, splits;
};
static_assert(sizeof(Hooks) == 17 * sizeof(void*));
Hooks hooks{};
std::atomic<void*> video{nullptr};
std::unique_ptr<FrameDigests> digests;
std::vector<Sample> samples;
std::vector<unsigned char> hashes;
std::uint64_t times[3];
unsigned peak;
std::atomic<bool> drained{false};
} // namespace encoder_dispatch
} // namespace

extern "C" void x5_encoder_setup(const void* table, unsigned size) {
    using namespace encoder_dispatch;
    if (size != sizeof(hooks) || hooks.send) fail("encoder dispatch", "unexpected hook table");
    std::memcpy(&hooks, table, size);
    samples.reserve(count);
}

extern "C" int x5_encoder_send(void* codec, unsigned char* frame) {
    using namespace encoder_dispatch;
    if (!frame) {
        if (codec && codec == video.load() && digests) {
            hashes.resize(count * 32);
            peak = digests->finish(hashes.data(), times);
            digests.reset();
            drained.store(true);
        }
        return hooks.send(codec, frame);
    }
    const int w = field<int>(frame, 0x68), h = field<int>(frame, 0x6c);
    if (!w && !h && codec != video.load()) return hooks.send(codec, frame);
    if (!codec || w != width || h != height || field<int>(frame, 0x74) != 117 ||
        field<std::int64_t>(frame, 0x88) != static_cast<std::int64_t>(samples.size()) * 1001 ||
        samples.size() >= count) fail("encoder dispatch", "unexpected CUDA frame or PTS");
    if (samples.empty()) {
        video.store(codec);
        digests = std::make_unique<FrameDigests>(count, hooks.hash, hooks.ref, hooks.unref);
    }
    if (codec != video.load() || !digests) fail("encoder dispatch", "unexpected video stream");
    Sample& row = samples.emplace_back();
    row.ordinal = samples.size() - 1;
    row.pts = field<std::int64_t>(frame, 0x88);
    row.width = w;
    row.height = h;
    row.format = field<int>(frame, 0x74);
    hooks.deliver(frame, row.render);
    row.render[8] = __atomic_load_n(hooks.skipped_inputs, __ATOMIC_RELAXED);
    row.render[9] = __atomic_load_n(hooks.skipped_intermediate, __ATOMIC_RELAXED);
    hooks.seam(row.render + 10);
    hooks.downloads(row.render + 12);
    row.render[14] = hooks.events();
    hooks.draw(row.draw);
    row.median = hooks.median();
    hooks.flow(row.flow);
    row.pairs = hooks.pairs();
    row.splits = hooks.splits();
    void* surface = nullptr;
    const auto* pixels = hooks.readback(frame, &surface);
    if (!surface) fail("encoder dispatch", "missing pending readback");
    digests->submit(row.ordinal, frame, pixels, hooks.wait, surface);
    row.status = hooks.send(codec, frame);
    return row.status;
}

extern "C" unsigned x5_encoder_report(void* data, unsigned bytes, std::uint64_t* timings) {
    using namespace encoder_dispatch;
    if (!drained.load() || samples.size() != count || bytes != count * sizeof(Sample) + hashes.size())
        return 0;
    std::memcpy(data, samples.data(), count * sizeof(Sample));
    std::memcpy(static_cast<unsigned char*>(data) + count * sizeof(Sample), hashes.data(), hashes.size());
    std::memcpy(timings, times, sizeof(times));
    return peak;
}
