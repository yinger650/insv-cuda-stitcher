// Probe NVENC's two partial restores at a real X5 H.264 packet boundary.
// The control encoders never iterate. A and B differ only at cut - 1.
#include "x5_nvenc_stats.hpp"
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

namespace {
using namespace x5_nvenc;
using Packet = std::vector<uint8_t>;
using Delta = std::array<int8_t, (width / 16) * (height / 16)>;

unsigned number(const char* text, unsigned minimum = 1, unsigned maximum = frame_count) {
    unsigned n;
    const auto end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || n < minimum || n > maximum)
        throw std::runtime_error("Invalid frame or macroblock number");
    return n;
}

struct Pixels {
    CUdeviceptr ptr{};
    std::ifstream source;
    Packet host = Packet(bytes);
    char** paths;

    explicit Pixels(char** files) : paths(files) {
        check(cuMemAlloc(&ptr, pitch * rows), "allocate X5 NV12");
    }
    void next() {
        if (!source.is_open() || source.peek() == EOF) {
            if (source.bad() || !*paths) throw std::runtime_error("Missing NV12 frame");
            if (source.is_open()) source.close();
            source.open(*paths++, std::ios::binary);
        }
        if (!source.read(reinterpret_cast<char*>(host.data()), bytes))
            throw std::runtime_error("Cannot read complete NV12 frame");
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = host.data();
        copy.srcPitch = width;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = ptr;
        copy.dstPitch = pitch;
        copy.WidthInBytes = width;
        copy.Height = rows;
        check(cuMemcpy2D(&copy), "upload NV12 frame");
    }
    ~Pixels() { cuMemFree(ptr); }
};

struct Match {
    unsigned hits = 0, idrs = 0;
    int first = -1;
    void add(bool same, unsigned i) {
        hits += same;
        idrs += same && i % 60 == 0;
        if (!same && first < 0) first = static_cast<int>(i);
    }
};

struct Trial {
    Encoder encoder;
    std::unique_ptr<Encoder::BlockStats> blocks;
    Packet out;
    Match a, b;

    void open(CUcontext ctx, bool stats) {
        if (stats) blocks = std::make_unique<Encoder::BlockStats>();
        encoder.open(ctx, [&](NV_ENC_INITIALIZE_PARAMS& init) {
            if (stats) enable_block_stats(encoder, init);
            NV_ENC_CAPS_PARAM caps{};
            caps.version = NV_ENC_CAPS_PARAM_VER;
            caps.capsToQuery = NV_ENC_CAPS_DISABLE_ENC_STATE_ADVANCE;
            int enabled = 0;
            check(encoder.api.nvEncGetEncodeCaps(encoder.handle, init.encodeGUID, &caps, &enabled),
                  "query iterative encoding");
            if (!enabled) throw std::runtime_error("H.264 iterative encoding unavailable");
            init.numStateBuffers = 2;
            init.encodeConfig->rcParams.qpMapMode = NV_ENC_QP_MAP_DELTA;
        });
    }
    void encode(CUdeviceptr input, unsigned i, Delta& map, int slot = -1) {
        encoder.submit(input, i, [&](NV_ENC_PIC_PARAMS& pic) {
            pic.frameIdx = i;
            // With delta maps enabled, send explicit zeros even for ordinary
            // frames. Omitting the map can change output on buffer reuse.
            pic.qpDeltaMap = map.data();
            pic.qpDeltaMapSize = map.size();
            if (slot >= 0) {
                pic.stateBufferIdx = slot;
                pic.encodePicFlags = NV_ENC_PIC_FLAG_DISABLE_ENC_STATE_ADVANCE;
            }
        });
        encoder.receive([&](const void* data, unsigned n, unsigned ordinal) {
            if (ordinal != i) throw std::runtime_error("Wrong output ordinal");
            const auto first = static_cast<const uint8_t*>(data);
            out.assign(first, first + n);
        }, blocks.get());
    }
    void restore(unsigned slot, NV_ENC_STATE_RESTORE_TYPE type) {
        NV_ENC_RESTORE_ENCODER_STATE_PARAMS state{};
        state.version = NV_ENC_RESTORE_ENCODER_STATE_PARAMS_VER;
        state.bufferIdx = slot;
        state.state = type;
        check(encoder.api.nvEncRestoreEncoderState(encoder.handle, &state), "restore state");
    }
};

void probe(CUcontext ctx, const char* reference, unsigned cut, unsigned count, char** paths, int first, int block) {
    Pixels pixels(paths);
    std::ifstream stream(reference, std::ios::binary);
    Packet ref;
    Delta maps[2]{};
    if (block < 0) maps[1].fill(10);
    else maps[1].at(block) = 10;
    // Index 0 and 1 are uninterrupted controls. The last four labels
    // select ENCODE then RATE_CONTROL, with the slot always named by input.
    const char* names[] = {"A", "B", "fullA", "fullB", "AA", "AB", "BA", "BB"};
    std::array<Trial, 8> runs;
    for (auto& run : runs) run.open(ctx, block >= 0);
    for (unsigned i = 0; i < cut + count; ++i) {
        pixels.next();
        uint32_t size;
        if (!stream.read(reinterpret_cast<char*>(&size), sizeof size) || !size || size > bytes * 2)
            throw std::runtime_error("Expected length-prefixed reference packets from frame zero");
        ref.resize(size);
        if (!stream.read(reinterpret_cast<char*>(ref.data()), size))
            throw std::runtime_error("Truncated reference");
        for (unsigned j = 0; j < runs.size(); ++j) {
            auto& run = runs[j];
            if (i == cut - 1 && j >= 2) {
                for (int slot : {first, 1 - first}) {
                    run.encode(pixels.ptr, i, maps[slot], slot);
                    if (run.out != runs[slot].out)
                        throw std::runtime_error("Trial packet does not match its single-pass control");
                }
                if (j < 4) {
                    run.restore(j - 2, NV_ENC_STATE_RESTORE_FULL);
                } else {
                    run.restore(names[j][0] - 'A', NV_ENC_STATE_RESTORE_ENCODE);
                    run.restore(names[j][1] - 'A', NV_ENC_STATE_RESTORE_RATE_CONTROL);
                }
                continue;
            }
            run.encode(pixels.ptr, i, maps[i == cut - 1 && j == 1]);
            if ((j == 0 || i < cut - 1) && run.out != ref)
                throw std::runtime_error("SDK packet mismatch at " + std::to_string(i));
        }
        if (i == cut - 1 && runs[0].out == runs[1].out)
            throw std::runtime_error("Trial did not perturb the packet");
        if (block >= 0 && i >= cut - 1 && i < cut + 4) {
            // On the trial picture only the two uninterrupted controls
            // have a well-defined output independent of the slot order.
            for (unsigned j = 1; j < (i < cut ? 2 : runs.size()); ++j) {
                const BlockDiff diff(*runs[0].blocks, *runs[j].blocks);
                std::fprintf(stderr, "%s,%s,%d,%u,%d,%u,%u,%u,%d\n",
                             first ? "BA" : "AB", names[j], block, i, runs[0].out == runs[j].out,
                             diff.qp, diff.bits, diff.satd, diff.first);
            }
        }
        if (i >= cut) {
            for (unsigned j = 0; j < runs.size(); ++j) {
                auto& run = runs[j];
                run.a.add(run.out == runs[0].out, i);
                run.b.add(run.out == runs[1].out, i);
                if (((j == 2 || j == 4) && run.out != runs[0].out) ||
                    ((j == 3 || j == 7) && run.out != runs[1].out))
                    throw std::runtime_error("Restore disagrees with control at " + std::to_string(i));
            }
        }
    }
    if (block < 0 && runs[1].a.first < 0) throw std::runtime_error("Uninformative window, both controls agree");
    for (unsigned j = 0; j < runs.size(); ++j) {
        auto& run = runs[j];
        run.encoder.flush();
        run.encoder.close();
        std::printf("%s,%s,%u,%u,%u,%u,%d,%u,%u,%d\n", first ? "BA" : "AB", names[j],
                    cut, count, run.a.hits, run.a.idrs, run.a.first, run.b.hits, run.b.idrs, run.b.first);
    }
}
} // namespace

int main(int argc, char** argv) try {
    int block = -1;
    if (argc >= 3 && !std::strcmp(argv[1], "--delta-block")) {
        block = int(number(argv[2], 0, Delta{}.size() - 1));
        argc -= 2;
        argv += 2;
    }
    if (argc < 5) throw std::runtime_error("usage: verify_restore [--delta-block N] AVPACKETS CUT COUNT NV12_FILE [...]");
    const unsigned cut = number(argv[2]), count = number(argv[3]);
    if (cut + count > frame_count) throw std::runtime_error("Window outside X5 timeline");
    check(cuInit(0), "initialize CUDA");
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx, 0), "retain primary context");
    check(cuCtxSetCurrent(ctx), "bind context");
    std::puts("order,restore,cut,count,matchA,idrA,firstDiffA,matchB,idrB,firstDiffB");
    if (block >= 0) std::fputs("order,restore,block,frame,same,qpDiff,bitsDiff,satdDiff,firstBlock\n", stderr);
    for (int first : {0, 1}) probe(ctx, argv[1], cut, count, argv + 4, first, block);
    if (std::fflush(stdout) || std::ferror(stdout) || std::fflush(stderr) || std::ferror(stderr))
        throw std::runtime_error("Write restore results");
    check(cuDevicePrimaryCtxRelease(0), "release primary context");
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
