#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "seam_luma_chunk.hpp"
#include "seam_luma_stream.hpp"

namespace {
struct IdxTimed {
    uint64_t index_and_padding;
    double pts;
    int64_t timebase;
};
static_assert(sizeof(IdxTimed) == 24);
using Process = bool (*)(void*, const void*, IdxTimed, void*, bool);
using GetMap = void (*)(void*, uint8_t, void*, void*, void*, void*, void*);
using CopyMat = void (*)(void*, const void*);
using AssignMat = void* (*)(void*, const void*);
using DestroyMat = void (*)(void*);
using WrapMat = void (*)(void*, int, int, int, void*, size_t);
using MatchIntensity = void (*)(const void*, void*, void*, const void*);
struct SavedMap {
    alignas(16) std::byte header[96]; // SDK cv::Mat, holding a reference to the bootstrap map.
    bool present;
};
constexpr int width = 60;
constexpr int height = 1080;
constexpr int timebase = 60000;
constexpr int ticks_per_frame = 1001;
static_assert(width * height == x5::seam_strip_bytes);
std::FILE* luma;
int archive_start;
std::array<std::string, 2> pipe_paths;
std::array<std::FILE*, 2> pipes;
struct ChunkInput { std::string path; unsigned count; };
std::vector<ChunkInput> chunks;
std::unique_ptr<x5::SeamChunk> current_chunk;
size_t chunk_index;
unsigned chunk_start;
Process original_process;
int source_frames;
int strips_read;
int processed_frames;
double elapsed_ms;
double pipe_read_ms;
GetMap original_get_map;
CopyMat copy_mat;
AssignMat assign_mat;
DestroyMat destroy_mat;
std::array<SavedMap, 3> saved_maps;
int replay_frame = -1;
int reused_map_calls;
WrapMat wrap_intensity_mat;
DestroyMat destroy_intensity_mat;
MatchIntensity original_match_intensity;
const void* intensity_call_return;
unsigned intensity_workers;

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "X5 seam luma replay: %s\n", message);
    std::abort();
}

void close_input(std::FILE* input) {
    if (std::fgetc(input) != EOF || std::ferror(input)) fail("unexpected trailing data in luma input");
    std::fclose(input);
}

void read_chunk(unsigned frame, unsigned side, unsigned char* destination) {
    try {
        if (chunk_index >= chunks.size()) fail("unexpected seam chunk frame");
        const auto& entry = chunks[chunk_index];
        if (!current_chunk) current_chunk = std::make_unique<x5::SeamChunk>(entry.path.c_str(), entry.count);
        current_chunk->read(frame - chunk_start, side, int64_t{frame} * ticks_per_frame, destination);
        if (side == 1 && frame + 1 == chunk_start + entry.count) {
            current_chunk.reset();
            if (unlink(entry.path.c_str())) fail("remove consumed seam chunk");
            chunk_start += entry.count;
            ++chunk_index;
        }
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

void read_strip(int frame, unsigned side, uint8_t* destination) {
    if (luma) {
        if (std::fread(destination, 1, x5::seam_strip_bytes, luma) != x5::seam_strip_bytes) {
            fail("truncated luma archive");
        }
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    if (!chunks.empty()) {
        read_chunk(frame, side, destination);
    } else {
        auto* input = pipes[side];
        x5::SeamStripHeader header{};
        if (std::fread(&header, sizeof(header), 1, input) != 1) fail("missing seam strip header");
        if (header.pts != int64_t{frame} * ticks_per_frame || header.side != side || header.reserved) {
            fail("unexpected PTS or lens in seam stream");
        }
        if (std::fread(destination, 1, x5::seam_strip_bytes, input) != x5::seam_strip_bytes) {
            fail("truncated seam strip");
        }
    }
    pipe_read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}

uint8_t* strip_pixels(void* header) {
    const auto* matrix = static_cast<const uint8_t*>(header);
    if ((*reinterpret_cast<const uint32_t*>(matrix) & 4095) != 0 ||
        *reinterpret_cast<const int*>(matrix + 8) != height ||
        *reinterpret_cast<const int*>(matrix + 12) != width ||
        **reinterpret_cast<const size_t* const*>(matrix + 72) != width) {
        fail("unexpected seam matrix layout");
    }
    auto* pixels = *reinterpret_cast<uint8_t* const*>(matrix + 16);
    if (!pixels) fail("missing seam matrix data");
    return pixels;
}

struct IntensityRect { int x, y, width, height; };
using IntensityGrid = std::vector<std::vector<IntensityRect>>;
static_assert(sizeof(IntensityRect) == 16 && sizeof(IntensityGrid) == 24);
constexpr size_t intensity_scale_offset = 0x216c;
using LumaPair = std::array<std::array<uint8_t, x5::seam_strip_bytes>, 2>;

// Immutable matching geometry shared by archive replay and live CUDA prefetch.
class IntensityCalibration {
public:
    IntensityCalibration(const void* blender, const void* rows) {
        const auto* settings = static_cast<const uint8_t*>(blender);
        std::memcpy(calibration_.data() + intensity_scale_offset, settings + intensity_scale_offset, sizeof(float));
        // The version-checked SDK uses the same vector ABI and Rect layout.
        const auto& grid = *static_cast<const IntensityGrid*>(rows);
        if (grid.size() != height / 2 || scale() != 0.5f) fail("unexpected X5 intensity calibration");
        grid_ = grid;
    }

    bool matches(const void* blender, const void* rows) const {
        const auto* settings = static_cast<const uint8_t*>(blender);
        float current_scale;
        std::memcpy(&current_scale, settings + intensity_scale_offset, sizeof(float));
        const auto& grid = *static_cast<const IntensityGrid*>(rows);
        if (current_scale != scale() || grid.size() != grid_.size()) return false;
        for (size_t row = 0; row < grid.size(); ++row) {
            if (grid[row].size() != grid_[row].size() ||
                (!grid[row].empty() &&
                 std::memcmp(grid[row].data(), grid_[row].data(), grid[row].size() * sizeof(IntensityRect)))) {
                return false;
            }
        }
        return true;
    }

    void correct(uint8_t* left, uint8_t* right) const {
        const std::array<uint8_t*, 2> data{left, right};
        std::array<SavedMap, 2> views{};
        for (unsigned side = 0; side < 2; ++side) {
            wrap_intensity_mat(views[side].header, height, width, 0, data[side], width);
        }
        original_match_intensity(calibration_.data(), views[0].header, views[1].header, &grid_);
        for (unsigned side = 0; side < 2; ++side) {
            const auto* pixels = strip_pixels(views[side].header);
            if (pixels != data[side]) {
                std::memcpy(data[side], pixels, x5::seam_strip_bytes);
            }
            destroy_intensity_mat(views[side].header);
        }
    }

private:
    float scale() const {
        float value;
        std::memcpy(&value, calibration_.data() + intensity_scale_offset, sizeof(value));
        return value;
    }

    alignas(16) std::array<uint8_t, intensity_scale_offset + sizeof(float)> calibration_{};
    IntensityGrid grid_;
};

using TakeMatch = bool (*)(uint8_t*, uint8_t*);
TakeMatch take_live_match;
std::unique_ptr<IntensityCalibration> live_calibration;
std::atomic<bool> live_ready{false};
unsigned live_calls, live_used;

// One reader advances the archive or streams in PTS order. Workers own
// separate slots while matching, and the FDS thread releases them in order.
class IntensityPrefetch {
public:
    IntensityPrefetch(const void* blender, const void* rows, unsigned workers, int frames)
        : frames_(frames), slots_(2 * workers + 2), geometry_(blender, rows) {
        matchers_.reserve(workers);
        for (unsigned i = 0; i < workers; ++i) matchers_.emplace_back(&IntensityPrefetch::match, this);
        reader_ = std::thread(&IntensityPrefetch::load, this);
    }

    const LumaPair& raw(int frame) {
        const auto begin = std::chrono::steady_clock::now();
        std::unique_lock lock(mutex_);
        auto& slot = slots_[frame % slots_.size()];
        ready_.wait(lock, [&] { return slot.completed_frame == frame; });
        wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        return slot.raw;
    }

    void apply(int frame, const void* blender, void* left, void* right, const void* rows) {
        auto& slot = slots_[frame % slots_.size()];
        if (!geometry_.matches(blender, rows)) fail("intensity calibration changed");
        std::memcpy(strip_pixels(left), slot.matched[0].data(), x5::seam_strip_bytes);
        std::memcpy(strip_pixels(right), slot.matched[1].data(), x5::seam_strip_bytes);
        {
            std::lock_guard lock(mutex_);
            if (frame != consumed + 1 || frame != slot.completed_frame) fail("out-of-order intensity result");
            consumed = frame;
        }
        room_.notify_one();
    }

    void finish() {
        reader_.join();
        for (auto& thread : matchers_) thread.join();
    }

    int consumed = 0;
    double wait_ms = 0;

private:
    struct Slot { LumaPair raw, matched; int completed_frame = -1; };

    void load() {
        for (int frame = 1; frame < frames_; ++frame) {
            auto& slot = slots_[frame % slots_.size()];
            {
                std::unique_lock lock(mutex_);
                room_.wait(lock, [&] { return static_cast<size_t>(frame - consumed) <= slots_.size(); });
            }
            for (unsigned side = 0; side < 2; ++side) read_strip(frame, side, slot.raw[side].data());
            {
                std::lock_guard lock(mutex_);
                loaded_until_ = frame;
            }
            loaded_.notify_one();
        }
        loaded_.notify_all();
    }

    void match() {
        for (;;) {
            int frame;
            {
                std::unique_lock lock(mutex_);
                loaded_.wait(lock, [&] { return next_job_ <= loaded_until_ || next_job_ == frames_; });
                if (next_job_ == frames_) return;
                frame = next_job_++;
            }
            auto& slot = slots_[frame % slots_.size()];
            slot.matched = slot.raw;
            geometry_.correct(slot.matched[0].data(), slot.matched[1].data());
            {
                std::lock_guard lock(mutex_);
                slot.completed_frame = frame;
                if (next_job_ == frames_) loaded_.notify_all();
            }
            ready_.notify_one();
        }
    }

    const int frames_;
    std::vector<Slot> slots_;
    const IntensityCalibration geometry_;
    std::mutex mutex_;
    std::condition_variable room_, loaded_, ready_;
    int loaded_until_ = 0, next_job_ = 1;
    std::thread reader_;
    std::vector<std::thread> matchers_;
};

std::unique_ptr<IntensityPrefetch> intensity;
int matched_frames;
double intensity_wait_ms;

// MediaSDK 3.1.5, erodeBeltMasksUsingFovTable called by updateLineMask.
// In this layout both masks alias one 8-bit plane. Only skip erosion if a
// prior SDK call left that exact input unchanged. Keep the caller's AND
// operation and cv::Mat reference updates on every frame.
using ErodeMasks = void (*)(const uint8_t*, void*, const void*, int);
ErodeMasks original_erode;
const void* erode_call_return;
unsigned erode_calls, erode_hits;

template<class T>
T load_field(const void* base, size_t offset) {
    T value;
    std::memcpy(&value, static_cast<const uint8_t*>(base) + offset, sizeof(value));
    return value;
}

const uint8_t* vector_data(const void* header, size_t bytes) {
    const auto begin = load_field<uintptr_t>(header, 0);
    const auto end = load_field<uintptr_t>(header, 8);
    return begin && end >= begin && end - begin == bytes ? reinterpret_cast<const uint8_t*>(begin) : nullptr;
}

const uint8_t* mat_data(const uint8_t* header, int type, size_t pitch) {
    const auto* step = load_field<const size_t*>(header, 72);
    if (!step || *step != pitch || (load_field<unsigned>(header, 0) & 4095) != unsigned(type) ||
        load_field<int>(header, 8) != height || load_field<int>(header, 12) != width) return nullptr;
    return load_field<const uint8_t*>(header, 16);
}

struct MaskInputs {
    const uint8_t* mask;
    std::array<const uint8_t*, 2> maps;
    std::array<uint8_t, 16 + 4 * 8 + 24 + 48 + 8 + 20> settings;

    bool read(const uint8_t* blender, const void* masks, const void* ranges, int margin) {
        constexpr int roi[] = {0, 0, width, height};
        if (masks != blender + 0x1f18 || margin != 0 || load_field<int>(blender, 0x530) != 0 ||
            load_field<int>(blender, 0x24) != 2 || std::memcmp(blender + 0x434, roi, sizeof(roi))) return false;
        const auto* pair = vector_data(masks, 192);
        if (!pair) return false;
        mask = mat_data(pair, 0, width);
        if (!mask || mat_data(pair + 96, 0, width) != mask) return false;
        maps = {mat_data(blender + 0x8f8, 13, width * 8), mat_data(blender + 0x958, 13, width * 8)};
        if (!maps[0] || !maps[1]) return false;

        size_t used = 0;
        auto append = [&](const void* header, size_t bytes) {
            const auto* p = vector_data(header, bytes);
            if (!p || bytes > settings.size() - used) return false;
            std::memcpy(settings.data() + used, p, bytes);
            used += bytes;
            return true;
        };
        // Two scan ranges, calibrated lens centers and dimensions, followed
        // by each lens's angle/radius pairs and interpolation slopes.
        const auto* radii = vector_data(blender + 0x2188, 48);
        const auto* slopes = vector_data(blender + 0x21a0, 48);
        return radii && slopes && append(ranges, 16) && append(blender + 0x250, 8) &&
               append(blender + 0x268, 8) && append(blender + 0x2e0, 8) && append(blender + 0x2f8, 8) &&
               append(radii, 24) && append(radii + 24, 48) && append(slopes, 8) && append(slopes + 24, 20) &&
               used == settings.size();
    }
};

struct MaskCache {
    bool valid = false;
    decltype(MaskInputs::settings) settings;
    std::array<uint8_t, width * height> mask;
    std::array<std::array<uint8_t, width * height * 8>, 2> maps;

    bool matches(const MaskInputs& input) const {
        return valid && settings == input.settings && !std::memcmp(mask.data(), input.mask, mask.size()) &&
               !std::memcmp(maps[0].data(), input.maps[0], maps[0].size()) &&
               !std::memcmp(maps[1].data(), input.maps[1], maps[1].size());
    }
};
MaskCache mask_cache;
}

extern "C" void x5_replay_configure_erosion(ErodeMasks original, const void* call_return) {
    original_erode = original;
    erode_call_return = call_return;
}

extern "C" void x5_replay_erode(const uint8_t* blender, void* masks, const void* ranges, int margin) {
    if (__builtin_return_address(0) != erode_call_return || (!take_live_match && replay_frame <= 0)) {
        original_erode(blender, masks, ranges, margin);
        return;
    }
    ++erode_calls;
    MaskInputs input;
    if (!input.read(blender, masks, ranges, margin)) {
        mask_cache.valid = false;
        original_erode(blender, masks, ranges, margin);
        return;
    }
    if (mask_cache.matches(input)) {
        ++erode_hits;
        return;
    }
    mask_cache.valid = false;
    mask_cache.settings = input.settings;
    std::memcpy(mask_cache.mask.data(), input.mask, mask_cache.mask.size());
    for (unsigned i = 0; i < 2; ++i) {
        std::memcpy(mask_cache.maps[i].data(), input.maps[i], mask_cache.maps[i].size());
    }
    original_erode(blender, masks, ranges, margin);
    mask_cache.valid = !std::memcmp(mask_cache.mask.data(), input.mask, mask_cache.mask.size());
}

extern "C" void x5_replay_erosion_counts(unsigned* counts) {
    counts[0] = erode_calls;
    counts[1] = erode_hits;
}

// Native call site for the checkpoint recorder to observe the current source time.
extern "C" [[gnu::noinline, gnu::patchable_function_entry(16)]] void x5_replay_mark(int64_t pts) {
    asm volatile("" : : "r"(pts) : "memory");
}

extern "C" bool x5_replay_register(const void*, void*, int plane, int pitch) {
    if (plane != 0 || pitch != 0) fail("expected an SDK luma plane registration");
    return true;
}

extern "C" void x5_replay_remap(const void*, void* matrix) {
    // The same wrapper serves both remap calls. Replay preserves their execution order.
    auto* destination = strip_pixels(matrix);
    const int frame = strips_read / 2;
    const unsigned side = strips_read % 2;
    if (intensity_workers && frame != replay_frame) fail("unexpected seam remap order during intensity prefetch");
    if (intensity && frame > 0) {
        std::memcpy(destination, intensity->raw(frame)[side].data(), x5::seam_strip_bytes);
    } else {
        if (intensity_workers && frame > 0) fail("intensity prefetch was not initialized");
        read_strip(frame, side, destination);
    }
    ++strips_read;
}

extern "C" void x5_replay_configure_intensity(MatchIntensity original, WrapMat wrap, DestroyMat destroy,
                                               const void* call_return, unsigned workers) {
    original_match_intensity = original;
    wrap_intensity_mat = wrap;
    destroy_intensity_mat = destroy;
    intensity_call_return = call_return;
    intensity_workers = workers;
}

extern "C" void x5_configure_live_intensity(TakeMatch take) { take_live_match = take; }

extern "C" bool x5_correct_live_pair(uint8_t* left, uint8_t* right) {
    if (!live_ready.load(std::memory_order_acquire)) return false;
    live_calibration->correct(left, right);
    return true;
}

extern "C" void x5_live_intensity_counts(unsigned* counts) {
    counts[0] = live_calls;
    counts[1] = live_used;
}

extern "C" void x5_replay_match_intensity(const void* blender, void* left, void* right, const void* rows) {
    if (__builtin_return_address(0) != intensity_call_return) {
        original_match_intensity(blender, left, right, rows);
        return;
    }
    if (take_live_match) {
        ++live_calls;
        if (!live_calibration) {
            original_match_intensity(blender, left, right, rows);
            live_calibration = std::make_unique<IntensityCalibration>(blender, rows);
            live_ready.store(true, std::memory_order_release);
        } else if (live_calibration->matches(blender, rows) &&
                   take_live_match(strip_pixels(left), strip_pixels(right))) {
            ++live_used;
        } else {
            original_match_intensity(blender, left, right, rows);
        }
        return;
    }
    if (replay_frame <= 0) {
        original_match_intensity(blender, left, right, rows);
        if (replay_frame == 0 && source_frames > 1) {
            if (intensity || strips_read != 2) fail("unexpected intensity bootstrap call");
            const auto workers = std::min(intensity_workers, static_cast<unsigned>(source_frames - 1));
            intensity = std::make_unique<IntensityPrefetch>(blender, rows, workers, source_frames);
        }
        return;
    }
    if (!intensity || strips_read != 2 * (replay_frame + 1)) fail("unexpected intensity call order");
    intensity->apply(replay_frame, blender, left, right, rows);
}

extern "C" void x5_replay_configure(Process process, const char* path, int count) {
    original_process = process;
    source_frames = count;
    luma = std::fopen(path, "rb");
    if (!luma) fail("cannot open luma archive");
}

extern "C" void x5_replay_seek(int first) {
    if (!luma || processed_frames || first <= 0 || first % 30 ||
        std::fseek(luma, static_cast<long>(first) * 2 * x5::seam_strip_bytes, SEEK_SET))
        fail("invalid luma archive start");
    archive_start = first;
}

extern "C" void x5_replay_configure_streams(Process process, const char* left, const char* right, int count) {
    original_process = process;
    source_frames = count;
    pipe_paths = {left, right};
}

extern "C" void x5_replay_configure_chunks(Process process, const char* const* paths, const unsigned* counts,
                                           unsigned length, int count) {
    original_process = process;
    source_frames = count;
    unsigned total = 0;
    for (unsigned i = 0; i < length; ++i) {
        if (!counts[i] || counts[i] > static_cast<unsigned>(count) - total) fail("invalid seam chunk lengths");
        total += counts[i];
        chunks.push_back({paths[i], counts[i]});
    }
    if (total != static_cast<unsigned>(count)) fail("incomplete seam chunk coverage");
}

extern "C" void x5_replay_configure_maps(GetMap get_map, CopyMat copy, AssignMat assign, DestroyMat destroy) {
    original_get_map = get_map;
    copy_mat = copy;
    assign_mat = assign;
    destroy_mat = destroy;
}

extern "C" void x5_replay_get_map(void* stitcher, uint8_t merge, void* left, void* right, void* alpha,
                                void* timer, void* state) {
    if (replay_frame <= 0) {
        original_get_map(stitcher, merge, left, right, alpha, timer, state);
        if (replay_frame < 0) return;
    }

    // Checkpoint replay consumes the FDS state and discards these stitch outputs.
    const std::array<void*, 3> outputs{left, right, alpha};
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto& saved = saved_maps[i];
        if (replay_frame == 0) {
            saved.present = outputs[i] != nullptr;
            if (saved.present) copy_mat(saved.header, outputs[i]);
        } else {
            if (saved.present != (outputs[i] != nullptr)) fail("unexpected map output set");
            if (saved.present) assign_mat(outputs[i], saved.header);
        }
    }
    if (replay_frame > 0) ++reused_map_calls;
}

extern "C" int x5_replay_reused_maps() {
    return reused_map_calls;
}

// MediaSDK 3.1.5 StitcherImpl::Process ABI. The SDK creates its original
// context from the first decoded pair. Only the seam luma and source time
// advance in later calls, and the exporter discards the result.
extern "C" bool x5_replay_process(void* stitcher, const void* context, IdxTimed time, void* result, bool mode) {
    if (processed_frames || time.pts != 0 || time.timebase != timebase) fail("unexpected bootstrap call");
    const auto begin = std::chrono::steady_clock::now();
    if (!luma && chunks.empty()) {
        for (unsigned side = 0; side < pipes.size(); ++side) {
            pipes[side] = std::fopen(pipe_paths[side].c_str(), "rb");
            if (!pipes[side]) fail("cannot open seam luma pipe");
        }
    }
    for (int frame = 0; frame < source_frames; ++frame) {
        replay_frame = frame;
        const int64_t pts = int64_t{frame} * ticks_per_frame;
        time.pts = static_cast<double>(pts + int64_t{archive_start} * ticks_per_frame);
        x5_replay_mark(pts);
        if (!original_process(stitcher, context, time, result, mode)) fail("SDK rejected replay");
        if (strips_read != 2 * (frame + 1)) fail("incorrect seam strip count");
        if (intensity_workers && frame > 0 && (!intensity || intensity->consumed != frame)) {
            fail("SDK did not consume the matched intensity pair");
        }
    }
    if (intensity) {
        intensity->finish();
        matched_frames = intensity->consumed;
        intensity_wait_ms = intensity->wait_ms;
        intensity.reset();
    }
    replay_frame = -1;
    if (original_get_map) {
        for (auto& saved : saved_maps) {
            if (saved.present) destroy_mat(saved.header);
        }
    }
    x5_replay_mark(-1);
    if (archive_start) {
        // A resumed range can end before the last pair of the saved tape.
        const long bytes = static_cast<long>(archive_start + source_frames) * 2 * x5::seam_strip_bytes;
        if (std::ftell(luma) != bytes || std::ferror(luma)) fail("incomplete luma archive range");
        std::fclose(luma);
    } else if (luma) {
        close_input(luma);
    } else if (chunks.empty()) {
        for (auto* pipe : pipes) close_input(pipe);
    } else if (chunk_index != chunks.size()) {
        fail("incomplete seam chunk playback");
    }
    processed_frames = source_frames;
    elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return true;
}

extern "C" double x5_replay_pipe_read_ms() { return pipe_read_ms; }
extern "C" double x5_replay_intensity_result(int* frames) {
    *frames = matched_frames;
    return intensity_wait_ms;
}

extern "C" double x5_replay_result(int* counts) {
    counts[0] = processed_frames;
    counts[1] = strips_read;
    return elapsed_ms;
}
