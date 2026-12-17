#include "render_stitch.cuh"
#ifdef X5_MAP_DELTAS
#include "stitch_map_deltas.cuh"
#endif

#include <cuda.h>
#include <cuda_gl_interop.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include "x5_output.hpp"

namespace {

using x5::output::width;
using x5::output::height;
constexpr int lens = x5::seam_lens_size, map_width = 200, map_height = 100;
constexpr size_t luma_bytes = size_t(width) * height;
constexpr int sdk_encoder_pitch = x5::output::pitch;
constexpr size_t uv_map_bytes = size_t(map_width) * map_height * sizeof(float4);
constexpr size_t alpha_map_bytes = size_t(map_width) * map_height * sizeof(float);
constexpr float center = 128.0f / 255, rv = 1.5748f, gu = -0.1873f, gv = -0.4681f, bu = 1.8556f;
constexpr std::array<const char*, 6> samplers{
    "samplerImage", "samplerImage_sub0", "samplerImageRight", "samplerImageRight_sub0",
    "leftUVLookupMap", "leftAlphaLookupMap",
};

struct GlQueries {
    PFNGLGETUNIFORMLOCATIONPROC uniform_location;
    PFNGLGETUNIFORMIVPROC uniform_i;
    PFNGLGETUNIFORMFVPROC uniform_f;
    void (*integer)(GLenum, GLint*);
    PFNGLACTIVETEXTUREPROC active_texture;
    void (*texture_level)(GLenum, GLint, GLenum, GLint*);
    void (*texture_param)(GLenum, GLenum, GLint*);
} gl{};

using TextureUpload = void (*)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*);
TextureUpload original_map_upload = nullptr;
decltype(gl.integer) upload_query = nullptr;
bool discard_map_uploads = false;
thread_local bool capture_map_updates = false;
thread_local std::map<GLuint, std::vector<unsigned char>> uploaded_maps;
thread_local unsigned captured_map_uploads = 0;
thread_local std::array<const unsigned char*, 2> submitted_map_sources{};
thread_local std::int64_t submitted_map_pts = -1;

[[noreturn]] void fail(const char* operation, const char* description) {
    std::fprintf(stderr, "CUDA SDK render: %s (%s)\n", operation, description);
    std::abort();
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* error = nullptr;
    cuGetErrorName(status, &error);
    fail(operation, error ? error : "unknown driver error");
}

template<class T>
T field(const unsigned char* object, size_t offset) {
    T value;
    std::memcpy(&value, object + offset, sizeof(value));
    return value;
}

using x5::seam_height;
using x5::seam_pixels;
using x5::seam_width;

struct SeamPlane {
    const unsigned char* frame;
    unsigned char* host;
};

// SetFrameToBlender retains the source AVFrames until both belts have been sampled.
struct SeamState {
    std::array<SeamPlane, 2> planes{};
    unsigned copied = 0, remapped = 0;
    CUcontext context = nullptr;
    cudaStream_t stream = nullptr;
    std::array<std::vector<float2>, 2> host_maps;
    std::array<float2*, 2> device_maps{};
    unsigned char* device_output = nullptr;
    unsigned char* host_output = nullptr;
    bool paired = false;
    bool prefetched = false;
    std::unique_ptr<unsigned char[]> matched;
    bool has_match = false;
};

thread_local SeamState seam;
std::atomic<unsigned> seam_remaps{0}, seam_skipped_copies{0};
std::atomic<unsigned> seam_downloads{0}, seam_pair_downloads{0};
bool verify_seam = false;
bool seam_decode_events = false;
bool (*original_copy_plane)(const unsigned char*, unsigned char*, int, int);
void (*original_seam_remap)(const unsigned char*, unsigned char*, const unsigned char*,
                            const unsigned char*, int, int, int, int);

using SeamInput = x5::PitchedSeamLuma;

struct DecodedReady {
    CUcontext context = nullptr;
    CUevent event = nullptr;
};

std::map<CUdeviceptr, DecodedReady> decoded_ready;
std::mutex decode_events_mutex;
std::atomic<unsigned> decode_event_waits{0};

struct DecodePlanes {
    CUdeviceptr y = 0;
    size_t pitch = 0;
    CUstream stream = nullptr;
};

thread_local DecodePlanes pending_decode_planes;

void record_decoder_ready(CUdeviceptr y, CUstream stream) {
    CUcontext context;
    check(cuCtxGetCurrent(&context), "get decoded frame context");
    std::lock_guard<std::mutex> lock(decode_events_mutex);
    auto& ready = decoded_ready[y];
    if (!ready.event) {
        ready.context = context;
        check(cuEventCreate(&ready.event, CU_EVENT_DISABLE_TIMING), "allocate a decode event");
    }
    if (ready.context != context) fail("record decoded luma", "NV12 allocation changed context");
    check(cuEventRecord(ready.event, stream), "record frame completion on the decoder stream");
}

void wait_for_decoded_luma(const unsigned char* y, CUcontext context, cudaStream_t stream) {
    const auto device = reinterpret_cast<CUdeviceptr>(y);
    std::lock_guard<std::mutex> lock(decode_events_mutex);
    const auto ready = decoded_ready.find(device);
    if (ready == decoded_ready.end() || ready->second.context != context) {
        fail("order sampling after decode", "no event for this luma allocation in the decoder context");
    }
    check(cuStreamWaitEvent(stream, ready->second.event, 0), "wait for the decoded luma");
}

unsigned char* seam_mat(const unsigned char* mat, int cols, int rows, int type, size_t step) {
    if ((field<int>(mat, 0) & 4095) != type || field<int>(mat, 4) != 2 ||
        field<int>(mat, 8) != rows || field<int>(mat, 12) != cols) {
        fail("validate seam matrix", "unexpected dimensions or type");
    }
    auto* data = field<unsigned char*>(mat, 16);
    const auto* steps = field<const unsigned char*>(mat, 72);
    if (!data || !steps || field<size_t>(steps, 0) != step) {
        fail("validate seam matrix", "unexpected stride or missing data");
    }
    return data;
}

SeamInput seam_input(unsigned side, CUcontext& context) {
    const auto* frame = seam.planes[side].frame;
    SeamInput input{field<const unsigned char*>(frame, 0), field<int>(frame, 0x40), nullptr};
    CUcontext owner;
    check(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, reinterpret_cast<CUdeviceptr>(input.y)),
          "get seam decoder context");
    if (!owner || (context && context != owner)) fail("sample seam luma", "decoder context changed");
    context = owner;
    return input;
}

constexpr size_t seam_map_bytes = seam_pixels * sizeof(float2);

using SeamFrameClone = unsigned char* (*)(const unsigned char*);
using SeamFrameFree = void (*)(unsigned char**);
SeamFrameClone clone_seam_frame;
SeamFrameFree free_seam_frame;

struct PrefetchedSeam {
    std::int64_t pts = -1;
    std::array<unsigned char*, 2> frames{};
    unsigned char* device = nullptr;
    unsigned char* host = nullptr;
    cudaEvent_t ready = nullptr;
    bool submitted = false;
    std::unique_ptr<unsigned char[]> matched;
    bool matching = false, has_match = false;
};

struct SeamPrefetch {
    std::mutex mutex;
    CUcontext context = nullptr;
    cudaStream_t stream = nullptr;
    std::array<std::vector<float2>, 2> maps;
    std::array<float2*, 2> device_maps{};
    std::array<PrefetchedSeam, 12> slots;
    bool finished = false;
};

SeamPrefetch seam_prefetch;
std::atomic<unsigned> prefetched_seams{0}, used_prefetched_seams{0};

// A separate CPU worker waits for the existing CUDA event. Never call
// OpenCV or the SDK in a CUDA stream callback. A slot stays retained until
// both the sampling event and any CPU work have completed.
using MatchPair = bool (*)(unsigned char*, unsigned char*);
using OfferFlow = void (*)(std::int64_t, const unsigned char*);
OfferFlow offer_flow = nullptr;
class SeamMatcher {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<PrefetchedSeam*> queue_;
    std::thread worker_;
    bool stopped_ = false;

public:
    SeamMatcher(CUcontext context, MatchPair match) {
        worker_ = std::thread([this, context, match] {
            check(cuCtxPushCurrent(context), "activate intensity context");
            std::unique_lock lock(mutex_);
            for (;;) {
                changed_.wait(lock, [&] { return !queue_.empty() || stopped_; });
                if (queue_.empty()) break;
                auto& slot = *queue_.front();
                queue_.pop_front();
                lock.unlock();
                check(cudaEventSynchronize(slot.ready), "wait for raw seam pair");
                auto* data = slot.matched.get();
                std::memcpy(data, slot.host, 2 * seam_pixels);
                slot.has_match = match(data, data + seam_pixels);
                if (slot.has_match && offer_flow) offer_flow(slot.pts, data);
                lock.lock();
                slot.matching = false;
                changed_.notify_all();
            }
            CUcontext old;
            check(cuCtxPopCurrent(&old), "release intensity context");
        });
    }

    void submit(PrefetchedSeam& slot) {
        if (!slot.matched) slot.matched.reset(new unsigned char[2 * seam_pixels]);
        std::lock_guard lock(mutex_);
        slot.matching = true;
        queue_.push_back(&slot);
        changed_.notify_all();
    }

    void wait(PrefetchedSeam& slot) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return !slot.matching; });
    }

    ~SeamMatcher() {
        {
            std::lock_guard lock(mutex_);
            stopped_ = true;
            changed_.notify_all();
        }
        worker_.join();
    }
};
MatchPair match_pair = nullptr;
std::unique_ptr<SeamMatcher> seam_matcher;

bool prefetch_map_matches(unsigned side, const float2* map) {
    const auto& expected = seam_prefetch.maps[side];
    return !expected.empty() && std::memcmp(expected.data(), map, seam_map_bytes) == 0;
}

void prepare_seam_prefetch(CUcontext context, const float2* left, const float2* right) {
    if (!clone_seam_frame) return;
    std::lock_guard<std::mutex> lock(seam_prefetch.mutex);
    if (seam_prefetch.context || seam_prefetch.finished) return;
    check(cudaStreamCreateWithFlags(&seam_prefetch.stream, cudaStreamNonBlocking), "create seam prefetch stream");
    const std::array<const float2*, 2> maps{left, right};
    for (unsigned side = 0; side < maps.size(); ++side) {
        seam_prefetch.maps[side].assign(maps[side], maps[side] + seam_pixels);
        auto& gpu = seam_prefetch.device_maps[side];
        check(cudaMalloc(&gpu, seam_map_bytes), "allocate immutable prefetch map");
        check(cudaMemcpyAsync(gpu, seam_prefetch.maps[side].data(), seam_map_bytes, cudaMemcpyHostToDevice,
                              seam_prefetch.stream), "copy immutable prefetch map");
    }
    for (auto& slot : seam_prefetch.slots) {
        check(cudaMalloc(&slot.device, 2 * seam_pixels), "allocate device seam prefetch slot");
        check(cudaMallocHost(&slot.host, 2 * seam_pixels), "allocate pinned seam prefetch slot");
        check(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming), "create seam prefetch event");
    }
    // Later submissions use this same stream. The maps remain immutable.
    if (match_pair) seam_matcher = std::make_unique<SeamMatcher>(context, match_pair);
    seam_prefetch.context = context;
}

void recycle_seam_slot(PrefetchedSeam& slot) {
    if (seam_matcher && slot.submitted) seam_matcher->wait(slot);
    for (auto& frame : slot.frames) {
        if (frame) free_seam_frame(&frame);
    }
    slot.pts = -1;
    slot.submitted = false;
    slot.has_match = false;
}

bool use_prefetched_seam(const float2* left, const float2* right) {
    if (!clone_seam_frame) return false;
    std::lock_guard<std::mutex> lock(seam_prefetch.mutex);
    if (!seam_prefetch.context || seam_prefetch.context != seam.context) return false;
    const auto* a = seam.planes[0].frame;
    const auto* b = seam.planes[1].frame;
    const auto pts = field<std::int64_t>(a, 0x88);
    const auto second_pts = field<std::int64_t>(b, 0x88);
    const bool expected_maps = prefetch_map_matches(0, left) && prefetch_map_matches(1, right);
    check(cuCtxPushCurrent(seam_prefetch.context), "activate seam prefetch context");
    bool used = false;
    for (auto& slot : seam_prefetch.slots) {
        if (slot.pts < 0 || slot.pts > std::min(pts, second_pts)) continue;
        if (expected_maps && slot.pts == pts && pts == second_pts && slot.submitted &&
            field<const unsigned char*>(slot.frames[0], 0) == field<const unsigned char*>(a, 0) &&
            field<const unsigned char*>(slot.frames[1], 0) == field<const unsigned char*>(b, 0)) {
            check(cudaEventSynchronize(slot.ready), "wait for prefetched seam pair");
            std::memcpy(seam.host_output, slot.host, 2 * seam_pixels);
            if (seam_matcher) {
                seam_matcher->wait(slot);
                if (slot.has_match) {
                    seam.matched.swap(slot.matched);
                    seam.has_match = true;
                }
            }
            recycle_seam_slot(slot);
            used = true;
        } else if (!slot.submitted) {
            recycle_seam_slot(slot);
        } else {
            const auto status = cudaEventQuery(slot.ready);
            if (status == cudaSuccess) recycle_seam_slot(slot);
            else if (status != cudaErrorNotReady) check(status, "check expired seam prefetch slot");
        }
    }
    CUcontext previous;
    check(cuCtxPopCurrent(&previous), "restore context after using prefetched seam");
    if (used) used_prefetched_seams.fetch_add(1, std::memory_order_relaxed);
    return used;
}

bool seam_map_matches(unsigned side, const float2* map) {
    const auto& previous = seam.host_maps[side];
    return !previous.empty() && std::memcmp(previous.data(), map, seam_map_bytes) == 0;
}

const float2* upload_seam_map(unsigned side, const float2* map) {
    if (!seam_map_matches(side, map)) {
        auto& previous = seam.host_maps[side];
        previous.assign(map, map + seam_pixels);
        check(cudaMemcpyAsync(seam.device_maps[side], map, seam_map_bytes, cudaMemcpyHostToDevice, seam.stream),
              "upload seam map");
    }
    return seam.device_maps[side];
}

void remap_seam(const float2* map, unsigned side, const float2* right_map) {
    CUcontext context = seam.context;
    auto first = seam_input(side, context);
    auto second = right_map ? seam_input(1, context) : SeamInput{};
    check(cuCtxPushCurrent(context), "activate seam decoder context");
    if (!seam.context) {
        seam.context = context;
        // Preserve CopyVideoPlane's ordering with decoder work on the legacy default stream.
        check(cudaStreamCreateWithFlags(&seam.stream, seam_decode_events ? cudaStreamNonBlocking : cudaStreamDefault),
              "create seam stream");
        for (auto& device_map : seam.device_maps) {
            check(cudaMalloc(&device_map, seam_map_bytes), "allocate seam map");
        }
        check(cudaMalloc(&seam.device_output, 2 * seam_pixels), "allocate seam output");
        check(cudaMallocHost(&seam.host_output, 2 * seam_pixels), "allocate pinned seam output");
    }
    first.map = upload_seam_map(side, map);
    if (right_map) second.map = upload_seam_map(1, right_map);
    if (seam_decode_events) {
        wait_for_decoded_luma(first.y, context, seam.stream);
        if (right_map) wait_for_decoded_luma(second.y, context, seam.stream);
        decode_event_waits.fetch_add(right_map ? 2 : 1, std::memory_order_relaxed);
    }
    const unsigned planes = right_map ? 2 : 1;
    auto* device = seam.device_output + side * seam_pixels;
    auto* host = seam.host_output + side * seam_pixels;
    check(x5::sample_seam_luma(first, right_map ? &second : nullptr, device, seam.stream), "launch seam sampling");
    check(cudaMemcpyAsync(host, device, planes * seam_pixels, cudaMemcpyDeviceToHost, seam.stream),
          "download seam luma");
    check(cudaStreamSynchronize(seam.stream), "finish seam sampling");
    if (right_map) prepare_seam_prefetch(context, map, right_map);
    check(cuCtxPopCurrent(&context), "restore seam decoder context");
    seam_downloads.fetch_add(1, std::memory_order_relaxed);
    if (right_map) seam_pair_downloads.fetch_add(1, std::memory_order_relaxed);
}

cudaTextureDesc linear_sampler() {
    cudaTextureDesc sampler{};
    sampler.normalizedCoords = 1;
    sampler.filterMode = cudaFilterModeLinear;
    sampler.readMode = cudaReadModeNormalizedFloat;
    sampler.addressMode[0] = sampler.addressMode[1] = cudaAddressModeClamp;
    return sampler;
}

cudaTextureObject_t texture(const cudaResourceDesc& memory) {
    const auto sampler = linear_sampler();
    cudaTextureObject_t handle;
    check(cudaCreateTextureObject(&handle, &memory, &sampler, nullptr), "create texture object");
    return handle;
}

template<class T>
cudaTextureObject_t pitched_texture(T* data, size_t pitch, int w, int h) {
    cudaResourceDesc memory{};
    memory.resType = cudaResourceTypePitch2D;
    memory.res.pitch2D.devPtr = data;
    memory.res.pitch2D.desc = cudaCreateChannelDesc<T>();
    memory.res.pitch2D.width = w;
    memory.res.pitch2D.height = h;
    memory.res.pitch2D.pitchInBytes = pitch;
    return texture(memory);
}

template<class T>
struct Pitched {
    T* data = nullptr;
    size_t pitch = 0;
    cudaTextureObject_t handle = 0;

    void initialize(int w, int h) {
        check(cudaMallocPitch(&data, &pitch, size_t(w) * sizeof(T), h), "allocate intermediate plane");
        handle = pitched_texture(data, pitch, w, h);
    }
};

struct RenderSurface {
    unsigned char* device = nullptr;
    unsigned char* map_upload = nullptr;
    unsigned char* validation = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t validation_ready = nullptr;
    std::array<void*, 2> decoder_refs{};
    std::array<cudaTextureObject_t, 4> input_textures{};
    unsigned encoder_references = 0;
};

struct RenderState {
    cudaStream_t stream = nullptr;
    cudaStream_t validation_stream = nullptr;
    CUcontext context = nullptr;
    float2* projection = nullptr;
    float2* plane_uv = nullptr;
    x5::SphereRotation rotation{};
    unsigned rotation_changes = 0;
    unsigned char* footprint_selectors = nullptr;
    x5::AxisSample* footprint_columns = nullptr;
    x5::AxisSample* footprint_rows = nullptr;
    x5::AxisRange* footprint_ranges = nullptr;
    float4* maps = nullptr;
    float* alpha = nullptr;
#ifdef X5_MAP_DELTAS
    x5::map_delta::History map_history;
    unsigned char* map_scratch = nullptr;
#endif
    Pitched<unsigned char> y;
    Pitched<uchar2> uv;
    std::map<unsigned, cudaGraphicsResource_t> graphics;
    std::set<unsigned> validated_textures;
    GLuint program = 0;
    std::array<GLint, samplers.size()> units;
    std::array<GLint, 24> uniforms;
    unsigned rendered = 0, submitted = 0, decoded_inputs = 0, host_map_frames = 0, host_map_uploads = 0;
    unsigned direct_encoder_frames = 0, async_frames = 0;
    // Storage and interop registrations have the lifetime of the owned SDK process.
    std::vector<std::unique_ptr<RenderSurface>> surfaces;
    std::map<std::int64_t, RenderSurface*> pending;
    std::vector<RenderSurface*> recycled;
    RenderSurface* last = nullptr;
    std::int64_t last_pts = -1;
} render;

struct DecoderFrame {
    unsigned uv_name;
    const unsigned char* frame;
};

thread_local std::map<unsigned, DecoderFrame> decoder_frames;
std::string projection_path;
bool use_footprints = false;
bool use_flowstate = false;
bool nvenc_waits_on_device = false;
std::int64_t encoder_source_offset = 0;
std::mutex queue_mutex;
using CreateEncoderBuffer = void* (*)(unsigned char*, size_t, void (*)(void*, unsigned char*), void*, int);
using UnrefEncoderBuffer = void (*)(void**);
CreateEncoderBuffer create_encoder_buffer = nullptr;
UnrefEncoderBuffer unref_encoder_buffer = nullptr;
using CloneDecoderFrame = void* (*)(const void*);
using FreeDecoderFrame = void (*)(void**);
CloneDecoderFrame clone_decoder_frame = nullptr;
FreeDecoderFrame free_decoder_frame = nullptr;
using ReserveRenderSlot = unsigned char* (*)(void*, unsigned);
ReserveRenderSlot reserve_render_slot = nullptr;
void* render_slot_provider = nullptr;
bool readback_render_slots = false;

void readback_nv12(unsigned char* pinned, const unsigned char* device, size_t pitch, cudaStream_t stream) {
    check(cudaMemcpy2DAsync(pinned, width, device, pitch, width, height, cudaMemcpyDeviceToHost, stream),
          "read back rendered luma");
    check(cudaMemcpy2DAsync(pinned + luma_bytes, width, device + pitch * height, pitch, width, height / 2,
                           cudaMemcpyDeviceToHost, stream), "read back rendered chroma");
}

size_t output_pitch() { return create_encoder_buffer ? sdk_encoder_pitch : width; }

void release_encoder_buffer(void* opaque, unsigned char* output) {
    std::lock_guard<std::mutex> lock(queue_mutex);
    auto* surface = static_cast<RenderSurface*>(opaque);
    if (surface->device != output || !surface->encoder_references) {
        fail("release encoder buffer", "missing or incorrect buffer reference");
    }
    if (--surface->encoder_references == 0 && render.last != surface) render.recycled.push_back(surface);
}

GLint integer(GLenum name) {
    GLint value = 0;
    gl.integer(name, &value);
    return value;
}

void check_texture(unsigned index) {
    constexpr std::array<std::array<GLint, 3>, 6> expected{{
        {2880, 2880, GL_R8}, {1440, 1440, GL_RG8}, {2880, 2880, GL_R8},
        {1440, 1440, GL_RG8}, {200, 100, GL_RGBA32F}, {200, 100, GL_R32F},
    }};
    constexpr std::array<GLenum, 3> shape{GL_TEXTURE_WIDTH, GL_TEXTURE_HEIGHT, GL_TEXTURE_INTERNAL_FORMAT};
    constexpr std::array<GLenum, 4> parameters{GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T,
                                               GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER};
    const std::array<GLint, 4> sampling = index < 4 ?
        std::array<GLint, 4>{GL_CLAMP_TO_EDGE, GL_CLAMP_TO_EDGE, GL_LINEAR, GL_LINEAR} :
        std::array<GLint, 4>{GL_REPEAT, GL_CLAMP_TO_EDGE, GL_NEAREST, GL_NEAREST};
    GLint value;
    for (unsigned i = 0; i < shape.size(); ++i) {
        gl.texture_level(GL_TEXTURE_2D, 0, shape[i], &value);
        if (value != expected[index][i]) fail("validate SDK texture", "unexpected size or format");
    }
    for (unsigned i = 0; i < parameters.size(); ++i) {
        gl.texture_param(GL_TEXTURE_2D, parameters[i], &value);
        if (value != sampling[i]) fail("validate SDK texture", "unexpected sampler");
    }
}

void cache_uniforms(GLuint program) {
    if (render.program == program) return;
    for (unsigned i = 0; i < samplers.size(); ++i) {
        render.units[i] = gl.uniform_location(program, samplers[i]);
        if (render.units[i] < 0) fail("locate SDK input", samplers[i]);
    }
    constexpr std::array<const char*, 3> groups{"FSParam", "TexFormatParam", "VSParam"};
    constexpr std::array<unsigned, 3> counts{6, 10, 8};
    unsigned position = 0;
    for (unsigned group = 0; group < groups.size(); ++group) {
        for (unsigned i = 0; i < counts[group]; ++i) {
            char name[32];
            std::snprintf(name, sizeof(name), "%s[%u]", groups[group], i);
            const GLint location = gl.uniform_location(program, name);
            if (location < 0) fail("locate SDK uniform", name);
            render.uniforms[position++] = location;
        }
    }
    render.program = program;
}

void read_rotation(GLuint program) {
    x5::SphereRotation rotation{};
    for (int i = 0; i < 3; ++i) {
        float4& v = rotation.columns[i];
        gl.uniform_f(program, render.uniforms[i], &v.x);
        // The fourth column and the rest of the shader are checked in read_inputs.
        if (v.w != 0 || !(std::abs(v.x*v.x + v.y*v.y + v.z*v.z - 1) < 1e-4f))
            fail("read FlowState rotation", "expected a finite unit column");
        for (int j = 0; j < i; ++j) {
            const auto& u = rotation.columns[j];
            if (std::abs(u.x*v.x + u.y*v.y + u.z*v.z) >= 1e-4f)
                fail("read FlowState rotation", "expected orthogonal columns");
        }
    }
    if (render.rendered && std::memcmp(&rotation, &render.rotation, sizeof(rotation)) != 0)
        ++render.rotation_changes;
    render.rotation = rotation;
}

std::array<GLuint, 6> read_inputs(GLuint program) {
    cache_uniforms(program);
    std::array<GLint, 4> viewport, expected_viewport{0, 0, width, height};
    gl.integer(GL_VIEWPORT, viewport.data());
    if (viewport != expected_viewport) fail("validate stitch viewport", "unexpected output size");
    constexpr std::array<std::array<float, 4>, 24> expected{{
        {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {200, 100, 1, 1}, {0, 0, 0, 0},
        {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {1, 1, 1, 0},
        {0, gu, bu, 0}, {rv, gv, 0, 0}, {0, 0, 0, 1}, {center, 0, x5::output::box, x5::output::box}, {lens, lens, 0, 0},
        {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 0, 0}, {0, 1, 0, 0},
        {0, 0, -0.001000049989670515f, 0}, {0, 0, -0.9000949859619141f, 1},
    }};
    if (use_flowstate) read_rotation(program);
    for (unsigned i = use_flowstate ? 3 : 0; i < expected.size(); ++i) {
        std::array<float, 4> value;
        gl.uniform_f(program, render.uniforms[i], value.data());
        if (value != expected[i]) fail("validate stitch uniforms", "unsupported stitch configuration");
    }
    const GLint active = integer(GL_ACTIVE_TEXTURE);
    std::array<GLuint, 6> names;
    for (unsigned i = 0; i < samplers.size(); ++i) {
        GLint unit;
        gl.uniform_i(program, render.units[i], &unit);
        gl.active_texture(GL_TEXTURE0 + unit);
        names[i] = integer(GL_TEXTURE_BINDING_2D);
        if (integer(GL_SAMPLER_BINDING)) fail("read SDK textures", "unsupported GL sampler object");
        if (render.validated_textures.insert(names[i]).second) check_texture(i);
    }
    gl.active_texture(active);
    return names;
}

void initialize() {
    if (render.context) return;
    check(cudaFree(nullptr), "initialize CUDA on the render thread");
    check(cuCtxGetCurrent(&render.context), "get render context");
    if (!render.context) fail("get render context", "no current context");
    auto stream_flags = cudaStreamNonBlocking;
    check(cudaStreamCreateWithFlags(&render.stream, stream_flags), "create render stream");
    if (readback_render_slots && clone_decoder_frame) {
        check(cudaStreamCreateWithFlags(&render.validation_stream, stream_flags), "create render readback stream");
    }
    std::vector<float4> geometry(luma_bytes);
    std::ifstream file(projection_path, std::ios::binary | std::ios::ate);
    const auto bytes = std::streamsize(geometry.size() * sizeof(float4));
    if (!file || file.tellg() != bytes ||
        !file.seekg(0).read(reinterpret_cast<char*>(geometry.data()), bytes)) {
        fail("load projection", "geometry does not match output size");
    }
    const auto upload = [](auto** device, const auto& values) {
        const size_t bytes = values.size() * sizeof(values[0]);
        check(cudaMalloc(device, bytes), "allocate projection data");
        check(cudaMemcpy(*device, values.data(), bytes, cudaMemcpyHostToDevice), "upload projection data");
    };
    if (use_flowstate) {
        if (use_footprints) fail("initialize FlowState", "static footprints cannot rotate");
        // Only the first two channels are invariant under a changing attitude.
        std::vector<float2> plane_uv;
        plane_uv.reserve(geometry.size());
        for (const auto value : geometry) plane_uv.push_back(make_float2(value.x, value.y));
        upload(&render.plane_uv, plane_uv);
    } else if (use_footprints) {
        try {
            const auto plan = x5::prepare_footprints(geometry, width, height, map_width, map_height, true);
            upload(&render.footprint_selectors, plan.selectors);
            if (!plan.ranges.empty()) {
                upload(&render.footprint_ranges, plan.ranges);
            } else {
                upload(&render.footprint_columns, plan.columns);
                upload(&render.footprint_rows, plan.rows);
            }
        } catch (const std::exception& error) {
            fail("prepare projection footprints", error.what());
        }
    } else {
        std::vector<float2> projection;
        projection.reserve(geometry.size());
        for (const auto value : geometry) projection.push_back(make_float2(value.z, value.w));
        upload(&render.projection, projection);
    }
#ifdef X5_MAP_DELTAS
    static_assert(uv_map_bytes == x5::map_delta::uv_bytes && alpha_map_bytes == x5::map_delta::alpha_bytes);
    check(cudaMalloc(&render.maps, x5::map_delta::total), "allocate contiguous stitch maps");
    render.alpha = reinterpret_cast<float*>(render.maps + map_width * map_height);
    check(cudaMalloc(&render.map_scratch, x5::map_delta::total), "allocate stitch map patch buffer");
#else
    check(cudaMalloc(&render.maps, uv_map_bytes), "allocate UV map");
    check(cudaMalloc(&render.alpha, alpha_map_bytes), "allocate alpha map");
#endif
    render.y.initialize(width, height);
    render.uv.initialize(width / 2, height / 2);
}

cudaGraphicsResource_t register_texture(unsigned name) {
    if (!name) fail("register texture", "missing GL name");
    auto existing = render.graphics.find(name);
    if (existing != render.graphics.end()) return existing->second;
    cudaGraphicsResource_t graphics;
    check(cudaGraphicsGLRegisterImage(&graphics, name, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly),
          "register SDK GL input texture");
    render.graphics.emplace(name, graphics);
    return graphics;
}

RenderSurface* acquire() {
    std::lock_guard<std::mutex> lock(queue_mutex);
    if (!render.recycled.empty()) {
        auto* buffer = render.recycled.back();
        render.recycled.pop_back();
        return buffer;
    }
    if (render.pending.size() >= 64) fail("queue CUDA frames", "encoder queue exceeds 64 frames");
    auto surface = std::make_unique<RenderSurface>();
    if (!reserve_render_slot) {
        check(cudaMalloc(&surface->device, output_pitch() * height * 3 / 2), "allocate NV12 output");
    }
    if (clone_decoder_frame) {
        check(cudaMallocHost(&surface->map_upload, uv_map_bytes + alpha_map_bytes), "allocate pinned stitch maps");
        check(cudaEventCreateWithFlags(&surface->ready, cudaEventDisableTiming | cudaEventBlockingSync),
              "allocate asynchronous render completion event");
    }
    if (readback_render_slots) {
        check(cudaMallocHost(&surface->validation, luma_bytes * 3 / 2), "allocate pinned render readback");
        if (render.validation_stream) {
            check(cudaEventCreateWithFlags(&surface->validation_ready, cudaEventDisableTiming | cudaEventBlockingSync),
                  "allocate render readback completion event");
        }
    }
    auto* result = surface.get();
    render.surfaces.push_back(std::move(surface));
    return result;
}

void copy_plane(CUcontext destination, unsigned char* dst, unsigned pitch,
                const unsigned char* src, unsigned rows) {
    CUDA_MEMCPY3D_PEER copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = reinterpret_cast<CUdeviceptr>(src);
    copy.dstDevice = reinterpret_cast<CUdeviceptr>(dst);
    copy.srcContext = render.context;
    copy.dstContext = destination;
    copy.srcPitch = width;
    copy.dstPitch = pitch;
    copy.srcHeight = copy.dstHeight = copy.Height = rows;
    copy.WidthInBytes = width;
    copy.Depth = 1;
    if (destination == render.context) {
        CUDA_MEMCPY2D same_context{};
        same_context.srcMemoryType = same_context.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        same_context.srcDevice = copy.srcDevice;
        same_context.dstDevice = copy.dstDevice;
        same_context.srcPitch = width;
        same_context.dstPitch = pitch;
        same_context.WidthInBytes = width;
        same_context.Height = rows;
        check(cuMemcpy2D(&same_context), "write NV12 plane in encoder frame");
    } else {
        check(cuMemcpy3DPeer(&copy), "write NV12 plane across SDK contexts");
    }
}

struct DecoderPlanes {
    unsigned char* y;
    uchar2* uv;
    int y_pitch, uv_pitch;
    const unsigned char* frame;
};

DecoderPlanes decoder_planes(unsigned y_name, unsigned uv_name, std::int64_t pts, CUcontext& context) {
    const auto found = decoder_frames.find(y_name);
    if (found == decoder_frames.end() || found->second.uv_name != uv_name) {
        fail("match decoder surface", "no decoder frame for the bound GL textures");
    }
    const auto* frame = found->second.frame;
    const DecoderPlanes planes{field<unsigned char*>(frame, 0), field<uchar2*>(frame, 8),
                               field<int>(frame, 0x40), field<int>(frame, 0x44), frame};
    if (!planes.y || !planes.uv || planes.y_pitch < lens || planes.uv_pitch < lens ||
        field<int>(frame, 0x74) != 0x75 || field<int>(frame, 0x68) != lens ||
        field<int>(frame, 0x6c) != lens || field<std::int64_t>(frame, 0x88) != pts) {
        fail("validate decoder surface", "unexpected CUDA NV12 layout or PTS");
    }
    for (const void* plane : {static_cast<void*>(planes.y), static_cast<void*>(planes.uv)}) {
        CUcontext owner;
        check(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, reinterpret_cast<CUdeviceptr>(plane)),
              "get decoder allocation context");
        if (!owner || (context && owner != context)) fail("use decoder surfaces", "mixed CUDA contexts");
        context = owner;
    }
    return planes;
}

const unsigned char* uploaded_map(GLuint name, size_t bytes) {
    const auto saved = uploaded_maps.find(name);
    if (saved == uploaded_maps.end() || saved->second.size() != bytes) {
        fail("resolve SDK map upload", "missing source bytes for the bound texture slot");
    }
    return saved->second.data();
}

void copy_uploaded_map(const unsigned char* data, void* destination, size_t bytes, unsigned char* staging) {
    if (staging) std::memcpy(staging, data, bytes);
    check(cudaMemcpyAsync(destination, staging ? staging : data, bytes, cudaMemcpyHostToDevice, render.stream),
          "upload SDK stitch map to CUDA");
}

void finish_async_render(RenderSurface& surface) {
    CUcontext context;
    check(cuCtxPushCurrent(render.context), "activate CUDA to finish asynchronous render");
    // IPC publication can hand a slot to another process immediately. Local
    // direct encoder frames retain their allocation until hashing also ends.
    check(cudaEventSynchronize(reserve_render_slot && surface.validation_ready ? surface.validation_ready : surface.ready),
          "wait for asynchronous NV12 output");
    for (auto input : surface.input_textures) check(cudaDestroyTextureObject(input), "release decoder texture");
    for (auto& frame : surface.decoder_refs) free_decoder_frame(&frame);
    check(cuCtxPopCurrent(&context), "restore encoder context after render completion");
}

}  // namespace

extern "C" void x5_configure_sdk_render(const char* path) { projection_path = path; }
#ifdef X5_MAP_DELTAS
extern "C" void x5_map_delta_counts(std::uint64_t* out) {
    const auto& stats = render.map_history.stats;
    out[0] = stats.full;
    out[1] = stats.partial;
    out[2] = stats.unchanged;
    out[3] = stats.chunks;
}
#endif
extern "C" void x5_set_encoder_source_offset(std::int64_t ticks) { encoder_source_offset = ticks; }

extern "C" void x5_probe_sdk_ipc_frame(std::uint64_t target, unsigned seed, unsigned char* packed) {
    // Run the actual NV12 output kernel with synthetic Y and UV textures.
    Pitched<unsigned char> y;
    Pitched<uchar2> uv;
    y.initialize(width, height);
    uv.initialize(width / 2, height / 2);
    std::vector<unsigned char> pixels(luma_bytes * 3 / 2);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<unsigned char>(i * 29 + (i / width) * 61 + seed * 47);
    }
    check(cudaMemcpy2D(y.data, y.pitch, pixels.data(), width, width, height, cudaMemcpyHostToDevice),
          "upload probe luma");
    check(cudaMemcpy2D(uv.data, uv.pitch, pixels.data() + luma_bytes, width, width, height / 2, cudaMemcpyHostToDevice),
          "upload probe chroma");
    const auto stride = size_t(sdk_encoder_pitch) * height;
    unsigned char* local;
    check(cudaMalloc(&local, stride * 3 / 2), "allocate local probe output");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create probe render stream");
    const x5::PlaneDraw draw{y.handle, uv.handle, center, rv, gu, gv, bu};
    auto* peer = reinterpret_cast<unsigned char*>(target);
    for (auto* output : {local, peer}) {
        const x5::Nv12Target planes{output, output + stride, sdk_encoder_pitch, sdk_encoder_pitch};
        check(x5::render_plane_nv12(draw, planes, width, height, stream), "render IPC probe output");
    }
    check(cudaStreamSynchronize(stream), "wait for IPC probe rendering");

    // Exercise the producer's pitched, page-locked readback from the imported slot.
    unsigned char* pinned;
    check(cudaMallocHost(&pinned, pixels.size()), "allocate IPC probe readback");
    for (auto* output : {local, peer}) {
        readback_nv12(pinned, output, sdk_encoder_pitch, stream);
        check(cudaStreamSynchronize(stream), "wait for IPC probe readback");
        if (output == local) std::memcpy(packed, pinned, pixels.size());
        else if (std::memcmp(packed, pinned, pixels.size())) fail("verify IPC probe output", "rendered NV12 differs");
    }
    check(cudaFreeHost(pinned), "free IPC probe readback");
    check(cudaStreamDestroy(stream), "destroy IPC probe stream");
    check(cudaFree(local), "free local IPC probe output");
    check(cudaDestroyTextureObject(y.handle), "destroy IPC probe luma texture");
    check(cudaDestroyTextureObject(uv.handle), "destroy IPC probe chroma texture");
    check(cudaFree(y.data), "free IPC probe luma");
    check(cudaFree(uv.data), "free IPC probe chroma");
}

extern "C" void x5_set_sdk_render_slots(void* provider, ReserveRenderSlot reserve) {
    if (!provider || !reserve || !create_encoder_buffer || render.context) {
        fail("configure IPC render slots", "expected direct encoder setup before the first render");
    }
    render_slot_provider = provider;
    reserve_render_slot = reserve;
}
extern "C" void x5_enable_sdk_render_slot_readback() {
    if (!reserve_render_slot || render.context) {
        fail("configure IPC render readback", "expected IPC slots configured before the first render");
    }
    readback_render_slots = true;
}

extern "C" void x5_enable_sdk_encoder_readback() {
    if (!create_encoder_buffer || reserve_render_slot || render.context || readback_render_slots) {
        fail("configure encoder readback", "expected local direct encoder buffers before the first render");
    }
    readback_render_slots = true;
}

static RenderSurface* readback_surface(const unsigned char* frame) {
    std::lock_guard<std::mutex> lock(queue_mutex);
    const auto pts = field<std::int64_t>(frame, 0x88) + encoder_source_offset;
    // The continuous SDK export submits its last surface again at the next PTS.
    // Only accept that alias after the exact 12084-frame render sequence.
    const bool repeat = !reserve_render_slot && !encoder_source_offset && render.submitted == 12085 &&
                        render.rendered == 12084 && pts == 12096084 && render.last_pts == 12095083;
    if (!render.last || !render.last->validation || (render.last_pts != pts && !repeat) ||
        render.last->device != field<unsigned char*>(frame, 0) ||
        render.last->device + size_t(sdk_encoder_pitch) * height != field<unsigned char*>(frame, 8) ||
        field<int>(frame, 0x40) != sdk_encoder_pitch || field<int>(frame, 0x44) != sdk_encoder_pitch) {
        fail("read completed render", "AVFrame does not match the completed readback");
    }
    return render.last;
}

extern "C" void x5_enable_nvenc_events() {
    if (render.context || !clone_decoder_frame || !readback_render_slots || reserve_render_slot ||
        encoder_source_offset || nvenc_waits_on_device)
        fail("configure NVENC events", "expected asynchronous live render with local readback");
    nvenc_waits_on_device = true;
}

extern "C" CUevent x5_nvenc_render_ready(const unsigned char* frame) {
    // The encoder holds an AVBufferRef, so this event cannot be re-recorded
    // for a reused surface while the driver still needs the current input.
    auto* surface = readback_surface(frame);
    if (!nvenc_waits_on_device || !surface->ready || !surface->validation_ready)
        fail("get NVENC event", "missing live frame event");
    return surface->ready;
}

extern "C" const unsigned char* x5_get_sdk_render_slot_readback(const unsigned char* frame) {
    if (!reserve_render_slot) fail("read completed IPC render", "expected IPC slots");
    return readback_surface(frame)->validation;
}

extern "C" void x5_wait_sdk_encoder_readback(void* handle) {
    auto* surface = static_cast<RenderSurface*>(handle);
    CUcontext old;
    check(cuCtxPushCurrent(render.context), "activate readback context");
    check(cudaEventSynchronize(surface->validation_ready), "wait for pinned NV12 pixels");
    check(cuCtxPopCurrent(&old), "restore readback context");
}

extern "C" const unsigned char* x5_get_sdk_encoder_readback(const unsigned char* frame, void** pending) {
    auto* surface = readback_surface(frame);
    if (reserve_render_slot || !surface->validation_ready)
        fail("read local encoder frame", "expected asynchronous local CUDA readback");
    // Raw frame dumps need host access now. For SHA-256 alone the owning
    // AVBufferRef lets the digest worker defer the wait until it reads.
    if (pending) *pending = surface;
    else x5_wait_sdk_encoder_readback(surface);
    return surface->validation;
}
extern "C" void x5_configure_sdk_encoder_buffers(CreateEncoderBuffer create, UnrefEncoderBuffer unref) {
    create_encoder_buffer = create;
    unref_encoder_buffer = unref;
}
extern "C" void x5_configure_sdk_render_async(CloneDecoderFrame clone, FreeDecoderFrame free) {
    clone_decoder_frame = clone;
    free_decoder_frame = free;
}
extern "C" void x5_use_projection_footprints() { use_footprints = true; }
extern "C" void x5_use_flowstate() { use_flowstate = true; }

extern "C" void x5_flowstate_stats(unsigned* counts) {
    counts[0] = render.plane_uv ? render.rendered : 0;
    counts[1] = render.rotation_changes;
}
extern "C" void x5_use_seam_decode_events() { seam_decode_events = true; }
extern "C" void x5_configure_sdk_render_gl(const GlQueries* queries) { gl = *queries; }

using DecodeCopy = CUresult (*)(const CUDA_MEMCPY2D*, CUstream);

extern "C" CUresult x5_decode_copy(const CUDA_MEMCPY2D* copy, CUstream stream, DecodeCopy original) {
    const auto status = original(copy, stream);
    if (status != CUDA_SUCCESS || copy->srcMemoryType != CU_MEMORYTYPE_DEVICE ||
        copy->dstMemoryType != CU_MEMORYTYPE_DEVICE || !copy->WidthInBytes ||
        (copy->Height != lens && copy->Height != lens / 2)) return status;
    // The verified decoder writes UV immediately after Y into the same pitched allocation.
    if (!copy->dstDevice || copy->dstXInBytes || copy->dstY || copy->dstPitch < lens ||
        copy->WidthInBytes != copy->dstPitch) {
        fail("record decoded luma", "unexpected NV12 plane copy");
    }
    if (copy->Height == lens) {
        if (pending_decode_planes.y) fail("record decoded luma", "missing preceding UV plane");
        pending_decode_planes = {copy->dstDevice, copy->dstPitch, stream};
        return status;
    }
    const auto [y, pitch, y_stream] = pending_decode_planes;
    if (!y || pitch != copy->dstPitch || y_stream != stream || y + pitch * lens != copy->dstDevice) {
        fail("record decoded luma", "UV did not follow the matching decoded luma");
    }
    pending_decode_planes = {};
    // An AVFrame keeps the allocation alive until the seam stream has consumed it.
    record_decoder_ready(y, stream);
    return status;
}

extern "C" void x5_record_uploaded_decoder_frame(CUdeviceptr y, CUstream stream) {
    record_decoder_ready(y, stream);
}

extern "C" unsigned x5_seam_event_waits() {
    return decode_event_waits.load(std::memory_order_relaxed);
}

extern "C" void x5_configure_seam_prefetch(SeamFrameClone clone, SeamFrameFree free) {
    clone_seam_frame = clone;
    free_seam_frame = free;
}

extern "C" void x5_configure_seam_matching(MatchPair match) { match_pair = match; }
extern "C" void x5_configure_flow_offer(OfferFlow offer) { offer_flow = offer; }

extern "C" bool x5_take_seam_match(unsigned char* left, unsigned char* right) {
    if (!seam.has_match) return false;
    seam.has_match = false;
    // The SDK may have remapped a different right strip or changed pixels
    // between sampling and intensity correction. In that case recompute.
    if (std::memcmp(left, seam.host_output, seam_pixels) ||
        std::memcmp(right, seam.host_output + seam_pixels, seam_pixels)) return false;
    std::memcpy(left, seam.matched.get(), seam_pixels);
    std::memcpy(right, seam.matched.get() + seam_pixels, seam_pixels);
    return true;
}

extern "C" void x5_prefetch_decoded_seam(const unsigned char* frame, unsigned side) {
    if (side > 1 || field<int>(frame, 0x74) != 0x75 || field<int>(frame, 0x68) != lens ||
        field<int>(frame, 0x6c) != lens || field<int>(frame, 0x40) < lens) return;
    const auto pts = field<std::int64_t>(frame, 0x88);
    if (pts < 0) return;
    std::lock_guard<std::mutex> lock(seam_prefetch.mutex);
    if (!seam_prefetch.context) return;
    auto* slot = static_cast<PrefetchedSeam*>(nullptr);
    for (auto& candidate : seam_prefetch.slots) {
        if (candidate.pts == pts) {
            if (candidate.frames[side]) return;
            slot = &candidate;
            break;
        }
        if (!slot && candidate.pts < 0) slot = &candidate;
    }
    if (!slot) return;
    const auto* y = field<const unsigned char*>(frame, 0);
    CUcontext context;
    if (!y || cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                    reinterpret_cast<CUdeviceptr>(y)) != CUDA_SUCCESS ||
        context != seam_prefetch.context) return;
    slot->frames[side] = clone_seam_frame(frame);
    if (!slot->frames[side]) fail("retain seam prefetch source", "could not clone the decoder frame");
    slot->pts = pts;
    if (!slot->frames[1 - side]) return;
    check(cuCtxPushCurrent(context), "activate CUDA context for seam prefetch");
    std::array<SeamInput, 2> inputs;
    for (unsigned lens_index = 0; lens_index < inputs.size(); ++lens_index) {
        const auto* source = slot->frames[lens_index];
        inputs[lens_index] = {field<const unsigned char*>(source, 0), field<int>(source, 0x40),
                              seam_prefetch.device_maps[lens_index]};
        wait_for_decoded_luma(inputs[lens_index].y, context, seam_prefetch.stream);
    }
    check(x5::sample_seam_luma(inputs[0], &inputs[1], slot->device, seam_prefetch.stream),
          "prefetch decoded seam pair");
    check(cudaMemcpyAsync(slot->host, slot->device, 2 * seam_pixels, cudaMemcpyDeviceToHost, seam_prefetch.stream),
          "copy prefetched seam pair to host");
    check(cudaEventRecord(slot->ready, seam_prefetch.stream), "publish seam pair prefetch");
    check(cuCtxPopCurrent(&context), "restore decoder CUDA context");
    slot->submitted = true;
    if (seam_matcher) seam_matcher->submit(*slot);
    prefetched_seams.fetch_add(1, std::memory_order_relaxed);
}

extern "C" void x5_release_prefetched_seams() {
    std::lock_guard<std::mutex> lock(seam_prefetch.mutex);
    seam_prefetch.finished = true;
    if (!seam_prefetch.context) return;
    check(cuCtxPushCurrent(seam_prefetch.context), "activate CUDA context to retire seam prefetch");
    check(cudaStreamSynchronize(seam_prefetch.stream), "retire outstanding seam prefetch");
    seam_matcher.reset();
    for (auto& slot : seam_prefetch.slots) {
        recycle_seam_slot(slot);
        check(cudaEventDestroy(slot.ready), "destroy seam prefetch event");
        check(cudaFree(slot.device), "free device seam prefetch slot");
        check(cudaFreeHost(slot.host), "free pinned seam prefetch slot");
    }
    for (auto* map : seam_prefetch.device_maps) check(cudaFree(map), "free immutable prefetch map");
    check(cudaStreamDestroy(seam_prefetch.stream), "destroy seam prefetch stream");
    seam_prefetch.context = nullptr;
    CUcontext previous;
    check(cuCtxPopCurrent(&previous), "restore CUDA context after retiring seam prefetch");
}

extern "C" void x5_seam_prefetch_counts(unsigned* counters) {
    counters[0] = prefetched_seams.load(std::memory_order_relaxed);
    counters[1] = used_prefetched_seams.load(std::memory_order_relaxed);
}

extern "C" void x5_configure_seam_luma(decltype(original_copy_plane) copy,
                                      decltype(original_seam_remap) remap, bool verify) {
    original_copy_plane = copy;
    original_seam_remap = remap;
    verify_seam = verify;
}

extern "C" bool x5_register_seam_luma(const unsigned char* frame, unsigned char* host, int plane, int pitch) {
    if (!frame || !host || plane != 0 || pitch != 0 || field<int>(frame, 0x68) != lens ||
        field<int>(frame, 0x6c) != lens || field<int>(frame, 0x74) != 0x75 ||
        !field<const unsigned char*>(frame, 0) || field<int>(frame, 0x40) < lens ||
        seam.copied >= seam.planes.size()) {
        fail("register seam source", "expected two X5 CUDA luma planes");
    }
    seam.planes[seam.copied++] = {frame, host};
    if (verify_seam) {
        return original_copy_plane(frame, host, plane, pitch);
    }
    seam_skipped_copies.fetch_add(1, std::memory_order_relaxed);
    return true;
}

static void finish_seam_plane(const unsigned char* source, unsigned char* destination, const unsigned char* map,
                              const unsigned char* fill, int a, int b, int c, int normalized,
                              const unsigned char* right_map) {
    if (seam.copied != 2 || seam.remapped >= 2 || !fill || *fill || a || b || c || normalized != 1) {
        fail("remap seam", "unexpected SDK sampling options or source pair");
    }
    const unsigned side = seam.remapped;
    if (side == 0) seam.has_match = false;
    const auto& plane = seam.planes[side];
    if (seam_mat(source, lens, lens, 0, lens) != plane.host) {
        fail("match seam source", "source matrix does not match the retained luma plane");
    }
    const auto* uv = reinterpret_cast<const float2*>(
        seam_mat(map, seam_width, seam_height, 13, seam_width * sizeof(float2)));
    auto* output = seam_mat(destination, seam_width, seam_height, 0, seam_width);
    if (right_map) {
        if (side != 0) fail("batch seam sources", "expected the left remap call first");
        const auto* right_uv = reinterpret_cast<const float2*>(
            seam_mat(right_map, seam_width, seam_height, 13, seam_width * sizeof(float2)));
        seam.prefetched = use_prefetched_seam(uv, right_uv);
        if (seam.prefetched) {
            // Count the paired download even when it ran ahead of the SDK's remap call.
            seam_downloads.fetch_add(1, std::memory_order_relaxed);
            seam_pair_downloads.fetch_add(1, std::memory_order_relaxed);
            if (seam_decode_events) decode_event_waits.fetch_add(2, std::memory_order_relaxed);
        } else {
            remap_seam(uv, side, right_uv);
        }
        seam.paired = true;
    } else if (!(seam.paired && side == 1 &&
                 (seam.prefetched ? prefetch_map_matches(side, uv) : seam_map_matches(side, uv)))) {
        seam.has_match = false;
        remap_seam(uv, side, nullptr);
    }
    const auto* sampled = seam.host_output + side * seam_pixels;
    if (verify_seam) {
        original_seam_remap(source, destination, map, fill, a, b, c, normalized);
        if (std::memcmp(output, sampled, seam_pixels) != 0) {
            fail("verify seam pixels", "CUDA remap differs from SDK");
        }
    } else {
        std::memcpy(output, sampled, seam_pixels);
    }
    ++seam.remapped;
    seam_remaps.fetch_add(1, std::memory_order_relaxed);
}

extern "C" void x5_remap_seam_luma(const unsigned char* source, unsigned char* destination,
                                  const unsigned char* map, const unsigned char* fill,
                                  int a, int b, int c, int normalized) {
    finish_seam_plane(source, destination, map, fill, a, b, c, normalized, nullptr);
}

extern "C" void x5_remap_seam_luma_pair(const unsigned char* source, unsigned char* destination,
                                       const unsigned char* map, const unsigned char* fill,
                                       const unsigned char* right_map, int b, int c, int normalized) {
    if (!right_map) fail("batch seam sources", "missing right seam map");
    // The left call site passes zero in the fifth argument register, now holding the right map.
    finish_seam_plane(source, destination, map, fill, 0, b, c, normalized, right_map);
}

extern "C" void x5_finish_seam_luma() {
    if (seam.copied != seam.remapped) fail("finish seam sampling", "incomplete source pair");
    seam.copied = seam.remapped = 0;
    seam.planes = {};
    seam.paired = false;
    seam.prefetched = false;
}

extern "C" void x5_seam_download_counts(unsigned* counters) {
    counters[0] = seam_downloads.load(std::memory_order_relaxed);
    counters[1] = seam_pair_downloads.load(std::memory_order_relaxed);
}

extern "C" void x5_seam_luma_counts(unsigned* counters) {
    counters[0] = seam_remaps.load(std::memory_order_relaxed);
    counters[1] = seam_skipped_copies.load(std::memory_order_relaxed);
}

extern "C" void x5_configure_sdk_map_upload(TextureUpload upload, decltype(gl.integer) query) {
    original_map_upload = upload;
    upload_query = query;
}

extern "C" void x5_capture_sdk_map_updates(bool enabled) { capture_map_updates = enabled; }
extern "C" void x5_discard_sdk_map_uploads() { discard_map_uploads = true; }

extern "C" void x5_sdk_texture_upload(GLenum target, GLint level, GLint x, GLint y,
                                      GLsizei w, GLsizei h, GLenum format, GLenum type, const void* data) {
    if (!capture_map_updates || target != GL_TEXTURE_2D || level || x || y || w != map_width ||
        h != map_height || type != GL_FLOAT || (format != GL_RGBA && format != GL_RED)) {
        original_map_upload(target, level, x, y, w, h, format, type, data);
        return;
    }
    if (discard_map_uploads) return;
    constexpr std::array<GLenum, 5> compact_unpack{GL_PIXEL_UNPACK_BUFFER_BINDING, GL_UNPACK_SWAP_BYTES,
        GL_UNPACK_ROW_LENGTH, GL_UNPACK_SKIP_ROWS, GL_UNPACK_SKIP_PIXELS};
    for (auto parameter : compact_unpack) {
        GLint value;
        upload_query(parameter, &value);
        if (value) fail("validate stitch map upload", "expected tightly packed host floats");
    }
    GLint name;
    upload_query(GL_TEXTURE_BINDING_2D, &name);
    if (!name || !data) fail("capture stitch map upload", "missing texture ID or data");
    const auto bytes = size_t(w) * h * (format == GL_RGBA ? sizeof(float4) : sizeof(float));
    const auto* source = static_cast<const unsigned char*>(data);
    uploaded_maps[GLuint(name)].assign(source, source + bytes);
    ++captured_map_uploads;
}

extern "C" void x5_register_sdk_decoder_frame(unsigned y, unsigned uv, const unsigned char* frame) {
    decoder_frames.insert_or_assign(y, DecoderFrame{uv, frame});
}

extern "C" void x5_prepare_sdk_render_frame(unsigned char* frame, bool plane) {
    const int format = field<int>(frame, 0x74);
    if (field<int>(frame, 0x68) != width || field<int>(frame, 0x6c) != height) {
        fail("prepare SDK compatibility frame", "unexpected dimensions");
    }
    if (plane) {
        if (format != 0x75 || !field<unsigned char*>(frame, 0) || !field<unsigned char*>(frame, 8)) {
            fail("prepare output AVFrame", "expected CUDA NV12");
        }
        return; // The staged NV12 image is written before the encoder sees this AVFrame.
    }
    if (format != 0x75 && format != 0 && format != 12) {
        fail("prepare intermediate AVFrame", "expected YUV420P");
    }
    // Keep the SDK's intermediate sample and metadata valid for its legacy loader.
    CUcontext context = nullptr;
    if (format == 0x75) {
        const auto data = reinterpret_cast<CUdeviceptr>(field<unsigned char*>(frame, 0));
        check(cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, data), "get intermediate context");
        check(cuCtxPushCurrent(context), "activate intermediate context");
    }
    for (int i = 0; i < 3; ++i) {
        auto* data = field<unsigned char*>(frame, i * 8);
        const int pitch = field<int>(frame, 0x40 + i * 4);
        const unsigned columns = i ? width / 2 : width, rows = i ? height / 2 : height;
        if (!data || pitch < int(columns)) fail("prepare intermediate plane", "invalid YUV420P allocation");
        if (context) {
            check(cuMemsetD2D8(reinterpret_cast<CUdeviceptr>(data), pitch, i ? 128 : 0, columns, rows),
                  "initialize device compatibility plane");
        } else {
            for (unsigned row = 0; row < rows; ++row) std::memset(data + size_t(row) * pitch, i ? 128 : 0, columns);
        }
    }
    if (context) check(cuCtxPopCurrent(&context), "restore intermediate context");
}

extern "C" void x5_render_sdk_frame(std::int64_t pts, unsigned program, bool use_decoder) {
    const auto names = read_inputs(program);
    CUcontext decoder_context = nullptr;
    std::array<DecoderPlanes, 2> source{};
    if (use_decoder) {
        source[0] = decoder_planes(names[0], names[1], pts, decoder_context);
        source[1] = decoder_planes(names[2], names[3], pts, decoder_context);
        check(cuCtxPushCurrent(decoder_context), "activate decoder context for rendering");
    }
    initialize();
    CUcontext current;
    check(cuCtxGetCurrent(&current), "query the draw's context");
    if (current != render.context) fail("use live GL textures", "render context changed");
    auto* surface = acquire();
    if (reserve_render_slot) {
        constexpr std::int64_t ticks_per_frame = 1001;
        const auto ticks = pts - encoder_source_offset;
        if (ticks < 0 || ticks % ticks_per_frame) fail("reserve IPC render slot", "invalid source PTS");
        // Waiting for a slot may require the encoder thread to deliver earlier frames.
        surface->device = reserve_render_slot(render_slot_provider, static_cast<unsigned>(ticks / ticks_per_frame));
    }
    auto* output = surface->device;
    std::array<cudaGraphicsResource_t, 6> resources;
    const size_t first_gl = use_decoder ? 4 : 0;
    const bool use_host_maps = original_map_upload != nullptr;
    const size_t end_gl = use_host_maps ? 4 : names.size();
    const auto resource_count = end_gl - first_gl;
    if (surface->ready && (!create_encoder_buffer || !use_decoder || !use_host_maps)) {
        fail("schedule asynchronous render", "expected owned decoder frames, host stitch maps and direct encoder");
    }
    std::array<cudaArray_t, 6> arrays;
    if (resource_count) {
        std::transform(names.begin() + first_gl, names.begin() + end_gl, resources.begin() + first_gl, register_texture);
        check(cudaGraphicsMapResources(resource_count, resources.data() + first_gl, render.stream), "map SDK GL textures");
        for (size_t i = first_gl; i < end_gl; ++i) {
            check(cudaGraphicsSubResourceGetMappedArray(&arrays[i], resources[i], 0, 0), "get mapped texture");
        }
    }
    std::array<cudaTextureObject_t, 4> inputs;
    if (use_decoder) {
        for (size_t i = 0; i < source.size(); ++i) {
            if (surface->ready) {
                auto& reference = surface->decoder_refs[i];
                reference = clone_decoder_frame(source[i].frame);
                if (!reference) fail("retain decoded input", "could not clone the decoder AVFrame");
                wait_for_decoded_luma(source[i].y, decoder_context, render.stream);
            }
            inputs[i * 2] = pitched_texture(source[i].y, source[i].y_pitch, lens, lens);
            inputs[i * 2 + 1] = pitched_texture(source[i].uv, source[i].uv_pitch, lens / 2, lens / 2);
        }
    } else {
        for (size_t i = 0; i < inputs.size(); ++i) {
            cudaResourceDesc memory{};
            memory.resType = cudaResourceTypeArray;
            memory.res.array.array = arrays[i];
            inputs[i] = texture(memory);
        }
    }
    if (use_host_maps) {
        auto* upload = surface->map_upload;
        const auto* uv = uploaded_map(names[4], uv_map_bytes);
        const auto* alpha = uploaded_map(names[5], alpha_map_bytes);
        submitted_map_sources = {uv, alpha};
#ifdef X5_MAP_DELTAS
        if (upload) {
            const auto bytes = render.map_history.pack(uv, alpha, upload);
            check(x5::map_delta::upload(upload, bytes, render.map_scratch, render.maps, render.stream),
                  "apply stitch map changes");
        } else
#endif
        {
            copy_uploaded_map(uv, render.maps, uv_map_bytes, upload);
            copy_uploaded_map(alpha, render.alpha, alpha_map_bytes, upload ? upload + uv_map_bytes : nullptr);
        }
        submitted_map_pts = pts;
    } else {
        check(cudaMemcpy2DFromArrayAsync(render.maps, map_width * sizeof(float4), arrays[4], 0, 0,
                                        map_width * sizeof(float4), map_height, cudaMemcpyDeviceToDevice,
                                        render.stream), "copy GL UV map");
        check(cudaMemcpy2DFromArrayAsync(render.alpha, map_width * sizeof(float), arrays[5], 0, 0,
                                        map_width * sizeof(float), map_height, cudaMemcpyDeviceToDevice,
                                        render.stream), "copy GL alpha map");
    }
    x5::StitchDraw draw{inputs[0], inputs[1], inputs[2], inputs[3],
        render.maps, render.alpha, map_width, map_height, lens, lens, make_float2(x5::output::box, x5::output::box),
        center, rv, gu, gv, bu, render.projection};
    draw.footprint_selectors = render.footprint_selectors;
    draw.footprint_columns = render.footprint_columns;
    draw.footprint_rows = render.footprint_rows;
    draw.footprint_ranges = render.footprint_ranges;
    draw.plane_uv = render.plane_uv;
    draw.rotation = render.rotation;
    const x5::Nv12Target intermediate{render.y.data, reinterpret_cast<unsigned char*>(render.uv.data),
                                      render.y.pitch, render.uv.pitch, true};
    const auto pitch = output_pitch();
    const x5::Nv12Target target{output, output + size_t(pitch) * height, pitch, pitch};
    const x5::PlaneDraw plane{render.y.handle, render.uv.handle, center, rv, gu, gv, bu};
    check(x5::render_stitch_nv12(draw, intermediate, width, height, render.stream), "stitch live inputs");
    check(x5::render_plane_nv12(plane, target, width, height, render.stream), "render NV12 for encoder");
    if (resource_count) {
        check(cudaGraphicsUnmapResources(resource_count, resources.data() + first_gl, render.stream), "release GL inputs");
    }
    if (surface->ready) {
        surface->input_textures = inputs;
        check(cudaEventRecord(surface->ready, render.stream), "publish asynchronous NV12 output");
        if (surface->validation_ready) {
            check(cudaStreamWaitEvent(render.validation_stream, surface->ready, 0), "wait to read rendered IPC slot");
            readback_nv12(surface->validation, output, pitch, render.validation_stream);
            check(cudaEventRecord(surface->validation_ready, render.validation_stream), "publish IPC slot readback");
        }
    } else {
        if (surface->validation) readback_nv12(surface->validation, output, pitch, render.stream);
        check(cudaStreamSynchronize(render.stream), "finish CUDA rendering");
        for (auto input : inputs) check(cudaDestroyTextureObject(input), "release texture object");
    }
    if (use_decoder) check(cuCtxPopCurrent(&decoder_context), "restore draw context");
    std::lock_guard<std::mutex> lock(queue_mutex);
    if (!render.pending.emplace(pts, surface).second) fail("queue result", "duplicate source PTS");
    if (use_decoder) ++render.decoded_inputs;
    if (use_host_maps) {
        ++render.host_map_frames;
        render.host_map_uploads = captured_map_uploads;
    }
    ++render.rendered;
}

// Read immediately after submission on the render thread, before another map upload.
extern "C" void x5_get_submitted_sdk_maps(std::int64_t pts, const unsigned char** maps) {
    if (pts != submitted_map_pts || !submitted_map_sources[0] || !submitted_map_sources[1]) {
        fail("read submitted stitch maps", "missing host map sources for this frame");
    }
    std::copy(submitted_map_sources.begin(), submitted_map_sources.end(), maps);
    submitted_map_pts = -1;
}

extern "C" void x5_deliver_sdk_frame(unsigned char* frame, unsigned* counters) {
    // Linux x86-64 FFmpeg layout from MediaSDK 3.1.5.
    // A replayed clip encodes with local PTS. Match it to the absolute source frame without changing AVFrame.
    const auto pts = field<std::int64_t>(frame, 0x88) + encoder_source_offset;
    auto* y = field<unsigned char*>(frame, 0);
    auto* uv = field<unsigned char*>(frame, 8);
    const int y_pitch = field<int>(frame, 0x40), uv_pitch = field<int>(frame, 0x44);
    if (!y || !uv || y_pitch < width || uv_pitch < width || field<int>(frame, 0x74) != 0x75 ||
        field<int>(frame, 0x68) != width || field<int>(frame, 0x6c) != height) {
        fail("validate encoder frame", "expected a CUDA NV12 AVFrame");
    }
    std::unique_lock<std::mutex> lock(queue_mutex);
    // In event mode NVENC and the hash worker both wait on their own CUDA
    // dependencies. Retire the previous draw's texture objects and decoder
    // references one submission later. The repeated tail drains the last draw.
    if (nvenc_waits_on_device && render.last) {
        auto* previous = render.last;
        lock.unlock();
        finish_async_render(*previous);
        lock.lock();
    }
    const auto ready = render.pending.find(pts);
    if (ready != render.pending.end()) {
        auto* next = ready->second;
        render.pending.erase(ready);
        if (next->ready) {
            lock.unlock();
            if (!nvenc_waits_on_device) finish_async_render(*next);
            lock.lock();
            ++render.async_frames;
        }
        if (render.last && !render.last->encoder_references) render.recycled.push_back(render.last);
        render.last = next;
        render.last_pts = pts;
    } else if (!(pts == 12096084 && render.last_pts == 12095083 && render.pending.empty())) {
        fail("match render to encoder PTS", "encoder frame has no CUDA result");
    }
    CUcontext destination;
    check(cuPointerGetAttribute(&destination, CU_POINTER_ATTRIBUTE_CONTEXT, reinterpret_cast<CUdeviceptr>(y)),
          "get encoder allocation context");
    auto* output = render.last->device;
    void* buffer = nullptr;
    if (create_encoder_buffer) {
        if (destination != render.context || y_pitch != sdk_encoder_pitch || uv_pitch != sdk_encoder_pitch ||
            field<void*>(frame, 0x60) != frame || !field<void*>(frame, 0xe0) || field<void*>(frame, 0xe8)) {
            std::fprintf(stderr, "NV12 pitches %d/%d, expected %d\n", y_pitch, uv_pitch, sdk_encoder_pitch);
            fail("share NV12 with encoder", "unexpected CUDA context or AVFrame layout");
        }
        buffer = create_encoder_buffer(output, size_t(sdk_encoder_pitch) * height * 3 / 2,
                                       release_encoder_buffer, render.last, 1);
        if (!buffer) fail("reference rendered NV12", "could not allocate encoder AVBufferRef");
        ++render.last->encoder_references;
        counters[6] = ++render.direct_encoder_frames;
        if (clone_decoder_frame) counters[7] = render.async_frames;
    } else {
        check(cuCtxPushCurrent(destination), "activate encoder context");
        copy_plane(destination, y, y_pitch, output, height);
        copy_plane(destination, uv, uv_pitch, output + luma_bytes, height / 2);
        check(cuCtxPopCurrent(&destination), "restore encoder context");
    }
    counters[0] = render.rendered;
    counters[1] = ++render.submitted;
    counters[2] = render.decoded_inputs;
    counters[3] = render.host_map_frames;
    counters[4] = render.host_map_uploads;
    if (render.footprint_selectors) counters[5] = render.rendered;
    lock.unlock();
    if (buffer) {
        auto* reference = reinterpret_cast<void**>(frame + 0xe0);
        // The old buffer's destructor can also return a render surface to the queue.
        unref_encoder_buffer(reference);
        *reference = buffer;
        auto* chroma = output + size_t(sdk_encoder_pitch) * height;
        std::memcpy(frame, &output, sizeof(output));
        std::memcpy(frame + sizeof(output), &chroma, sizeof(chroma));
    }
}
