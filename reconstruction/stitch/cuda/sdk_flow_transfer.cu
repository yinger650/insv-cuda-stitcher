#include "line_sampling.cuh"
#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr unsigned rows = 1080, pitch = 512, luma_width = 60, flow_width = 480;
constexpr unsigned luma_words = rows * luma_width / sizeof(std::uint32_t);
constexpr unsigned flow_words = rows * flow_width / sizeof(std::uint32_t);
constexpr unsigned total_words = 2 * (luma_words + flow_words);
constexpr size_t packed_bytes = total_words * sizeof(std::uint32_t);
// In the X5 +/-200 degree grid, the SDK's 2 degree blendFlow updates
// five row pairs. Keep the complete *unblended* result in packed and put
// changed rows immediately before it, contiguous with the two luma planes.
constexpr unsigned first_row = 51, second_row = 1022, band_rows = 5;
constexpr unsigned band_bytes = band_rows * flow_width;
constexpr unsigned patch_bytes = 4 * band_bytes;
constexpr unsigned patch_words = patch_bytes / sizeof(std::uint32_t);
constexpr unsigned compact_bytes = patch_bytes + 2 * rows * luma_width;
#ifdef X5_MAPPED_FLOW
constexpr bool map_upload = true;
#else
constexpr bool map_upload = false;
#endif
constexpr std::array<unsigned, 4> upload_order{0, 1, 2, 3};
constexpr std::array<unsigned, 4> download_order{3, 2, 0, 1};
constexpr std::array<unsigned, 4> offsets{0, luma_words, 2 * luma_words, 2 * luma_words + flow_words};

using SdkTransfer = void* (*)(void*, const void*, const void*, bool, cudaStream_t);
using SdkMemcpy = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind);
SdkTransfer original_upload, original_download;
SdkMemcpy original_memcpy;

struct Planes {
    std::uint32_t* device[4]{};
};

struct Batch {
    Planes planes;
    std::array<unsigned char*, 4> host{};
    const unsigned char* forward_mat = nullptr;
    unsigned next = 0;
};

struct TransferState {
    Batch upload, download;
    Batch* active = nullptr;
    CUcontext context = nullptr;
    unsigned char* staging = nullptr;
    const std::uint32_t* mapped = nullptr;
    std::uint32_t* packed = nullptr;
    bool history = false;
    int replay_frame = -1;
    bool require_host = true;
    bool partial_host = false;
    bool replay_uploaded = false;
    unsigned replay_count = 0;
};

thread_local TransferState transfers;
std::atomic<unsigned> upload_batches{0}, download_batches{0};
std::atomic<unsigned> compact_uploads{0}, compact_downloads{0};

[[noreturn]] void fail(const char* operation, const char* error) {
    std::fprintf(stderr, "CUDA SDK flow transfers: %s (%s)\n", operation, error);
    std::abort();
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

#ifdef X5_SPHERE_MAPS
#include "sdk_sphere_map.cuh"
constexpr size_t reserve_bytes = patch_bytes + sphere::result_bytes;
#else
constexpr size_t reserve_bytes = patch_bytes;
#endif

template<bool upload, bool compact>
__global__ void copy_packed_planes(std::uint32_t* packed, Planes planes,
                                   const std::uint32_t* updates = nullptr) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_words) return;
    unsigned slot, intra, width;
    if (index < 2 * luma_words) {
        slot = index / luma_words;
        intra = index % luma_words;
        width = luma_width / sizeof(std::uint32_t);
    } else {
        const unsigned flow = index - 2 * luma_words;
        slot = 2 + flow / flow_words;
        intra = flow % flow_words;
        width = flow_width / sizeof(std::uint32_t);
    }
    auto& device = planes.device[slot][(intra / width) * (pitch / sizeof(std::uint32_t)) + intra % width];
    if constexpr (compact) {
        // Only compact uploads can read from mapped host memory. All other
        // flow rows come from the last dense result in device memory.
        if constexpr (upload) {
            if (slot < 2) {
                device = updates[index];
                return;
            }
        }
        if (slot >= 2) {
            const unsigned row = intra / width;
            const unsigned start = row >= second_row ? second_row : first_row;
            if (row - start < band_rows) {
                const unsigned band = 2 * (slot - 2) + (start == second_row);
                const unsigned pos = (band * band_rows + row - start) * width + intra % width;
                if constexpr (upload) {
                    device = (updates - patch_words)[pos];
                    return;
                } else {
                    (packed - patch_words)[pos] = device;
                }
            }
        }
    }
    if constexpr (upload) device = packed[index];
    else packed[index] = device;
}

bool unchanged_outside_bands(const Batch& batch) {
    if (!transfers.history) return false;
    for (unsigned slot : {2u, 3u}) {
        const auto* previous = transfers.staging + offsets[slot] * sizeof(std::uint32_t);
        const auto* current = batch.host[slot];
        const auto changed = [&](unsigned begin, unsigned end) {
            return std::memcmp(previous + begin * flow_width, current + begin * flow_width,
                               (end - begin) * flow_width) != 0;
        };
        if (changed(0, first_row) || changed(first_row + band_rows, second_row) ||
            changed(second_row + band_rows, rows)) return false;
    }
    return true;
}

template<bool upload>
void transfer_host(Batch& batch, bool compact) {
    const auto copy = [](unsigned char* staging, unsigned char* host, unsigned size) {
        if constexpr (upload) std::memcpy(staging, host, size);
        else std::memcpy(host, staging, size);
    };
    for (unsigned i = 0; i < 4; ++i) {
        if (compact && i >= 2) {
            auto* bands = transfers.staging - patch_bytes + 2 * (i - 2) * band_bytes;
            copy(bands, batch.host[i] + first_row * flow_width, band_bytes);
            copy(bands + band_bytes, batch.host[i] + second_row * flow_width, band_bytes);
        } else {
            copy(transfers.staging + offsets[i] * sizeof(std::uint32_t), batch.host[i],
                 rows * (i < 2 ? luma_width : flow_width));
        }
    }
}

// Checkpoint replay without sphere map tasks can leave
// intermediate CPU flow rows stale. Classification reads both complete
// planes every 30 frames. Dense checkpoints also need them before the
// next upload. Compact checkpoints read only the two blend bands per side.
void check_replay(const Batch& batch, bool upload) {
    if (transfers.replay_frame < 0) return;
    const auto* blender = batch.forward_mat - 0xc58;
    const auto field = [blender](size_t offset, auto expected) {
        decltype(expected) actual;
        std::memcpy(&actual, blender + offset, sizeof(actual));
        return actual == expected;
    };
    if (transfers.replay_uploaded == upload || !field(0x3cc, 1080) ||
        !field(0x3e0, -200.f) || !field(0x3e4, 200.f) ||
        !field(0x4e8, transfers.replay_frame) || !field(0x4ec, 30) ||
        blender[0x4f4] != 1 || blender[0x2a] || blender[0x446] || blender[0x559]) {
        fail("replay flow", "unexpected X5 geometry, classification interval or frame order");
    }
    transfers.replay_uploaded = upload;
    if (!upload) ++transfers.replay_count;
}

void execute(Batch& batch, bool upload) {
    CUcontext current;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current) fail("identify copy context", "no active context");
    if (!transfers.context) {
        transfers.context = current;
        if constexpr (map_upload) {
            check(cudaHostAlloc(&transfers.staging, packed_bytes + reserve_bytes, cudaHostAllocMapped),
                  "allocate mapped flow staging");
            std::uint32_t* base = nullptr;
            check(cudaHostGetDevicePointer(&base, transfers.staging, 0), "map flow staging");
            transfers.mapped = base + reserve_bytes / sizeof(std::uint32_t);
        } else {
            check(cudaMallocHost(&transfers.staging, packed_bytes + reserve_bytes), "allocate pinned staging");
        }
        check(cudaMalloc(&transfers.packed, packed_bytes + reserve_bytes), "allocate packed device buffer");
        transfers.staging += reserve_bytes;
        transfers.packed += reserve_bytes / sizeof(std::uint32_t);
    }
    if (transfers.context != current) fail("identify copy context", "context changed");

    // The SDK's synchronous cudaMemcpy2D uses the legacy default stream.
    const auto stream = cudaStreamLegacy;
    constexpr unsigned threads = 256, blocks = (total_words + threads - 1) / threads;
    check_replay(batch, upload);
#ifdef X5_SPHERE_MAPS
    if (upload && sphere::state.original[0]) {
        if (!sphere::state.gpu) sphere::prepare(batch);
        else if (batch.forward_mat != sphere::state.blender + 0xc58) fail("line sphere", "unexpected upload source");
        transfers.require_host = sphere::state.verify || sphere::state.produced % 30 == 0;
    }
#endif
    // After a compact download the non-band rows are not current on the CPU.
    // They must be unchanged. Check these disjoint bytes during the upload.
    const bool deferred = upload && transfers.partial_host;
    const bool compact = upload ? (deferred || unchanged_outside_bands(batch)) : !transfers.require_host;
    const size_t bytes = compact ? compact_bytes : packed_bytes;
    auto* host = transfers.staging - (compact ? patch_bytes : 0);
    auto* device = transfers.packed - (compact ? patch_words : 0);
    if (upload) {
        transfer_host<true>(batch, compact);
        if (!compact || !map_upload)
            check(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream),
                  "upload packed flow inputs");
        if (compact) {
            // The upload stream is synchronized below before staging is reused.
            const auto* updates = map_upload ? transfers.mapped : transfers.packed;
            copy_packed_planes<true, true><<<blocks, threads, 0, stream>>>(transfers.packed, batch.planes, updates);
            compact_uploads.fetch_add(1, std::memory_order_relaxed);
        } else {
            copy_packed_planes<true, false><<<blocks, threads, 0, stream>>>(transfers.packed, batch.planes);
        }
        check(cudaGetLastError(), "scatter flow inputs");
        if (deferred && !unchanged_outside_bands(batch))
            fail("replay flow", "unexpected change to deferred CPU rows");
        transfers.history = false;
        check(cudaStreamSynchronize(stream), "publish flow inputs");
        upload_batches.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (compact) {
            copy_packed_planes<false, true><<<blocks, threads, 0, stream>>>(transfers.packed, batch.planes);
            compact_downloads.fetch_add(1, std::memory_order_relaxed);
        } else {
            copy_packed_planes<false, false><<<blocks, threads, 0, stream>>>(transfers.packed, batch.planes);
        }
        check(cudaGetLastError(), "gather flow outputs");
#ifdef X5_SPHERE_MAPS
        // Prefix both full and compact transfers with exactly the active
        // coordinates. A single copy also publishes the luma and blend bands.
        size_t prefix = 0;
        if (sphere::state.original[0]) {
            prefix = sphere::result_bytes;
            auto* output = reinterpret_cast<float2*>(device - prefix / sizeof(std::uint32_t));
            const auto* flows = reinterpret_cast<const float2*>(transfers.packed + 2 * luma_words);
            sphere::project<<<dim3((sphere::active + threads - 1) / threads, 2), threads, 0, stream>>>(
                sphere::state.gpu, flows, output);
            check(cudaGetLastError(), "project line sphere maps");
            sphere::state.result = reinterpret_cast<float2*>(host - prefix);
        }
#else
        constexpr size_t prefix = 0;
#endif
        check(cudaMemcpyAsync(host - prefix, device - prefix / sizeof(std::uint32_t), bytes + prefix,
                              cudaMemcpyDeviceToHost, stream),
              "download packed flow outputs");
#ifdef X5_SPHERE_MAPS
        // The device uses immutable, owned tables. Validate the SDK copies
        // before publishing the result, in parallel with the device work.
        if (sphere::state.original[0] && sphere::state.produced > 0)
            sphere::prepare(batch);
        if (sphere::state.original[0]) ++sphere::state.produced;
#endif
        check(cudaStreamSynchronize(stream), "publish flow outputs");
        transfer_host<false>(batch, compact);
        transfers.partial_host = compact;
        transfers.history = true;
        download_batches.fetch_add(1, std::memory_order_relaxed);
    }
    batch = {};
}

void* sdk_transfer(void* result, const void* object, const void* mat, bool sync, cudaStream_t stream, bool upload) {
    auto& batch = upload ? transfers.upload : transfers.download;
    if (transfers.active || !sync || stream) fail("enter flow transfer", "unexpected nested or asynchronous call");
    const unsigned operation = batch.next;
    if ((upload ? upload_order : download_order)[operation] == 2) {
        batch.forward_mat = static_cast<const unsigned char*>(mat);
    }
    transfers.active = &batch;
    auto* status = (upload ? original_upload : original_download)(result, object, mat, sync, stream);
    transfers.active = nullptr;
    if (batch.next != operation + 1) fail("capture flow transfer", "SDK did not submit exactly one copy");
    if (batch.next == 4) execute(batch, upload);
    return status;
}

}  // namespace

extern "C" void x5_configure_flow_transfers(SdkTransfer upload, SdkTransfer download, SdkMemcpy copy) {
    original_upload = upload;
    original_download = download;
    original_memcpy = copy;
}

extern "C" void* x5_flow_upload(void* result, const void* object, const void* mat, bool sync, cudaStream_t stream) {
    return sdk_transfer(result, object, mat, sync, stream, true);
}

extern "C" void* x5_flow_download(void* result, const void* object, const void* mat, bool sync, cudaStream_t stream) {
    return sdk_transfer(result, object, mat, sync, stream, false);
}

extern "C" cudaError_t x5_capture_flow_memcpy(void* dst, size_t dst_pitch, const void* src, size_t src_pitch,
                                             size_t width, size_t height, cudaMemcpyKind kind) {
    auto* batch = transfers.active;
    if (!batch) return original_memcpy(dst, dst_pitch, src, src_pitch, width, height, kind);
    const bool upload = batch == &transfers.upload;
    const auto& order = upload ? upload_order : download_order;
    if (batch->next >= order.size()) fail("capture flow transfer", "too many planes");
    const unsigned slot = order[batch->next];
    const unsigned expected_width = slot < 2 ? luma_width : flow_width;
    if (!src || !dst || width != expected_width || height != rows ||
        dst_pitch != (upload ? pitch : expected_width) || src_pitch != (upload ? expected_width : pitch) ||
        kind != (upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost)) {
        fail("capture flow transfer", "unexpected plane layout or direction");
    }
    batch->planes.device[slot] = reinterpret_cast<std::uint32_t*>(upload ? dst : const_cast<void*>(src));
    batch->host[slot] = static_cast<unsigned char*>(upload ? const_cast<void*>(src) : dst);
    ++batch->next;
    return cudaSuccess;
}

extern "C" void x5_flow_transfer_counts(unsigned* counters) {
    counters[0] = upload_batches.load(std::memory_order_relaxed);
    counters[1] = download_batches.load(std::memory_order_relaxed);
}

extern "C" void x5_compact_flow_counts(unsigned* counters) {
    counters[0] = compact_uploads.load(std::memory_order_relaxed);
    counters[1] = compact_downloads.load(std::memory_order_relaxed);
}

extern "C" unsigned x5_mapped_flow_uploads() {
    return map_upload ? compact_uploads.load(std::memory_order_relaxed) : 0;
}

extern "C" void x5_flow_replay_frame(int frame, bool need_output) {
    if (transfers.replay_uploaded || (frame >= 0 && static_cast<unsigned>(frame) != transfers.replay_count) ||
        (frame < 0 && (transfers.partial_host || transfers.replay_frame < 0 ||
                       transfers.replay_count != static_cast<unsigned>(transfers.replay_frame + 1)))) {
        fail("mark replay flow", "incomplete transfer sequence");
    }
    transfers.replay_frame = frame;
    transfers.require_host = frame < 0 || frame % 30 == 0 || need_output;
}
#ifdef X5_SPHERE_MAPS
extern "C" void x5_left_map(void* m, void* f, void* a, void* c, void* out, int mode) {
    sphere::update(0, m, f, a, c, out, mode);
}
extern "C" void x5_right_map(void* m, void* f, void* a, void* c, void* out, int mode) {
    sphere::update(1, m, f, a, c, out, mode);
}
extern "C" void x5_configure_sphere(sphere::Update left, sphere::Update right, int verify) {
    sphere::state.original[0] = left;
    sphere::state.original[1] = right;
    sphere::state.verify = verify != 0;
}
extern "C" void x5_sphere_counts(unsigned* counters) {
    counters[0] = sphere::state.consumed[0].load();
    counters[1] = sphere::state.consumed[1].load();
    counters[2] = sphere::state.verify;
}

#endif
