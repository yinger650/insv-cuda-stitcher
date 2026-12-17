#include <cuda.h>
#include <cuda_runtime_api.h>
#ifdef X5_FDS_STEP_GRAPH
#include "sdk_fds_step.hpp"
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

// CUDA 11 launch stubs in the verified MediaSDK 3.1.5 Linux ELF.
constexpr std::array<std::uintptr_t, 2> forward{0x6acdf30, 0x6ace8b0};
constexpr std::array<std::uintptr_t, 2> backward{0x6ace060, 0x6ace9e0};
constexpr std::array<const char*, 2> pair_names{"fds_pair_first", "fds_pair_history"};
constexpr std::array<unsigned, 38> parameter_bytes{
    8, 24, 24, 24, 24, 24, 24, 24, 8, 8, 24, 8, 8, 8, 8, 8, 4, 4, 4,
    4, 4, 4, 8, 8, 4, 1, 1, 1, 1, 1, 1, 4, 24, 24, 8, 8, 4, 4,
};

using Launch = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
std::uintptr_t sdk_base;
Launch native_launch;
std::string cubin_path;
std::atomic<unsigned> paired{0}, split{0}, specialized{0}, wave_launches{0};

struct Pending {
    int variant = -1;
    const void* function = nullptr;
    dim3 grid, block;
    cudaStream_t stream = nullptr;
    alignas(8) std::array<std::array<unsigned char, 24>, parameter_bytes.size()> parameters{};
    std::array<void*, parameter_bytes.size()> argv{};
};

thread_local Pending pending;
thread_local CUcontext loaded_context;
thread_local std::array<CUfunction, 2> kernels{};
thread_local bool wavefront = false;
struct Guard {
    unsigned arg, offset, width;
    std::uint32_t bits;

    bool matches(void** args) const {
        auto* field = static_cast<const unsigned char*>(args[arg]) + offset;
        if (width == 1) return *field == bits;
        std::uint32_t value;
        std::memcpy(&value, field, sizeof(value));
        return value == bits;
    }
};

struct Specialization {
    CUfunction function;
    unsigned grid;
    std::vector<Guard> guards;
};
thread_local std::array<std::vector<Specialization>, 2> specializations;

[[noreturn]] void fail(const char* action, int status) {
    std::fprintf(stderr, "CUDA FDS pair failed to %s (%d)\n", action, status);
    std::abort();
}

void check(CUresult status, const char* action) {
    if (status != CUDA_SUCCESS) fail(action, status);
}

void load_specializations(CUmodule module) {
    CUdeviceptr address;
    size_t bytes;
    const auto status = cuModuleGetGlobal(&address, &bytes, module, "x5_inverse_host_profiles");
    if (status == CUDA_ERROR_NOT_FOUND) return;
    check(status, "locate the host specialization table");
    if (bytes < sizeof(std::uint32_t) || bytes % sizeof(std::uint32_t)) fail("read the specialization table size", 0);
    std::vector<std::uint32_t> words(bytes / sizeof(std::uint32_t));
    check(cuMemcpyDtoH(words.data(), address, bytes), "read the host specialization table");
    size_t position = 1;
    for (unsigned i = 0; i < words[0]; ++i) {
        if (words.size() - position < 3) fail("read a specialization header", 0);
        const unsigned variant = words[position++], grid = words[position++], count = words[position++];
        if (variant >= kernels.size() || !count || count > (words.size() - position) / 2) {
            fail("validate the specialization header", 0);
        }
        Specialization entry{{}, grid, {}};
        for (unsigned j = 0; j < count; ++j) {
            const auto field = words[position++], bits = words[position++];
            Guard guard{field >> 16, field >> 8 & 255, field & 255, bits};
            if (guard.arg >= parameter_bytes.size() || (guard.width != 1 && guard.width != 4) ||
                guard.offset + guard.width > parameter_bytes[guard.arg]) fail("validate a specialization argument", 0);
            entry.guards.push_back(guard);
        }
        const auto name = "fds_pair_host_" + std::to_string(i);
        check(cuModuleGetFunction(&entry.function, module, name.c_str()), "load a host-specialized kernel");
        specializations[variant].push_back(std::move(entry));
    }
    if (position != words.size()) fail("validate the specialization table layout", 0);
}

CUfunction kernel(int variant, unsigned grid, void** args) {
    CUcontext context;
    check(cuCtxGetCurrent(&context), "query the FDS context");
    if (!context) fail("find the FDS context", 0);
    if (loaded_context && loaded_context != context) fail("reuse the FDS context", 0);
    if (!loaded_context) {
        CUmodule module;
        check(cuModuleLoad(&module, cubin_path.c_str()), "load the paired cubin");
        for (unsigned i = 0; i < kernels.size(); ++i) {
            check(cuModuleGetFunction(&kernels[i], module, pair_names[i]), "load the paired kernel");
        }
        load_specializations(module);
        CUdeviceptr address;
        size_t size;
        auto status = cuModuleGetGlobal(&address, &size, module, "x5_inverse_wavefront");
        if (status != CUDA_ERROR_NOT_FOUND) {
            check(status, "look up the wavefront marker");
            if (size != sizeof(unsigned) || !specializations[0].empty() || !specializations[1].empty())
                fail("validate the wavefront cubin", 0);
            wavefront = true;
        }
        // The owned process keeps the FDS contexts and this module until exit.
        loaded_context = context;
    }
    for (const auto& profile : specializations[variant]) {
        if (grid != profile.grid) continue;
        bool matches = true;
        for (const auto& guard : profile.guards) {
            if (!guard.matches(args)) {
                matches = false;
                break;
            }
        }
        if (matches) {
            specialized.fetch_add(1, std::memory_order_relaxed);
            return profile.function;
        }
    }
    return kernels[variant];
}

bool same_parameters(void** args) {
    for (unsigned i = 0; i < parameter_bytes.size(); ++i) {
        auto* saved = pending.parameters[i].data();
        auto* current = static_cast<const unsigned char*>(args[i]);
        const unsigned bytes = parameter_bytes[i];
        if (bytes == 24) {
            // Four bytes of padding in CudBuffer2DDev are outside its fields.
            if (std::memcmp(saved, current, 12) || std::memcmp(saved + 16, current + 16, 8)) return false;
        } else if (std::memcmp(saved, current, bytes)) return false;
    }
    return true;
}

bool same_launch(dim3 grid, dim3 block, size_t shared, cudaStream_t stream) {
    return shared == 0 && pending.stream == stream && pending.grid.x == grid.x &&
        pending.grid.y == grid.y && pending.grid.z == grid.z &&
        pending.block.x == block.x && pending.block.y == block.y && pending.block.z == block.z;
}

void flush() {
#ifdef X5_FDS_STEP_GRAPH
    if (x5_step_active()) fail("keep a graph search paired", 0);
#endif
    const auto status = native_launch(pending.function, pending.grid, pending.block, pending.argv.data(),
                                      0, pending.stream);
    pending.variant = -1;
    if (status != cudaSuccess) fail("enqueue a deferred native forward kernel", status);
    split.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

extern "C" void x5_configure_inverse_pair(void* base, Launch original, const char* cubin) {
    sdk_base = reinterpret_cast<std::uintptr_t>(base);
    native_launch = original;
    cubin_path = cubin;
}

extern "C" cudaError_t x5_launch_inverse_pair(const void* function, dim3 grid, dim3 block, void** args,
                                             size_t shared, cudaStream_t stream) {
    const auto offset = reinterpret_cast<std::uintptr_t>(function) - sdk_base;
    if (pending.variant >= 0) {
        const int variant = pending.variant;
        if (offset == backward[variant] && same_launch(grid, block, shared, stream) && same_parameters(args)) {
            const auto function_pair = kernel(variant, grid.x, args);
            const unsigned columns = wavefront ? (grid.x == 9 ? 3 : 8) : 1;
            bool replay = false;
#ifdef X5_FDS_STEP_GRAPH
            replay = x5_step_launch(stream, nullptr, grid, dim3(block.x, columns, block.z), 0, args, function_pair);
#endif
            if (!replay) {
                check(cuLaunchKernel(function_pair, grid.x, grid.y, grid.z, block.x, columns, block.z,
                                     0, stream, args, nullptr), "enqueue the paired kernel");
            }
            pending.variant = -1;
            paired.fetch_add(1, std::memory_order_relaxed);
            if (wavefront) wave_launches.fetch_add(1, std::memory_order_relaxed);
            return cudaSuccess;
        }
        flush();
    }
    const int variant = offset == forward[0] ? 0 : offset == forward[1] ? 1 : -1;
    if (variant < 0 || !stream || shared != 0 || grid.y != 1 || grid.z != 1 ||
        (grid.x != 9 && grid.x != 18) || block.x != 32 || block.y != 1 || block.z != 1) {
#ifdef X5_FDS_STEP_GRAPH
        if (x5_step_launch(stream, function, grid, block, shared, args)) return cudaSuccess;
#endif
        return native_launch(function, grid, block, args, shared, stream);
    }
    pending.variant = variant;
    pending.function = function;
    pending.grid = grid;
    pending.block = block;
    pending.stream = stream;
    for (unsigned i = 0; i < parameter_bytes.size(); ++i) {
        auto& stored = pending.parameters[i];
        std::memcpy(stored.data(), args[i], parameter_bytes[i]);
        pending.argv[i] = stored.data();
    }
    return cudaSuccess;
}

extern "C" unsigned x5_sdk_inverse_pairs() { return paired.load(std::memory_order_relaxed); }
extern "C" unsigned x5_sdk_inverse_splits() { return split.load(std::memory_order_relaxed); }
extern "C" unsigned x5_sdk_inverse_specialized() { return specialized.load(std::memory_order_relaxed); }
extern "C" unsigned x5_sdk_inverse_wave_launches() { return wave_launches.load(std::memory_order_relaxed); }
