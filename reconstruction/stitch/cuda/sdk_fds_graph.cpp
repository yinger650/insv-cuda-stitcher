#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr unsigned max_arguments = 5;
constexpr unsigned max_launches = 26;

// Each CUDA function is the SDK's registered host stub. Argument sizes were
// checked against the driver ABI on the X5 OPTFLOW path.
struct Signature {
    uintptr_t offset;
    std::array<unsigned char, max_arguments> bytes;
};
constexpr std::array pyramid_pass{
    Signature{0x6a7dae0, {24, 24, 8}}, Signature{0x6a7dae0, {24, 24, 8}},
    Signature{0x6a7dbf0, {24, 24, 4, 4}}, Signature{0x6a7dbf0, {24, 24, 4, 4}},
    Signature{0x6a7dd00, {24, 24, 4, 4}}, Signature{0x6a7dd00, {24, 24, 4, 4}},
    Signature{0x6a7ddf0, {24, 24, 24, 4}},
    Signature{0x6a7e0d0, {24, 24, 2}}, Signature{0x6a7e0d0, {24, 24, 2}},
    Signature{0x6a7e480, {24, 24, 24}}, Signature{0x6a95630, {24, 24, 24}},
    Signature{0x6a7e2b0, {24, 24, 2}}, Signature{0x6a7e8b0, {24, 24, 4, 4, 4}},
};
constexpr std::array mask_pass{
    Signature{0x6a7ec50, {24, 4}}, Signature{0x6a7dae0, {24, 24, 8}}, Signature{0x6a7dae0, {24, 24, 8}},
    Signature{0x6a7f5b0, {16, 1}}, Signature{0x6a7f5b0, {16, 1}},
    Signature{0x6a7f130, {16, 16}}, Signature{0x6a7f220, {16, 16}},
};
// C++ passes the result storage and non-trivial by-value SDK objects indirectly.
using FdsCalc = void* (*)(void*, const unsigned char*, void*, void*, void*, void*, void*);
using KernelLaunch = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
using GraphCreate = cudaError_t (*)(cudaGraph_t*, unsigned);
using GraphAddKernel = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t,
                                      const cudaKernelNodeParams*);
using GraphInstantiate = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, cudaGraphNode_t*, char*, size_t);
using GraphLaunch = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphSetKernel = cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const cudaKernelNodeParams*);
using GraphDestroy = cudaError_t (*)(cudaGraph_t);

uintptr_t sdk_base;
FdsCalc native_calc;
KernelLaunch native_launch;
GraphCreate graph_create;
GraphAddKernel graph_add_kernel;
GraphInstantiate graph_instantiate;
GraphLaunch graph_launch;
GraphSetKernel graph_set_kernel;
GraphDestroy graph_destroy;
std::atomic<unsigned> graph_batches{0}, graph_kernels{0}, graph_updates{0}, native_flushes{0}, graph_errors{0};

struct Launch {
    dim3 grid, block;
    const Signature* signature = nullptr;
    std::array<std::array<uint64_t, 3>, max_arguments> storage;
};

struct Graph {
    cudaGraph_t definition = nullptr; // Retains node handles for executable updates.
    cudaGraphExec_t execution = nullptr;
    std::array<cudaGraphNode_t, max_launches> nodes{};
    std::array<Launch, max_launches> values;
};

struct State {
    bool active = false;
    bool unavailable = false;
    unsigned phase = 0;
    unsigned count = 0;
    cudaStream_t stream = nullptr;
    CUcontext context = nullptr;
    std::array<Launch, max_launches> queued;
    std::array<Graph, 2> graphs;
};

thread_local State state;

template <typename T>
T field(const unsigned char* base, size_t offset) {
    T value;
    std::memcpy(&value, base + offset, sizeof(value));
    return value;
}

const Signature& expected(unsigned phase, unsigned index) {
    return phase == 0 ? pyramid_pass[index % pyramid_pass.size()] : mask_pass[index];
}

unsigned phase_size(unsigned phase) {
    return phase == 0 ? 2 * pyramid_pass.size() : mask_pass.size();
}

std::array<void*, max_arguments> argument_pointers(Launch& launch) {
    std::array<void*, max_arguments> result{};
    for (unsigned i = 0; i < max_arguments && launch.signature->bytes[i]; ++i) {
        result[i] = launch.storage[i].data();
    }
    return result;
}

bool same_shape(dim3 a, dim3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

bool same_parameters(const Launch& a, const Launch& b) {
    if (!same_shape(a.grid, b.grid) || !same_shape(a.block, b.block)) return false;
    for (unsigned i = 0; i < max_arguments && a.signature->bytes[i]; ++i) {
        if (std::memcmp(a.storage[i].data(), b.storage[i].data(), a.signature->bytes[i])) return false;
    }
    return true;
}

cudaKernelNodeParams params(Launch& launch, std::array<void*, max_arguments>& values) {
    values = argument_pointers(launch);
    cudaKernelNodeParams param{};
    param.func = reinterpret_cast<void*>(sdk_base + launch.signature->offset);
    param.gridDim = launch.grid;
    param.blockDim = launch.block;
    param.kernelParams = values.data();
    return param;
}

bool build(Graph& graph, unsigned count) {
    cudaGraph_t definition;
    if (graph_create(&definition, 0) != cudaSuccess) return false;
    for (unsigned i = 0; i < count; ++i) {
        std::array<void*, max_arguments> values;
        auto param = params(state.queued[i], values);
        if (graph_add_kernel(&graph.nodes[i], definition, i ? &graph.nodes[i - 1] : nullptr, i ? 1 : 0,
                             &param) != cudaSuccess) {
            graph_destroy(definition);
            return false;
        }
        graph.values[i] = state.queued[i];
    }
    const auto status = graph_instantiate(&graph.execution, definition, nullptr, nullptr, 0);
    if (status == cudaSuccess) {
        graph.definition = definition;
    } else {
        graph_destroy(definition);
    }
    return status == cudaSuccess;
}

bool submit_graph(unsigned count) {
    auto& graph = state.graphs[state.phase];
    if (!graph.execution) {
        if (!build(graph, count)) return false;
    } else {
        for (unsigned i = 0; i < count; ++i) {
            if (same_parameters(state.queued[i], graph.values[i])) continue;
            std::array<void*, max_arguments> values;
            auto param = params(state.queued[i], values);
            if (graph_set_kernel(graph.execution, graph.nodes[i], &param) != cudaSuccess) return false;
            graph.values[i] = state.queued[i];
            graph_updates.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return graph_launch(graph.execution, state.stream) == cudaSuccess;
}

void submit_native(unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        auto& launch = state.queued[i];
        auto values = argument_pointers(launch);
        const auto* entry = reinterpret_cast<const void*>(sdk_base + launch.signature->offset);
        const auto status = native_launch(entry, launch.grid, launch.block, values.data(), 0, state.stream);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "FDS Graph fallback failed to submit kernel (%d)\n", status);
            std::abort();
        }
    }
    native_flushes.fetch_add(count, std::memory_order_relaxed);
}
}  // namespace

extern "C" void x5_configure_fds_graph(void* base, FdsCalc calc, KernelLaunch launch, GraphCreate create,
                                      GraphAddKernel add_kernel, GraphInstantiate instantiate,
                                      GraphLaunch replay, GraphSetKernel set_kernel, GraphDestroy destroy) {
    sdk_base = reinterpret_cast<uintptr_t>(base);
    native_calc = calc;
    native_launch = launch;
    graph_create = create;
    graph_add_kernel = add_kernel;
    graph_instantiate = instantiate;
    graph_launch = replay;
    graph_set_kernel = set_kernel;
    graph_destroy = destroy;
}

extern "C" void x5_fds_graph_barrier() {
    if (!state.count) return;
    const auto count = state.count;
    state.active = false;
    state.count = 0;
    submit_native(count);
}

extern "C" void* x5_fds_graph_calc(void* result, const unsigned char* fds, void* first, void* second,
                                  void* third, void* pyramid, void* last) {
    x5_fds_graph_barrier();
    // FDS uses a private CUDA stream for each 8x178 seam.
    if (!state.unavailable && field<int>(fds, 0x4c) == 8 && field<int>(fds, 0x50) == 178) {
        const auto stream = field<cudaStream_t>(fds, 0xec0);
        CUcontext context;
        if (stream && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context &&
            (!state.context || (context == state.context && stream == state.stream))) {
            state.context = context;
            state.stream = stream;
            state.active = true;
            state.phase = 0;
        }
    }
    auto* value = native_calc(result, fds, first, second, third, pyramid, last);
    x5_fds_graph_barrier();
    state.active = false;
    return value;
}

extern "C" cudaError_t x5_fds_graph_enqueue(const void* function, dim3 grid, dim3 block, void** values,
                                            size_t shared, cudaStream_t stream) {
    if (!state.active) return native_launch(function, grid, block, values, shared, stream);
    const auto& signature = expected(state.phase, state.count);
    if (stream != state.stream || shared != 0 || sdk_base + signature.offset != reinterpret_cast<uintptr_t>(function)) {
        x5_fds_graph_barrier();
        state.active = false;
        return native_launch(function, grid, block, values, shared, stream);
    }
    // CUDA takes the launch values by copy. The SDK can reuse the stack
    // backing its argv before we see the next kernel in this batch.
    auto& current = state.queued[state.count++];
    current.signature = &signature;
    current.grid = grid;
    current.block = block;
    for (unsigned i = 0; i < max_arguments && signature.bytes[i]; ++i) {
        std::memcpy(current.storage[i].data(), values[i], signature.bytes[i]);
    }
    if (state.count != phase_size(state.phase)) return cudaSuccess;
    const auto count = state.count;
    state.count = 0; // Graph API calls can themselves encounter a barrier hook.
    if (!submit_graph(count)) {
        submit_native(count);
        state.unavailable = true;
        state.active = false;
        graph_errors.fetch_add(1, std::memory_order_relaxed);
        return cudaSuccess;
    }
    graph_batches.fetch_add(1, std::memory_order_relaxed);
    graph_kernels.fetch_add(count, std::memory_order_relaxed);
    if (++state.phase == state.graphs.size()) state.active = false;
    return cudaSuccess;
}

extern "C" void x5_fds_graph_counts(unsigned* values) {
    values[0] = graph_batches.load(std::memory_order_relaxed);
    values[1] = graph_kernels.load(std::memory_order_relaxed);
    values[2] = graph_updates.load(std::memory_order_relaxed);
    values[3] = native_flushes.load(std::memory_order_relaxed);
    values[4] = graph_errors.load(std::memory_order_relaxed);
}
