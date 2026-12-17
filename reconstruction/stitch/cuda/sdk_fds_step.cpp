#include "sdk_fds_step.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

// Some build hosts use CUDA headers older than the installed driver.
extern "C" CUresult CUDAAPI cuFuncGetParamInfo(CUfunction, size_t, size_t*, size_t*);

namespace {
constexpr unsigned warmup = 8;
constexpr unsigned launches = 57;
using Wait = int (*)(cudaStream_t);
using Empty = bool (*)(const void*);
Wait synchronize;
Empty matrix_empty;
const void* first_pyramid;
std::atomic<unsigned> graphs{0}, steps{0}, changes{0};

[[noreturn]] void stop(const char* what, int detail) {
    std::fprintf(stderr, "X5 FDS graph: %s (%d)\n", what, detail);
    std::abort();
}

void require(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) stop(what, result);
}

struct Node {
    const void* stub = nullptr;
    CUfunction pair = nullptr;
    CUgraphNode handle = nullptr;
    CUDA_KERNEL_NODE_PARAMS params{};
    std::vector<unsigned char> sizes, saved;

    void bind(CUgraphNode node) {
        handle = node;
        require(cuGraphKernelNodeGetParams(node, &params), "read captured kernel");
        if (!params.func || !params.kernelParams || params.extra || (pair && params.func != pair))
            stop("unexpected captured kernel ABI", 0);
        if (stub) {
            for (size_t i = 0; ; ++i) {
                size_t offset, bytes;
                auto status = cuFuncGetParamInfo(params.func, i, &offset, &bytes);
                if (status == CUDA_ERROR_INVALID_VALUE) break;
                require(status, "read kernel ABI");
                if (!bytes || bytes > 24 || i >= 13) stop("unexpected SDK parameter", i);
                sizes.push_back(bytes);
                auto* src = static_cast<unsigned char*>(params.kernelParams[i]);
                saved.insert(saved.end(), src, src + bytes);
            }
            if (sizes.empty()) stop("missing SDK parameters", 0);
        }
        params.kernelParams = nullptr;
    }

    bool changed(void** args) {
        auto* dst = saved.data();
        bool dirty = false;
        for (auto bytes : sizes) {
            const auto* src = static_cast<const unsigned char*>(*args++);
            // The 24-byte CudBuffer2DDev contains four padding bytes.
            if (bytes == 24 ? std::memcmp(dst, src, 12) || std::memcmp(dst + 16, src + 16, 8)
                            : std::memcmp(dst, src, bytes)) {
                std::memcpy(dst, src, bytes);
                dirty = true;
            }
            dst += bytes;
        }
        return dirty;
    }
};

struct Step {
    cudaStream_t stream = nullptr;
    unsigned completed = 0, index = 0;
    StepMode mode = StepMode::native;
    CUgraph graph = nullptr;
    CUgraphExec exec = nullptr;
    std::array<Node, launches> nodes;
    const unsigned char* fine = nullptr;
    unsigned char* coarse = nullptr;
    x5::ActiveMedianBand band{};
    bool pyramid = false;

    void begin() {
        index = 0;
        pyramid = false;
        mode = exec ? StepMode::replay : StepMode::capture;
        if (!exec) require(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_RELAXED), "begin capture");
    }

    void instantiate() {
        require(cuStreamEndCapture(stream, &graph), "end capture");
        size_t n = 0;
        require(cuGraphGetNodes(graph, nullptr, &n), "count nodes");
        if (n != launches) stop("unexpected graph size", n);
        CUgraphNode next;
        n = 1;
        require(cuGraphGetRootNodes(graph, &next, &n), "find root");
        // Capture order is defined by the stream edges, not enumeration order.
        for (auto& node : nodes) {
            if (n != 1 || !next) stop("expected a linear stream", n);
            node.bind(next);
            n = 1;
            require(cuGraphNodeGetDependentNodes(node.handle, &next, &n), "walk stream");
        }
        if (n) stop("unexpected graph tail", n);
        require(cuGraphInstantiate(&exec, graph, 0), "instantiate");
        graphs.fetch_add(1, std::memory_order_relaxed);
    }

    void finish() {
        if (index != launches || !pyramid || !fine || !band.flow) stop("incomplete step", index);
        if (!exec) instantiate();
        require(cuGraphLaunch(exec, stream), "launch");
        steps.fetch_add(1, std::memory_order_relaxed);
        mode = StepMode::native;
    }
};

// Graph objects stay in the worker context until the owned SDK process exits.
thread_local std::unique_ptr<Step> worker;
template <class T>
T field(const unsigned char* fds, size_t offset) {
    T value;
    std::memcpy(&value, fds + offset, sizeof(value));
    return value;
}
} // namespace

bool x5_step_active() {
    return worker && worker->mode != StepMode::native;
}

bool x5_step_launch(cudaStream_t stream, const void* stub, dim3 grid, dim3 block,
                    size_t shared, void** args, CUfunction pair) {
    if (!worker || worker->completed < warmup) return false;
    auto& s = *worker;
    if (s.mode == StepMode::native) {
        if (stream != s.stream || stub != first_pyramid) return false;
        s.begin();
    }
    if (stream != s.stream || s.index >= launches) stop("unexpected SDK launch", s.index);
    auto& node = s.nodes[s.index++];
    if (!s.exec) {
        node.stub = stub;
        node.pair = pair;
        return false;
    }
    auto p = node.params;
    if (stub != node.stub || bool(pair) != bool(node.pair) || grid.x != p.gridDimX || grid.y != p.gridDimY ||
        grid.z != p.gridDimZ || block.x != p.blockDimX || block.y != p.blockDimY ||
        block.z != p.blockDimZ || shared != p.sharedMemBytes) stop("changed launch sequence", s.index);
    if (pair || node.changed(args)) {
        if (pair) p.func = pair;
        p.kernelParams = args;
        require(cuGraphExecKernelNodeSetParams(s.exec, node.handle, &p), "update arguments");
        changes.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool x5_step_rows(cudaStream_t stream, const unsigned char* fine, unsigned char* coarse) {
    if (!x5_step_active()) return false;
    auto& s = *worker;
    if (s.stream != stream || s.index != 33) stop("misplaced work rows", s.index);
    ++s.index;
    if (s.exec && (fine != s.fine || coarse != s.coarse)) stop("changed work rows", s.index);
    s.fine = fine;
    s.coarse = coarse;
    return s.exec != nullptr;
}

StepMode x5_step_median(cudaStream_t stream, const x5::ActiveMedianBand& band) {
    if (!x5_step_active()) return StepMode::native;
    auto& s = *worker;
    if (s.stream != stream || s.index != 49) stop("misplaced median", s.index);
    ++s.index;
    static_assert(sizeof(band) == 40);
    if (s.exec && std::memcmp(&band, &s.band, sizeof(band))) stop("changed median", s.index);
    s.band = band;
    return s.mode;
}

extern "C" void x5_step_configure(Wait wait, Empty empty, const void* first) {
    synchronize = wait;
    matrix_empty = empty;
    first_pyramid = first;
}

extern "C" int x5_step_pyramid(const unsigned char* fds, cudaStream_t stream) {
    if (!x5_step_active()) return synchronize(stream);
    if (worker->stream != stream || worker->index != 26 || worker->pyramid ||
        field<int>(fds, 0x4c) != 8 || field<int>(fds, 0x50) != 178 ||
        (field<unsigned char>(fds, 0xcc) &&
         (!field<const void*>(fds, 0xe00) || matrix_empty(fds + 0x4c8))))
        stop("unexpected pyramid state", worker->index);
    worker->pyramid = true;
    return 0;
}

extern "C" int x5_step_finish(cudaStream_t stream) {
    if (!worker) {
        worker = std::make_unique<Step>();
        worker->stream = stream;
    }
    if (!stream || worker->stream != stream) stop("worker stream changed", 0);
    if (worker->completed >= warmup && !x5_step_active()) stop("missing first launch", worker->completed);
    if (x5_step_active()) worker->finish();
    ++worker->completed;
    return synchronize(stream);
}

extern "C" unsigned x5_step_graphs() { return graphs.load(); }
extern "C" unsigned x5_step_launches() { return steps.load(); }
extern "C" unsigned x5_step_changes() { return changes.load(); }
