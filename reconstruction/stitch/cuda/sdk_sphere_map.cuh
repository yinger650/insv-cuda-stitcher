// X5 200x100 line-to-sphere updates in MediaSDK 3.1.5. Included inside
// sdk_flow_transfer.cu's private namespace, after the packed layout.
namespace sphere {
constexpr unsigned cols = 200, height = 100, cells = cols * height;
constexpr unsigned flow_pixels = luma_width * rows;
constexpr unsigned active = 5060;
constexpr size_t result_bytes = 2 * active * sizeof(float2);

struct Site {
    float2 coord;
    float scale;
    unsigned index;
};

struct Geometry {
    float2 coords[cells];
    float alpha[2][cells];
};

struct Tables {
    Site sites[2][active];
    float2 maps[2][flow_pixels];
};

using Update = void (*)(void*, void*, void*, void*, void*, int);
struct State {
    Update original[2]{};
    const unsigned char* blender = nullptr;
    Geometry reference{};
    Tables tables{};
    Tables* gpu = nullptr;
    float2* result = nullptr;
    unsigned produced = 0;
    std::atomic<unsigned> consumed[2]{};
    bool verify = false;
};
State state;

template<class T> T read(const void* base, unsigned offset) {
    T value;
    std::memcpy(&value, static_cast<const unsigned char*>(base) + offset, sizeof(T));
    return value;
}

const void* data(const void* mat, int width, int nrows, int type, size_t stride) {
    const auto* ptr = read<const void*>(mat, 16);
    const auto* step = read<const size_t*>(mat, 72);
    if (!ptr || !step || *step != stride || (read<int>(mat, 0) & 4095) != type ||
        read<int>(mat, 8) != nrows || read<int>(mat, 12) != width)
        fail("line sphere", "unexpected matrix layout");
    return ptr;
}

void prepare(const Batch& batch) {
    const auto* base = batch.forward_mat - 0xc58;
    auto& s = state;
    if (!s.original[0] || !s.original[1] || (s.blender && s.blender != base) ||
        read<int>(base, 0x3cc) != rows || read<float>(base, 0x3e0) != -200.f ||
        read<float>(base, 0x3e4) != 200.f || read<unsigned>(base, 0x4e8) != s.produced ||
        read<int>(base, 0x4ec) != 30 || base[0x4f4] != 1 || base[0x2a] || base[0x446] || base[0x559] ||
        s.consumed[0] != s.produced || s.consumed[1] != s.produced)
        fail("line sphere", "unexpected X5 grid, frame order or solver");
    s.blender = base;
    auto retain = [&](unsigned offset, auto& array, bool flow, int type) {
        const int h = flow ? rows : height;
        const auto* src = data(base + offset, flow ? luma_width : cols, h, type, sizeof(array) / h);
        if (!s.gpu) std::memcpy(array, src, sizeof(array));
        else if (std::memcmp(array, src, sizeof(array))) fail("line sphere", "geometry changed");
    };
    retain(0x838, s.reference.coords, false, 13);
    for (unsigned k = 0; k < 2; ++k) {
        retain(0x1be0 + k * 0xc0, s.reference.alpha[k], false, 5);
        retain(0x8f8 + k * 96, s.tables.maps[k], true, 13);
    }
    if (s.gpu) return;
    for (unsigned k = 0; k < 2; ++k) {
        unsigned count = 0;
        for (unsigned i = 0; i < cells; ++i) {
            const float alpha = s.reference.alpha[k][i];
            if (alpha <= 0.f || alpha >= 1.f) continue;
            const auto coord = s.reference.coords[i];
            if (count >= active || !(coord.x >= 0.f && coord.x < 59.f &&
                                      coord.y >= 0.f && coord.y < 1079.f))
                fail("line sphere", "unexpected active coordinates");
            s.tables.sites[k][count++] = {coord, 1.f - alpha, i};
        }
        if (count != active) fail("line sphere", "unexpected site count");
    }
    check(cudaMalloc(&s.gpu, sizeof(Tables)), "allocate line sphere tables");
    check(cudaMemcpy(s.gpu, &s.tables, sizeof(Tables), cudaMemcpyHostToDevice), "upload line sphere tables");
}

using x5::line::sample;

__global__ void project(const Tables* tables, const float2* flows, float2* output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    if (i >= active) return;
    const Site site = tables->sites[k][i];
    const auto f = sample<false>(flows + (1 - k) * flow_pixels, site.coord);
    const auto x = __fadd_rn(__fmul_rn(site.scale, f.x), site.coord.x);
    const auto y = __fadd_rn(__fmul_rn(site.scale, f.y), site.coord.y);
    const float2 q = make_float2(fminf(fmaxf(x, 0.f), 59.f), fminf(fmaxf(y, 0.f), 1079.f));
    output[k * active + i] = sample<true>(tables->maps[k], q);
}

void update(unsigned k, void* map, void* flow, void* alpha, void* coords, void* output, int mode) {
    auto& s = state;
    const auto* base = s.blender;
    if (!s.result || s.consumed[k] + 1 != s.produced || mode != 0 ||
        map != base + 0x8f8 + 96 * k || flow != base + 0xcb8 - 96 * k ||
        alpha != base + 0x1be0 + k * 0xc0 || coords != base + 0x838)
        fail("line sphere", "unexpected task arguments or order");
    auto* dst = static_cast<float2*>(const_cast<void*>(data(output, cols, height, 13, cols * sizeof(float2))));
    const auto* values = s.result + active * k;
    auto apply = [&](float2* target) {
        for (unsigned i = 0; i < active; ++i) {
            const auto v = values[i];
            if (double(v.x) > 1e-8 && double(v.y) > 1e-8)
                target[s.tables.sites[k][i].index] = v;
        }
    };
    if (s.verify) {
        std::array<float2, cells> expected;
        std::memcpy(expected.data(), dst, sizeof(expected));
        apply(expected.data());
        s.original[k](map, flow, alpha, coords, output, mode);
        if (std::memcmp(expected.data(), dst, sizeof(expected))) {
            for (unsigned i = 0; i < cells; ++i) {
                if (std::memcmp(&expected[i], dst + i, sizeof(float2))) {
                    std::fprintf(stderr, "X5 sphere mismatch frame %u side %u cell %u at %f,%f: GPU %a,%a SDK %a,%a\n",
                                 s.produced - 1, k, i, s.reference.coords[i].x, s.reference.coords[i].y,
                                 expected[i].x, expected[i].y, dst[i].x, dst[i].y);
                    break;
                }
            }
            fail("line sphere", "CUDA coordinates differ from SDK");
        }
    } else {
        apply(dst);
    }
    ++s.consumed[k];
}

} // namespace sphere
