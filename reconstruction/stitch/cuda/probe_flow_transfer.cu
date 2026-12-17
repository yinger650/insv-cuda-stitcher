// Standalone regression probe for the X5 packed-flow bridge. The SDK's
// pitched buffers are deliberately overwritten between every pair of calls.
#include "sdk_flow_transfer.cu"

#include <algorithm>
#include <random>
#include <vector>

#ifdef X5_SPHERE_MAPS
// Impulses in different components distinguish both rows of every pair.
__global__ void probe_band_weights(const float2* flow, float2* out) {
    const int i = threadIdx.x;
    out[i] = sphere::flow_at(flow, 23, (i < 5 ? 51 : 1022) + i % 5);
}

// Integer sample coordinates and constant directional offsets give exact
// indices into a synthetic ramp, including clamped corners and invalid maps.
void probe_sphere() {
    using namespace sphere;
    Tables& tables = state.tables;
    std::vector<float2> input(2 * flow_pixels);
    for (unsigned k = 0; k < 2; ++k) {
        for (unsigned i = 0; i < active; ++i) {
            const float x = float(i % 60);
            const float y = i < 60 ? float((i % 10 < 5 ? 51 : 1022) + i % 5)
                                   : (i < 120 ? 1079.f : float(((i - 120) / 60) * 13));
            tables.sites[k][i] = {make_float2(x, y), 0.5f, i};
        }
        for (unsigned i = 0; i < flow_pixels; ++i) {
            input[(1 - k) * flow_pixels + i] = k ? make_float2(8.f, 16.f) : make_float2(-8.f, -16.f);
            tables.maps[k][i] = make_float2(i % 60 + 1.f, i / 60 + 1.f);
        }
        tables.maps[k][0] = make_float2(0.f, 1.f);
    }
    Tables* gpu = nullptr;
    float2 *flows = nullptr, *out = nullptr;
    check(cudaMalloc(&gpu, sizeof(tables)), "allocate test tables");
    check(cudaMalloc(&flows, input.size() * sizeof(float2)), "allocate test flow");
    check(cudaMalloc(&out, result_bytes), "allocate test coordinates");
    check(cudaMemcpy(gpu, &tables, sizeof(tables), cudaMemcpyHostToDevice), "copy test tables");
    check(cudaMemcpy(flows, input.data(), input.size() * sizeof(float2), cudaMemcpyHostToDevice), "copy test flow");
    project<<<dim3((active + 255) / 256, 2), 256>>>(gpu, flows, out);
    check(cudaGetLastError(), "project test sphere");
    std::vector<float2> values(2 * active);
    check(cudaMemcpy(values.data(), out, result_bytes, cudaMemcpyDeviceToHost), "copy test coordinates");
    for (unsigned k = 0; k < 2; ++k) {
        for (unsigned i = 0; i < active; ++i) {
            const auto p = tables.sites[k][i].coord;
            const int x = std::min(59, std::max(0, int(p.x) + (k ? 4 : -4)));
            const int y = std::min(1079, std::max(0, int(p.y) + (k ? 8 : -8)));
            const auto wanted = x || y ? make_float2(x + 1.f, y + 1.f) : make_float2(0.f, 0.f);
            if (std::memcmp(&wanted, &values[k * active + i], sizeof(wanted)))
                fail("test sphere", "coordinate mismatch");
        }
    }
    // SDK FP32 weights on the X5 -200 to +200 degree grid.
    constexpr float weights[] = {0x1.7f6p-5f, 0x1.1bc4p-3f, 0x1.4bbp-2f,
                                 0x1.04bfp-1f, 0x1.63a6p-1f};
    std::fill(input.begin(), input.end(), make_float2(0.f, 0.f));
    for (unsigned j = 0; j < 5; ++j) {
        input[(51 + j) * 60 + 23].x = 1.f;
        input[(1022 + j) * 60 + 23].y = 1.f;
    }
    check(cudaMemcpy(flows, input.data(), flow_pixels * sizeof(float2), cudaMemcpyHostToDevice), "copy impulses");
    probe_band_weights<<<1, 10>>>(flows, out);
    check(cudaGetLastError(), "sample paired bands");
    check(cudaMemcpy(values.data(), out, 10 * sizeof(float2), cudaMemcpyDeviceToHost), "copy weights");
    for (unsigned i = 0; i < 10; ++i) {
        const float w = weights[i % 5];
        if (values[i].x != w || values[i].y != 1.f - w)
            fail("test sphere", "paired band weight mismatch");
    }
    check(cudaFree(gpu), "free test tables");
    check(cudaFree(flows), "free test flow");
    check(cudaFree(out), "free test coordinates");
    std::puts("Verified both CUDA sphere directions at 5060 sites each");
}
#endif

int main() {
    std::mt19937 random(789);
    std::vector<unsigned char> host(packed_bytes), actual(packed_bytes), expected(packed_bytes);
    std::array<unsigned char, 0x1000> blender{};
    auto set = [&](size_t offset, auto value) { std::memcpy(blender.data() + offset, &value, sizeof(value)); };
    set(0x3cc, 1080);
    set(0x3e0, -200.f);
    set(0x3e4, 200.f);
    set(0x4ec, 30);
    set(0x4f4, 1);
    Batch buffers;
    buffers.forward_mat = blender.data() + 0xc58;
    for (unsigned i = 0; i < 4; ++i) {
        check(cudaMalloc(&buffers.planes.device[i], pitch * rows), "allocate test plane");
        buffers.host[i] = host.data() + offsets[i] * 4;
    }
    for (int frame = 0; frame < 63; ++frame) {
        set(0x4e8, frame);
        if (frame < 40) x5_flow_replay_frame(frame, frame == 13 || frame == 39);
        if (frame == 40) x5_flow_replay_frame(-1, false);
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned width = i < 2 ? 60 : 480;
            for (unsigned y = 0; y < 1080; ++y) {
                const bool band = (y >= 51 && y < 56) || (y >= 1022 && y < 1027);
                if (frame && i >= 2 && !band) continue;
                for (unsigned x = 0; x < width; ++x) {
                    const auto at = 4 * offsets[i] + y * width + x;
                    host[at] = expected[at] = random();
                }
            }
            check(cudaMemset(buffers.planes.device[i], 0xed, pitch * rows), "overwrite test plane");
        }
        // Bit flips in either flow outside the bands must force a full upload.
        if (frame >= 41) {
            constexpr unsigned test_rows[] = {0, 50, 56, 1021, 1027, 1079};
            const auto row = test_rows[(frame - 41) / 2 % 6];
            const auto at = 4 * offsets[2 + frame % 2] + row * 480 + (frame % 3 ? 479 : 0);
            expected[at] ^= 1;
            host[at] ^= 1;
        }
        Batch upload = buffers;
        auto old = compact_uploads.load();
        execute(upload, true);
        if (compact_uploads.load() != old + unsigned(frame > 0 && frame <= 40)) {
            fail("test upload selection", "unexpected flow fallback");
        }
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned width = i < 2 ? 60 : 480;
            const auto offset = offsets[i] * 4;
            auto* device = buffers.planes.device[i];
            check(cudaMemcpy2D(actual.data() + offset, width, device, pitch, width, rows,
                               cudaMemcpyDeviceToHost), "read test upload");
            if (std::memcmp(expected.data() + offset, actual.data() + offset, rows * width)) {
                fail("test upload", "device plane differs from complete input");
            }
            for (unsigned j = 0; j < rows * width; ++j) expected[offset + j] = random();
            check(cudaMemcpy2D(device, pitch, expected.data() + offset, width, width, rows,
                               cudaMemcpyHostToDevice), "simulate new FDS result");
        }
        Batch download = buffers;
        execute(download, false);
        if ((frame == 0 || frame == 13 || frame == 30 || frame >= 39) && host != expected) {
            fail("test download", "incomplete flow on host-visible frame");
        }
        for (unsigned slot : {2u, 3u}) {
            for (unsigned start : {51u, 1022u}) {
                const auto at = offsets[slot] * 4 + start * 480;
                if (std::memcmp(expected.data() + at, host.data() + at, 5 * 480)) {
                    fail("test download", "blend rows differ");
                }
            }
        }
        if (std::memcmp(host.data(), expected.data(), 2 * 60 * 1080)) fail("test download", "luma differs");
    }
    if (compact_downloads.load() != 36) fail("test download selection", "unexpected compact download count");
    if (x5_mapped_flow_uploads() != (map_upload ? 40u : 0u))
        fail("test mapped upload selection", "unexpected mapped upload count");
    for (auto* addr : buffers.planes.device) check(cudaFree(addr), "free test plane");
    check(cudaFree(transfers.packed - reserve_bytes / sizeof(std::uint32_t)), "free packed history");
    check(cudaFreeHost(transfers.staging - reserve_bytes), "free staging");
    std::puts("Verified 63 transfers each way, including 40 compact uploads and 36 compact downloads");
#ifdef X5_SPHERE_MAPS
    probe_sphere();
#endif
}
