#pragma once

#include "x5_nvenc.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace x5_nvenc {

// Only this Main-profile SPS has been checked against the SDK's HRD timing.
// Both rate and CPB size use scale zero. Abort if NVENC changes the profile.
inline void check_x5_hrd(Encoder& enc) {
    constexpr unsigned char expected[] = {
        0,0,0,1,0x67,0x4d,0x40,0x32,0x95,0x90,0x07,0x80,0x79,0xb0,0x16,0xe0,
        0x20,0x20,0x28,0,0,0x1f,0x48,0,0x0e,0xa6,0x07,0,0,3,0,0x0c,
        0xdf,0xe6,0,0,3,0,0x97,0x2b,0xf6,0x5d,0xe5,0xc1,0x40,0,0,0,1,0x68,0xeb,0x8f,0x20
    };
    unsigned char payload[4096];
    uint32_t size = 0;
    NV_ENC_SEQUENCE_PARAM_PAYLOAD params{};
    params.version = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
    params.spsppsBuffer = payload;
    params.inBufferSize = sizeof(payload);
    params.outSPSPPSPayloadSize = &size;
    check(enc.api.nvEncGetSequenceParams(enc.handle, &params), "query device-output SPS and PPS");
    if (size != sizeof(expected) || std::memcmp(payload, expected, size))
        throw std::runtime_error("Unexpected device-output SPS or PPS");
}

// The observed video-memory encoder writes zero for the initial CPB offset.
// Rebuild the two 24-bit HRD fields using the current IDR's delay and the
// checked SPS above. Drop the extra emulation-prevention byte by advancing
// the packet start one byte. Picture-timing SEI and VCL are untouched.
inline void restore_cpb_offset(uint8_t* data, unsigned size) {
    constexpr uint8_t start[] = {0,0,0,1,6,0,7};
    constexpr uint8_t end[] = {0,0,3,0,0x40,0x80,0,0,0,1,6};
    if (size < 21 || std::memcmp(data, start, sizeof(start)) || !(data[7] & 0x80) ||
        std::memcmp(data + 10, end, sizeof(end)))
        throw std::runtime_error("Unexpected CUDA buffering-period SEI");
    constexpr uint64_t cpb_bits = (9907189ULL + 1) << 4;
    constexpr uint64_t bit_rate = (1687499ULL + 1) << 6;
    constexpr unsigned ticks = cpb_bits * 90000 / bit_rate;
    const unsigned delay = ((data[7] & 127u) << 17) | (data[8] << 9) | (data[9] << 1);
    if (delay != 111848 || delay >= ticks) throw std::runtime_error("Unexpected X5 CPB delay");
    const unsigned offset = ticks - delay;
    std::memmove(data + 1, data, 10);
    data[11] = offset >> 17;
    data[12] = offset >> 9;
    data[13] = offset >> 1;
    data[14] = ((offset & 1) << 7) | 0x40;
}

// Own a batch of NVENC output buffers. Each address stays valid through the
// final readback. Use smaller allocations than the 2.49 GB aggregate buffer.
template<unsigned Count>
struct DeviceBitstreams {
    using Header = NV_ENC_ENCODE_OUT_PARAMS;
    static_assert(sizeof(Header) == 256);
    static constexpr unsigned stride = sizeof(Header) + 3 * bytes / 2;
    static constexpr unsigned per_pool = 300;
    Encoder& enc;
    std::array<CUdeviceptr, (Count + per_pool - 1) / per_pool> pools{};
    std::array<NV_ENC_REGISTERED_PTR, Count> registered{};
    std::array<NV_ENC_INPUT_PTR, Count> mapped{};
    std::vector<uint8_t> packet = std::vector<uint8_t>(stride);
    unsigned corrections = 0;
    uint64_t payload_bytes = 0;

    explicit DeviceBitstreams(Encoder& e) : enc(e) {}
    DeviceBitstreams(const DeviceBitstreams&) = delete;
    DeviceBitstreams& operator=(const DeviceBitstreams&) = delete;

    CUdeviceptr address(unsigned i) const {
        const unsigned slot = i % Count;
        return pools[slot / per_pool] + size_t(slot % per_pool) * stride;
    }

    void open() {
        check_x5_hrd(enc);
        for (unsigned j = 0; j < Count; ++j) {
            if (j % per_pool == 0)
                check(cuMemAlloc(&pools[j / per_pool], size_t(stride) * std::min(per_pool, Count - j)),
                      "allocate CUDA H.264 outputs");
            NV_ENC_REGISTER_RESOURCE r{};
            r.version = NV_ENC_REGISTER_RESOURCE_VER;
            r.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            r.width = r.pitch = stride;
            r.height = 1;
            r.resourceToRegister = reinterpret_cast<void*>(address(j));
            r.bufferFormat = NV_ENC_BUFFER_FORMAT_U8;
            r.bufferUsage = NV_ENC_OUTPUT_BITSTREAM;
            check(enc.api.nvEncRegisterResource(enc.handle, &r), "register CUDA bitstream");
            registered[j] = r.registeredResource;
        }
    }

    void submit(CUdeviceptr input, unsigned index) {
        const unsigned slot = index % Count;
        if (mapped[slot] || index != enc.submitted) throw std::runtime_error("Unexpected CUDA output slot");
        NV_ENC_MAP_INPUT_RESOURCE m{};
        m.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        m.registeredResource = registered[slot];
        check(enc.api.nvEncMapInputResource(enc.handle, &m), "map CUDA bitstream");
        mapped[slot] = m.mappedResource;
        enc.submit(input, index, [&](auto& pic) { pic.outputBitstream = m.mappedResource; });
        if (enc.submitted - enc.received == depth) retire();
    }
    void retire() {
        auto& output = mapped[enc.received % Count];
        check(enc.api.nvEncUnmapInputResource(enc.handle, output), "unmap CUDA bitstream");
        output = nullptr;
        enc.release_input();
    }
    void drain(bool final) {
        if (final) enc.flush();
        while (enc.received != enc.submitted) retire();
        check(cuCtxSynchronize(), "finish CUDA bitstreams");
    }

    template<class Sink> void read(unsigned index, Sink sink) {
        Header h{};
        check(cuMemcpyDtoH(&h, address(index), sizeof(h)), "read CUDA bitstream size");
        const unsigned n = h.bitstreamSizeInBytes;
        if (h.version != NV_ENC_ENCODE_OUT_PARAMS_VER || !n || n >= stride - sizeof(h))
            throw std::runtime_error("Invalid or truncated CUDA bitstream at " + std::to_string(index));
        check(cuMemcpyDtoH(packet.data(), address(index) + sizeof(h), n), "read CUDA bitstream");
        const bool idr = index % 60 == 0;
        if (idr) {
            restore_cpb_offset(packet.data(), n);
            ++corrections;
        }
        sink(packet.data() + idr, n - idr, index);
        payload_bytes += n - idr;
    }

    void close() {
        for (auto& resource : registered) {
            check(enc.api.nvEncUnregisterResource(enc.handle, resource), "unregister CUDA bitstream");
            resource = nullptr;
        }
        for (auto& pool : pools) {
            check(cuMemFree(pool), "release CUDA bitstreams");
            pool = 0;
        }
    }
    ~DeviceBitstreams() {
        for (auto out : mapped) if (out) enc.api.nvEncUnmapInputResource(enc.handle, out);
        for (auto r : registered) if (r) enc.api.nvEncUnregisterResource(enc.handle, r);
        for (auto pool : pools) if (pool) cuMemFree(pool);
    }
};
} // namespace x5_nvenc
