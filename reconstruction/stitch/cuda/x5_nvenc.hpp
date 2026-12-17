#pragma once
// NVENC settings observed in Linux MediaSDK 3.1.5 on the X5 1920x960 export.
// The caller holds the CUDA context and owns each NV12 allocation until close.
#include <array>
#include <cstdint>
#include <cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace x5_nvenc {
constexpr unsigned width = 1920, height = 960, pitch = 2048, rows = height * 3 / 2;
constexpr unsigned bytes = width * rows, frame_count = 12084;
constexpr unsigned depth = 24;
inline NV_ENC_TUNING_INFO tuning_mode(std::string_view name) {
    if (name == "hq") return NV_ENC_TUNING_INFO_HIGH_QUALITY;
    if (name == "ll") return NV_ENC_TUNING_INFO_LOW_LATENCY;
    if (name == "ull") return NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    throw std::invalid_argument("Expected NVENC tuning hq, ll or ull");
}

inline const char* tuning_name(NV_ENC_TUNING_INFO mode) {
    switch (mode) {
        case NV_ENC_TUNING_INFO_HIGH_QUALITY: return "hq";
        case NV_ENC_TUNING_INFO_LOW_LATENCY: return "ll";
        case NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY: return "ull";
        default: throw std::invalid_argument("Unexpected NVENC tuning mode");
    }
}
inline void check(int status, const char* what) {
    if (status) throw std::runtime_error(std::string(what) + " returned " + std::to_string(status));
}

struct Input {
    NV_ENC_REGISTERED_PTR registration{};
    NV_ENC_INPUT_PTR mapped{};
    unsigned references = 0;
};
struct Slot {
    Input* input{};
    NV_ENC_OUTPUT_PTR output{};
    unsigned ordinal{};
};
struct Encoder {
    NV_ENCODE_API_FUNCTION_LIST api{};
    void* handle{};
    CUstream input_stream{}, output_stream{};
    std::map<CUdeviceptr, Input> inputs;
    std::array<Slot, depth> slots{};
    unsigned submitted = 0, received = 0;
    uint64_t total = 0;
    bool flushed = false;
    NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    Encoder() = default;
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;
    void open(CUcontext ctx) {
        open(ctx, [](NV_ENC_INITIALIZE_PARAMS&) {});
    }
    template <class Configure> void open(CUcontext ctx, Configure configure) {
        api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        check(NvEncodeAPICreateInstance(&api), "load NVENC");
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
        open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        open.apiVersion = NVENCAPI_VERSION;
        open.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        open.device = ctx;
        check(api.nvEncOpenEncodeSessionEx(&open, &handle), "open encoder");

        NV_ENC_CONFIG config{};
        config.version = NV_ENC_CONFIG_VER;
        config.profileGUID = NV_ENC_H264_PROFILE_MAIN_GUID;
        config.gopLength = 60;
        config.frameIntervalP = 1;
        config.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
        config.mvPrecision = NV_ENC_MV_PRECISION_QUARTER_PEL;
        auto& rc = config.rcParams;
        rc.rateControlMode = NV_ENC_PARAMS_RC_VBR;
        rc.constQP = {28, 31, 25};
        rc.averageBitRate = 79257525;
        rc.vbvBufferSize = 158515050;
        rc.enableInitialRCQP = 1;
        rc.initialRCQP = {26, 34, 21};
        auto& h = config.encodeCodecConfig.h264Config;
        h.outputPictureTimingSEI = 1;
        h.disableSPSPPS = 1;
        h.idrPeriod = 60;
        h.adaptiveTransformMode = NV_ENC_H264_ADAPTIVE_TRANSFORM_ENABLE;
        h.entropyCodingMode = NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        h.sliceMode = 3;
        h.sliceModeData = 1;
        h.chromaFormatIDC = 1;
        h.useBFramesAsRef = NV_ENC_BFRAME_REF_MODE_MIDDLE;
        auto& v = h.h264VUIParameters;
        v.videoSignalTypePresentFlag = 1;
        v.videoFormat = static_cast<decltype(v.videoFormat)>(5);
        v.videoFullRangeFlag = 1;
        v.colourDescriptionPresentFlag = 1;
        v.colourPrimaries = static_cast<decltype(v.colourPrimaries)>(1);
        v.transferCharacteristics = static_cast<decltype(v.transferCharacteristics)>(1);
        v.colourMatrix = static_cast<decltype(v.colourMatrix)>(1);

        NV_ENC_INITIALIZE_PARAMS init{};
        init.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = NV_ENC_CODEC_H264_GUID;
        init.presetGUID = NV_ENC_PRESET_P4_GUID;
        init.encodeWidth = width;
        init.encodeHeight = height;
        init.darWidth = 2;
        init.darHeight = 1;
        init.frameRateNum = 60000;
        init.frameRateDen = 1001;
        init.enablePTD = 1;
        init.encodeConfig = &config;
        init.tuningInfo = tuning;
        configure(init);
        check(api.nvEncInitializeEncoder(handle, &init), "initialize encoder");
        tuning = init.tuningInfo;

        // Video-memory mode supplies a mapped CUDA output on each submit.
        if (init.enableOutputInVidmem) return;
        for (auto& s : slots) {
            NV_ENC_CREATE_BITSTREAM_BUFFER output{};
            output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
            check(api.nvEncCreateBitstreamBuffer(handle, &output), "allocate output");
            s.output = output.bitstreamBuffer;
        }
    }

    // This driver expects the addresses of CUstream handles. Keep both
    // handles and their storage alive until the session has been destroyed.
    void use_io_streams() {
        if (!handle || submitted || input_stream || !api.nvEncSetIOCudaStreams)
            throw std::runtime_error("Cannot configure NVENC CUDA streams");
        check(cuStreamCreate(&input_stream, CU_STREAM_NON_BLOCKING), "create NVENC input stream");
        check(cuStreamCreate(&output_stream, CU_STREAM_NON_BLOCKING), "create NVENC output stream");
        check(api.nvEncSetIOCudaStreams(handle, &input_stream, &output_stream), "bind NVENC streams");
    }
    void wait_input(CUevent ready) {
        if (!ready || !input_stream) throw std::runtime_error("Missing NVENC frame dependency");
        check(cuStreamWaitEvent(input_stream, ready, 0), "queue NVENC input dependency");
    }
    void submit(CUdeviceptr address) {
        submit(address, submitted, [](NV_ENC_PIC_PARAMS&) {});
    }
    // A trial can submit two pictures at the same timestamp. Queue positions
    // still count physical submissions and must never be rewound.
    template <class Configure> void submit(CUdeviceptr address, unsigned ordinal, Configure configure) {
        if (!address || flushed || submitted - received >= slots.size())
            throw std::runtime_error("Invalid NVENC submission");
        auto& s = slots[submitted % slots.size()];
        auto& resource = inputs[address];
        if (!resource.registration) {
            NV_ENC_REGISTER_RESOURCE reg{};
            reg.version = NV_ENC_REGISTER_RESOURCE_VER;
            reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            reg.width = width;
            reg.height = height;
            reg.pitch = pitch;
            reg.resourceToRegister = reinterpret_cast<void*>(address);
            reg.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
            check(api.nvEncRegisterResource(handle, &reg), "register CUDA NV12");
            resource.registration = reg.registeredResource;
        }
        // The final frame can be submitted again before the previous
        // packet has been received. Share one mapping across both.
        if (!resource.references) {
            NV_ENC_MAP_INPUT_RESOURCE map{};
            map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
            map.registeredResource = resource.registration;
            check(api.nvEncMapInputResource(handle, &map), "map input");
            resource.mapped = map.mappedResource;
        }
        ++resource.references;
        s.input = &resource;
        s.ordinal = ordinal;
        NV_ENC_PIC_PARAMS pic{};
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = width;
        pic.inputHeight = height;
        pic.inputPitch = pitch;
        pic.inputTimeStamp = ordinal * 1001ULL;
        pic.inputBuffer = resource.mapped;
        pic.outputBitstream = s.output;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.codecPicParams.h264PicParams.sliceMode = 3;
        pic.codecPicParams.h264PicParams.sliceModeData = 1;
        configure(pic);
        if (!pic.outputBitstream) throw std::runtime_error("Missing NVENC output buffer");
        ++submitted;
        auto result = api.nvEncEncodePicture(handle, &pic);
        if (result != NV_ENC_ERR_NEED_MORE_INPUT) check(result, "submit picture");
    }

    using BlockStats = std::array<NV_ENC_OUTPUT_STATS_BLOCK, (width / 16) * (height / 16)>;
    template <class Sink> void receive(Sink sink, BlockStats* stats = nullptr) {
        if (received >= submitted) throw std::runtime_error("Empty NVENC output queue");
        auto& s = slots[received % slots.size()];
        const unsigned index = s.ordinal;
        NV_ENC_LOCK_BITSTREAM output{};
        output.version = NV_ENC_LOCK_BITSTREAM_VER;
        output.outputBitstream = s.output;
        if (stats) {
            NV_ENC_OUTPUT_STATS_BLOCK block{};
            block.version = NV_ENC_OUTPUT_STATS_BLOCK_VER;
            stats->fill(block);
            output.outputStatsPtr = stats->data();
            output.outputStatsPtrSize = sizeof(*stats);
        }
        check(api.nvEncLockBitstream(handle, &output), "lock picture");
        const uint32_t size = output.bitstreamSizeInBytes;
        try {
            if (!size || !output.bitstreamBufferPtr || output.outputTimeStamp != index * 1001ULL ||
                output.pictureType != (index % 60 == 0 ? NV_ENC_PIC_TYPE_IDR : NV_ENC_PIC_TYPE_P))
                throw std::runtime_error("NVENC timeline mismatch at " + std::to_string(index));
            sink(output.bitstreamBufferPtr, size, index);
        } catch (...) {
            api.nvEncUnlockBitstream(handle, s.output);
            throw;
        }
        total += size;
        check(api.nvEncUnlockBitstream(handle, s.output), "unlock picture");
        release_input();
    }
    // Called after unlocking a host bitstream or unmapping a device bitstream.
    void release_input() {
        if (received >= submitted) throw std::runtime_error("Empty NVENC input queue");
        auto& s = slots[received % slots.size()];
        if (!--s.input->references) {
            check(api.nvEncUnmapInputResource(handle, s.input->mapped), "unmap input");
            s.input->mapped = nullptr;
        }
        s.input = nullptr;
        ++received;
    }
    void flush() {
        if (flushed) throw std::runtime_error("Second NVENC flush");
        flushed = true;
        NV_ENC_PIC_PARAMS eos{};
        eos.version = NV_ENC_PIC_PARAMS_VER;
        eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
        check(api.nvEncEncodePicture(handle, &eos), "flush encoder");
    }

    // Normal shutdown verifies every driver call. Keep the destructor
    // nonthrowing for partially initialized sessions and failed writes.
    void close() {
        if (!flushed || received != submitted) throw std::runtime_error("NVENC was not drained");
        for (auto& [address, resource] : inputs) {
            if (resource.references || resource.mapped) throw std::runtime_error("NVENC input still in use");
            check(api.nvEncUnregisterResource(handle, resource.registration), "unregister CUDA input");
            resource.registration = nullptr;
        }
        for (auto& s : slots) {
            if (!s.output) continue;
            check(api.nvEncDestroyBitstreamBuffer(handle, s.output), "destroy bitstream buffer");
            s.output = nullptr;
        }
        check(api.nvEncDestroyEncoder(handle), "close encoder");
        handle = nullptr;
        if (input_stream) {
            check(cuStreamDestroy(input_stream), "close NVENC input stream");
            input_stream = nullptr;
        }
        if (output_stream) {
            check(cuStreamDestroy(output_stream), "close NVENC output stream");
            output_stream = nullptr;
        }
    }
    ~Encoder() {
        for (auto& [address, resource] : inputs) {
            if (resource.mapped) api.nvEncUnmapInputResource(handle, resource.mapped);
            if (resource.registration) api.nvEncUnregisterResource(handle, resource.registration);
        }
        for (auto& s : slots)
            if (s.output) api.nvEncDestroyBitstreamBuffer(handle, s.output);
        if (handle) api.nvEncDestroyEncoder(handle);
        if (input_stream) cuStreamDestroy(input_stream);
        if (output_stream) cuStreamDestroy(output_stream);
    }
};
} // namespace x5_nvenc
