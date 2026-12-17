#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <cuda.h>
#include <dlfcn.h>
#include <ffnvcodec/nvEncodeAPI.h>

namespace {
constexpr unsigned width = 320, height = 240;

void check(int status, const char* action) {
    if (status != 0) {
        std::fprintf(stderr, "%s returned %d\n", action, status);
        throw std::runtime_error(action);
    }
}

struct Frame {
    std::vector<std::uint8_t> bitstream;
    std::uint32_t qp;

    bool operator==(const Frame& other) const {
        return qp == other.qp && bitstream == other.bitstream;
    }
};

struct Session {
    const NV_ENCODE_API_FUNCTION_LIST& api;
    void* handle = nullptr;
    NV_ENC_INPUT_PTR input = nullptr;
    NV_ENC_OUTPUT_PTR output = nullptr;

    void open(CUcontext context) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
        open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        open.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        open.device = context;
        open.apiVersion = NVENCAPI_VERSION;
        check(api.nvEncOpenEncodeSessionEx(&open, &handle), "open NVENC session");
    }

    int capability() const {
        NV_ENC_CAPS_PARAM caps{};
        caps.version = NV_ENC_CAPS_PARAM_VER;
        caps.capsToQuery = NV_ENC_CAPS_DISABLE_ENC_STATE_ADVANCE;
        int support = -1;
        check(api.nvEncGetEncodeCaps(handle, NV_ENC_CODEC_H264_GUID, &caps, &support), "query state-buffer support");
        return support;
    }

    void initialize() {
        NV_ENC_PRESET_CONFIG preset{};
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        check(api.nvEncGetEncodePresetConfigEx(handle, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P4_GUID,
                                              NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset), "get H.264 preset");
        auto& config = preset.presetCfg;
        config.gopLength = 60;
        config.frameIntervalP = 1;
        config.encodeCodecConfig.h264Config.idrPeriod = 60;
        config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
        config.rcParams.averageBitRate = 2'000'000;
        config.rcParams.vbvBufferSize = 4'000'000;
        config.rcParams.enableLookahead = 0;
        config.rcParams.enableAQ = 0;
        config.rcParams.enableTemporalAQ = 0;
        config.rcParams.multiPass = NV_ENC_MULTI_PASS_DISABLED;

        NV_ENC_INITIALIZE_PARAMS args{};
        args.version = NV_ENC_INITIALIZE_PARAMS_VER;
        args.encodeGUID = NV_ENC_CODEC_H264_GUID;
        args.presetGUID = NV_ENC_PRESET_P4_GUID;
        args.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
        args.encodeWidth = args.darWidth = width;
        args.encodeHeight = args.darHeight = height;
        args.frameRateNum = 60000;
        args.frameRateDen = 1001;
        args.enablePTD = 0;
        args.numStateBuffers = 1;
        args.encodeConfig = &config;
        check(api.nvEncInitializeEncoder(handle, &args), "initialize H.264 state buffers");

        NV_ENC_CREATE_INPUT_BUFFER surface{};
        surface.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
        surface.width = width;
        surface.height = height;
        surface.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
        check(api.nvEncCreateInputBuffer(handle, &surface), "create NV12 surface");
        input = surface.inputBuffer;

        NV_ENC_CREATE_BITSTREAM_BUFFER stream{};
        stream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        check(api.nvEncCreateBitstreamBuffer(handle, &stream), "create bitstream buffer");
        output = stream.bitstreamBuffer;
    }

    Frame encode(unsigned index, unsigned seed, bool save_state) {
        NV_ENC_LOCK_INPUT_BUFFER pixels{};
        pixels.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
        pixels.inputBuffer = input;
        check(api.nvEncLockInputBuffer(handle, &pixels), "lock NV12");
        auto* data = static_cast<std::uint8_t*>(pixels.bufferDataPtr);
        for (unsigned y = 0; y < height; y++) {
            for (unsigned x = 0; x < width; x++) {
                data[y * pixels.pitch + x] = 16 + ((seed * 13 + x * y + 3 * y + x) % 220);
            }
        }
        for (unsigned y = height; y < height + height / 2; y++) {
            std::memset(data + y * pixels.pitch, 128, width);
        }
        check(api.nvEncUnlockInputBuffer(handle, input), "unlock NV12");

        NV_ENC_PIC_PARAMS pic{};
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = width;
        pic.inputHeight = height;
        pic.inputPitch = pixels.pitch;
        pic.frameIdx = index;
        pic.inputTimeStamp = index * 1001;
        pic.inputBuffer = input;
        pic.outputBitstream = output;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.pictureType = index ? NV_ENC_PIC_TYPE_P : NV_ENC_PIC_TYPE_IDR;
        if (save_state) pic.encodePicFlags = NV_ENC_PIC_FLAG_DISABLE_ENC_STATE_ADVANCE;
        pic.codecPicParams.h264PicParams.refPicFlag = 1;
        pic.codecPicParams.h264PicParams.displayPOCSyntax = 2 * index;
        check(api.nvEncEncodePicture(handle, &pic), "encode picture");

        NV_ENC_LOCK_BITSTREAM packet{};
        packet.version = NV_ENC_LOCK_BITSTREAM_VER;
        packet.outputBitstream = output;
        check(api.nvEncLockBitstream(handle, &packet), "lock H.264 bitstream");
        const auto* data_bytes = static_cast<const std::uint8_t*>(packet.bitstreamBufferPtr);
        if (!data_bytes || !packet.bitstreamSizeInBytes) {
            throw std::runtime_error("NVENC returned an empty bitstream buffer");
        }
        Frame result{{data_bytes, data_bytes + packet.bitstreamSizeInBytes}, packet.frameAvgQP};
        check(api.nvEncUnlockBitstream(handle, output), "unlock H.264 bitstream");
        return result;
    }

    NVENCSTATUS restore() const {
        NV_ENC_RESTORE_ENCODER_STATE_PARAMS restore{};
        restore.version = NV_ENC_RESTORE_ENCODER_STATE_PARAMS_VER;
        restore.bufferIdx = 0;
        restore.state = NV_ENC_STATE_RESTORE_FULL;
        return api.nvEncRestoreEncoderState(handle, &restore);
    }

    ~Session() {
        if (input) api.nvEncDestroyInputBuffer(handle, input);
        if (output) api.nvEncDestroyBitstreamBuffer(handle, output);
        if (handle) api.nvEncDestroyEncoder(handle);
    }
};

void print(const char* label, const Frame& frame) {
    std::printf("%s bytes=%zu qp=%u\n", label, frame.bitstream.size(), frame.qp);
}
}

int main() try {
    void* module = dlopen("libnvidia-encode.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!module) throw std::runtime_error(dlerror());
    auto maximum = reinterpret_cast<decltype(&NvEncodeAPIGetMaxSupportedVersion)>(dlsym(module, "NvEncodeAPIGetMaxSupportedVersion"));
    auto create = reinterpret_cast<decltype(&NvEncodeAPICreateInstance)>(dlsym(module, "NvEncodeAPICreateInstance"));
    if (!maximum || !create) throw std::runtime_error("Missing NVENC API");
    std::uint32_t version = 0;
    check(maximum(&version), "get driver API version");
    std::printf("Driver NVENC API %u.%u\n", version >> 4, version & 15);
    if (version < ((NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION)) {
        throw std::runtime_error("The NVENC headers require a newer driver");
    }
    NV_ENCODE_API_FUNCTION_LIST api{};
    api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    check(create(&api), "load NVENC interface");
    if (!api.nvEncRestoreEncoderState) throw std::runtime_error("Missing NVENC state restoration");
    check(cuInit(0), "initialize CUDA");
    CUdevice device;
    check(cuDeviceGet(&device, 0), "select CUDA GPU");
    CUcontext context;
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary CUDA context");
    check(cuCtxSetCurrent(context), "set CUDA context");
    {
        Session capabilities{api};
        capabilities.open(context);
        const int supported = capabilities.capability();
        std::printf("H.264 iterative state capability %d\n", supported);
        if (!supported) return 2;
    }
    // Establish the continuation of each history in its own fresh session.
    std::array<Frame, 2> controls;
    for (unsigned seed = 0; seed < controls.size(); seed++) {
        Session encoder{api};
        encoder.open(context);
        encoder.initialize();
        encoder.encode(0, seed, true);
        check(encoder.restore(), "restore control encoder state");
        controls[seed] = encoder.encode(1, 2, false);
    }
    {
        // Save different pictures to the same slot number and restore in reverse order.
        Session first{api}, second{api};
        first.open(context);
        second.open(context);
        first.initialize();
        second.initialize();
        print("A0 saved", first.encode(0, 0, true));
        print("B0 saved", second.encode(0, 1, true));
        check(second.restore(), "restore slot 0 via B");
        check(first.restore(), "restore slot 0 via A");
        const Frame first_next = first.encode(1, 2, false);
        const Frame second_next = second.encode(1, 2, false);
        print("A1", first_next);
        print("B1", second_next);
        if (!(first_next == controls[0]) || !(second_next == controls[1]) || first_next == second_next) {
            throw std::runtime_error("Encoder sessions did not recover their own stored state");
        }
        std::puts("Slot 0 restores a separate state in each session sharing the CUDA context");
    }
    check(cuDevicePrimaryCtxRelease(device), "release CUDA context");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
