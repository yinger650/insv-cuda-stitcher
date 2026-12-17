// Included by sdk_decode_dispatch.cpp inside its private namespace.
// Each decoder owns complete HEVC GOPs. Its queue holds either an SDK
// allocation or an AVBufferRef retaining a local CUVID output surface.
using WrapNvdecBuffer = void* (*)(Byte*, size_t, void (*)(void*, Byte*), void*, int);
using DropNvdecBuffer = void (*)(void**);
WrapNvdecBuffer wrap_nvdec;
DropNvdecBuffer drop_nvdec;
unsigned mapped_limit;
bool overlap_copy;

// SDK clones can survive the parser thread. Keep the decoder alive until
// the last reference to the last mapped picture has been dropped.
struct MappedDecoder {
    CUcontext context;
    CUvideodecoder decoder;
    std::atomic<unsigned> active{0};
    std::shared_ptr<std::atomic<unsigned>> returned;

    MappedDecoder(CUcontext ctx, CUvideodecoder handle, std::shared_ptr<std::atomic<unsigned>> count)
        : context(ctx), decoder(handle), returned(std::move(count)) {}

    ~MappedDecoder() {
        CUcontext old;
        if (active.load() || cuCtxPushCurrent(context) != CUDA_SUCCESS ||
            cuvidDestroyDecoder(decoder) != CUDA_SUCCESS || cuCtxPopCurrent(&old) != CUDA_SUCCESS)
            fail("destroy mapped decoder", -1, -1);
    }

    static void unmap(void* opaque, Byte* address) {
        std::unique_ptr<std::shared_ptr<MappedDecoder>> holder(static_cast<std::shared_ptr<MappedDecoder>*>(opaque));
        auto& pool = **holder;
        CUcontext old;
        if (cuCtxPushCurrent(pool.context) != CUDA_SUCCESS ||
            cuvidUnmapVideoFrame64(pool.decoder, reinterpret_cast<CUdeviceptr>(address)) != CUDA_SUCCESS ||
            cuCtxPopCurrent(&old) != CUDA_SUCCESS) fail("return mapped NVDEC picture", -1, -1);
        ++*pool.returned;
        --pool.active;
    }
};

struct NvdecLane : Ahead {
    explicit NvdecLane(unsigned ordinal) : device(ordinal) {}
    const unsigned device;
    unsigned delivered = 0, peer_copies = 0;
    unsigned initial_queued = 0;
    unsigned full_waits = 0;
    std::uint64_t full_ns = 0, startup_full_ns = 0;
    std::vector<int> indices;
    int track = -1;
    CUdevice destination_device = -1;
    CUcontext destination = nullptr, context = nullptr;
    CUstream stream = nullptr, publish = nullptr;
    CUvideodecoder decoder = nullptr;
    void* prototype = nullptr;
    size_t decoded = 0;
    std::shared_ptr<MappedDecoder> pool;
    std::shared_ptr<std::atomic<unsigned>> returned = std::make_shared<std::atomic<unsigned>>(0);
    unsigned direct = 0, peak_direct = 0;
    // Only the decoder thread owns the pending source and the extra AVFrame
    // reference. A second temporary slot allows it to map the next output.
    CUevent copy_done = nullptr;
    CUdeviceptr copy_source = 0;
    void* copy_target = nullptr;
    unsigned retired_copies = 0, copy_waits = 0;
    std::uint64_t retire_ns = 0;

    void check(CUresult result, const char* operation) const {
        if (result == CUDA_SUCCESS) return;
        const char* error = nullptr;
        cuGetErrorName(result, &error);
        std::fprintf(stderr, "NVDEC lane %u: %s\n", device, error ? error : "unknown driver error");
        fail(operation, track, delivered < indices.size() ? indices[delivered] : -1);
    }

    int sequence(const CUVIDEOFORMAT& format) {
        if (decoder || format.codec != cudaVideoCodec_HEVC || format.chroma_format != cudaVideoChromaFormat_420 ||
            !format.progressive_sequence || format.bit_depth_luma_minus8 || format.bit_depth_chroma_minus8 ||
            format.coded_width != 2880 || format.coded_height != 2880 || !format.min_num_decode_surfaces ||
            format.display_area.top || format.display_area.left ||
            format.display_area.right != 2880 || format.display_area.bottom != 2880)
            fail("unexpected NVDEC sequence", track, -1);
        CUVIDDECODECREATEINFO info{};
        info.ulWidth = info.ulTargetWidth = info.ulHeight = info.ulTargetHeight = 2880;
        info.ulNumDecodeSurfaces = format.min_num_decode_surfaces;
        info.CodecType = format.codec;
        info.ChromaFormat = format.chroma_format;
        info.OutputFormat = cudaVideoSurfaceFormat_NV12;
        info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
        // Never wait for a reader to release a direct mapping to make room
        // for the next copy. CUVID permits at most 64 output surfaces here.
        const bool local = mapped_limit && context == destination;
        if (local && overlap_copy)
            check(cuEventCreate(&copy_done, CU_EVENT_DISABLE_TIMING), "create NVDEC copy event");
        info.ulNumOutputSurfaces = local ? mapped_limit + 1 + (copy_done != nullptr) : 2;
        info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
        check(cuvidCreateDecoder(&decoder, &info), "create NVDEC lane");
        if (local) pool = std::make_shared<MappedDecoder>(context, decoder, returned);
        return info.ulNumDecodeSurfaces;
    }

    void retire_copy() {
        if (!copy_source) return;
        const auto begin = std::chrono::steady_clock::now();
        const auto status = cuEventQuery(copy_done);
        if (status == CUDA_ERROR_NOT_READY) {
            ++copy_waits;
            check(cuEventSynchronize(copy_done), "finish pending NVDEC copy");
        } else check(status, "query pending NVDEC copy");
        check(cuvidUnmapVideoFrame64(decoder, copy_source), "release copied NVDEC surface");
        fn.release(&copy_target);
        copy_source = 0;
        ++retired_copies;
        retire_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count();
    }

    Byte* copy_frame(CUdeviceptr mapped, unsigned pitch, int index) {
        CUcontext old;
        check(cuCtxPushCurrent(destination), "activate SDK frame pool");
        auto* frame = fn.alloc_frame();
        if (!frame || fn.allocate(get<void*>(prototype, 0x188), frame, 0) < 0 ||
            fn.copy_props(frame, prototype) < 0) fail("allocate NVDEC frame", track, index);
        check(cuCtxPopCurrent(&old), "restore NVDEC context");
        const auto target = get<CUdeviceptr>(frame, 0);
        const auto stride = get<int>(frame, 0x40);
        if (!target || get<int>(frame, 0x74) != 117 || get<int>(frame, 0x68) != 2880 ||
            get<int>(frame, 0x6c) != 2880 || stride < 2880 || get<int>(frame, 0x44) != stride ||
            get<CUdeviceptr>(frame, 8) != target + stride * 2880)
            fail("unexpected SDK NV12 allocation", track, index);

        if (context == destination) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = mapped;
            copy.srcPitch = pitch;
            copy.dstDevice = target;
            copy.dstPitch = stride;
            copy.WidthInBytes = 2880;
            copy.Height = 4320;
            check(cuMemcpy2DAsync(&copy, stream), "copy NVDEC frame");
            if (copy_done) {
                if (copy_source || !(copy_target = fn.clone(frame)))
                    fail("retain NVDEC copy buffers", track, index);
                copy_source = mapped;
                check(cuEventRecord(copy_done, stream), "mark NVDEC copy completion");
                // Both the seam sampler and the renderer wait for this frame
                // on their own streams. Only release the source after DMA.
                fn.ready(target, stream);
                return frame;
            }
        } else {
            CUDA_MEMCPY3D_PEER copy{};
            copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = mapped;
            copy.srcContext = context;
            copy.srcPitch = pitch;
            copy.dstDevice = target;
            copy.dstContext = destination;
            copy.dstPitch = stride;
            copy.WidthInBytes = 2880;
            copy.srcHeight = copy.dstHeight = copy.Height = 4320;
            copy.Depth = 1;
            check(cuMemcpy3DPeerAsync(&copy, stream), "transfer NVDEC frame to SDK device");
        }
        // Finish reading the mapped surface before CUVID can reuse it.
        check(cuStreamSynchronize(stream), "wait for NVDEC copy");
        check(cuvidUnmapVideoFrame64(decoder, mapped), "unmap NVDEC surface");
        check(cuCtxPushCurrent(destination), "activate SDK frame publisher");
        fn.ready(target, publish);
        check(cuCtxPopCurrent(&old), "return to NVDEC lane");
        return frame;
    }

    Byte* mapped_frame(CUdeviceptr mapped, unsigned pitch, int index) {
        auto* frame = static_cast<Byte*>(fn.clone(prototype));
        if (!frame || get<Byte*>(frame, 0x60) != frame || !get<void*>(frame, 0xe0) ||
            get<void*>(frame, 0xe8) || get<int>(frame, 0x74) != 117 || !get<void*>(frame, 0x188))
            fail("unexpected mapped AVFrame template", track, index);
        auto** ref = reinterpret_cast<void**>(frame + 0xe0);
        drop_nvdec(ref);
        auto* owner = new std::shared_ptr<MappedDecoder>(pool);
        *ref = wrap_nvdec(reinterpret_cast<Byte*>(mapped), size_t(pitch) * 4320,
                          MappedDecoder::unmap, owner, 1); // AV_BUFFER_FLAG_READONLY
        if (!*ref) fail("wrap mapped NVDEC frame", track, index);
        const unsigned active = ++pool->active;
        if (active > peak_direct) peak_direct = active;
        put(frame, 0, mapped);
        put(frame, 8, mapped + size_t(pitch) * 2880);
        put(frame, 0x40, pitch);
        put(frame, 0x44, pitch);
        fn.ready(mapped, stream);
        return frame;
    }

    int display(const CUVIDPARSERDISPINFO& picture) {
        std::unique_lock lock(mutex);
        if (!stopped && ready.size() >= depth) {
            const auto start = std::chrono::steady_clock::now();
            changed.wait(lock, [&] { return stopped || ready.size() < depth; });
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            ++full_waits;
            full_ns += elapsed;
            // No output has yet been taken if the very first depth frames
            // are still in the queue. Keep this stall separate from later ones.
            if (delivered == depth) startup_full_ns = elapsed;
        }
        if (stopped) return 1;
        if (!picture.progressive_frame || delivered >= indices.size() ||
            picture.timestamp != std::int64_t(indices[delivered]) * ticks)
            fail("unexpected NVDEC display timestamp", track, delivered);
        const int index = indices[delivered];
        lock.unlock();

        CUVIDPROCPARAMS params{};
        params.progressive_frame = picture.progressive_frame;
        params.top_field_first = picture.top_field_first;
        params.unpaired_field = picture.repeat_first_field < 0;
        params.output_stream = stream;
        unsigned pitch;
        CUdeviceptr mapped;
        check(cuvidMapVideoFrame64(decoder, picture.picture_index, &mapped, &pitch, &params), "map NVDEC surface");
        if (pitch < 2880) fail("short NVDEC pitch", track, index);
        CUVIDGETDECODESTATUS status{};
        check(cuvidGetDecodeStatus(decoder, picture.picture_index, &status), "read NVDEC decode status");
        if (status.decodeStatus == cuvidDecodeStatus_InProgress) {
            check(cuStreamSynchronize(stream), "finish mapped picture");
            check(cuvidGetDecodeStatus(decoder, picture.picture_index, &status), "verify NVDEC decode status");
        }
        if (status.decodeStatus != cuvidDecodeStatus_Success) fail("incomplete NVDEC picture", track, index);
        retire_copy();
        const bool use_map = pool && pool->active.load() < mapped_limit;
        auto* frame = use_map ? mapped_frame(mapped, pitch, index) : copy_frame(mapped, pitch, index);
        // FinishWriting can sample the counters as soon as the last frame is
        // delivered, before the parser has been destroyed.
        if (delivered + 1 == indices.size()) retire_copy();
        const auto pts = std::int64_t(index) * ticks;
        put(frame, 0x88, pts);
        put(frame, 0x158, pts);
        const int key = samples[track][index].key;
        put(frame, 0x78, key);
        put(frame, 0x7c, key ? 1 : 2);
        lock.lock();
        ++delivered;
        direct += use_map;
        peer_copies += context != destination;
        ready.push_back(frame);
        if (ready.size() > peak) peak = ready.size();
        changed.notify_one();
        return 1;
    }

    void start(int lens, void* model, const std::vector<Byte>& prefix) {
        track = lens;
        if (indices.empty() || !samples[track][indices.front()].key) fail("empty or unaligned NVDEC lane", track, -1);
        prototype = model;
        parameter_sets = prefix;
        worker = std::thread([this] { decode(); });
    }

    void decode() {
        check(cuPointerGetAttribute(&destination, CU_POINTER_ATTRIBUTE_CONTEXT, get<CUdeviceptr>(prototype, 0)),
              "locate SDK decoder pool");
        CUcontext old;
        check(cuCtxPushCurrent(destination), "activate SDK decoder context");
        check(cuCtxGetDevice(&destination_device), "identify SDK device");
        check(cuStreamCreate(&publish, CU_STREAM_NON_BLOCKING), "create SDK frame publisher");
        check(cuCtxPopCurrent(&old), "release SDK decoder context");
        CUdevice ordinal;
        check(cuDeviceGet(&ordinal, device), "resolve NVDEC device");
#ifdef X5_NVDEC_TEST_PEER
        // Exercise the inter-context transfer even on a single GPU.
        check(cuCtxCreate(&context, 0, ordinal), "create isolated NVDEC context");
#else
        if (ordinal == destination_device) context = destination;
        else check(cuDevicePrimaryCtxRetain(&context, ordinal), "retain decoder device");
        check(cuCtxPushCurrent(context), "activate NVDEC device");
#endif
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create NVDEC transfer stream");
        CUVIDPARSERPARAMS settings{};
        settings.CodecType = cudaVideoCodec_HEVC;
        settings.ulMaxNumDecodeSurfaces = 1;
        settings.ulClockRate = 60000;
        settings.ulMaxDisplayDelay = 2;
        settings.pUserData = this;
        settings.pfnSequenceCallback = [](void* p, CUVIDEOFORMAT* format) {
            return static_cast<NvdecLane*>(p)->sequence(*format);
        };
        settings.pfnDecodePicture = [](void* p, CUVIDPICPARAMS* picture) {
            auto& lane = *static_cast<NvdecLane*>(p);
            lane.check(cuvidDecodePicture(lane.decoder, picture), "submit HEVC picture");
            ++lane.decoded;
            return 1;
        };
        settings.pfnDisplayPicture = [](void* p, CUVIDPARSERDISPINFO* picture) {
            return static_cast<NvdecLane*>(p)->display(*picture);
        };
        CUvideoparser parser;
        check(cuvidCreateVideoParser(&parser, &settings), "create HEVC parser");
        std::vector<Byte> payload;
        for (int index : indices) {
            {
                std::lock_guard lock(mutex);
                if (stopped) break;
            }
            const auto& sample = samples[track][index];
            payload.resize(sample.size + (sample.key ? parameter_sets.size() : 0));
            convert<false>(track, index, payload.data());
            CUVIDSOURCEDATAPACKET packet{};
            packet.payload = payload.data();
            packet.payload_size = payload.size();
            packet.timestamp = std::int64_t(index) * ticks;
            packet.flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;
            check(cuvidParseVideoData(parser, &packet), "parse indexed HEVC packet");
        }
        CUVIDSOURCEDATAPACKET end{};
        end.flags = CUVID_PKT_ENDOFSTREAM;
        check(cuvidParseVideoData(parser, &end), "drain HEVC parser");
        retire_copy(); // Also covers early shutdown with a partially filled queue.
        if (copy_done) check(cuEventDestroy(copy_done), "release NVDEC copy event");
        check(cuvidDestroyVideoParser(parser), "destroy HEVC parser");
        if (decoder && !pool) check(cuvidDestroyDecoder(decoder), "destroy HEVC decoder");
        check(cuStreamDestroy(stream), "destroy NVDEC transfer stream");
        check(cuCtxPopCurrent(&old), "release NVDEC device");
#ifdef X5_NVDEC_TEST_PEER
        check(cuCtxDestroy(context), "destroy isolated NVDEC context");
#else
        if (context != destination) check(cuDevicePrimaryCtxRelease(ordinal), "release decoder device");
#endif
        check(cuCtxPushCurrent(destination), "activate SDK decoder context");
        check(cuStreamDestroy(publish), "destroy SDK frame publisher");
        check(cuCtxPopCurrent(&old), "release SDK decoder context");
        std::lock_guard lock(mutex);
        if (!stopped && (decoded != indices.size() || delivered != indices.size()))
            fail("NVDEC lane ended early", track, -1);
        done = true;
        changed.notify_all();
    }
};
