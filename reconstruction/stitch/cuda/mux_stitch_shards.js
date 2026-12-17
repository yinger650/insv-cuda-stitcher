// Preserve the SDK's export clock, audio processing and MP4 writer while
// supplying every encoder input from the verified NV12 shards.
const muxCall = (name, result, types) => new NativeFunction(sdk.getExportByName(name), result, types);
const codecAbi = ['pointer', 'pointer'];
const packetSend = sdk.getExportByName('avcodec_send_packet');
const frameReceive = sdk.getExportByName('avcodec_receive_frame');
const realPacketSend = new NativeFunction(packetSend, 'int', codecAbi);
const realFrameReceive = new NativeFunction(frameReceive, 'int', codecAbi);
const cloneFrame = muxCall('av_frame_clone', 'pointer', ['pointer']);
const refFrame = muxCall('av_frame_ref', 'int', codecAbi);
const unrefFrame = muxCall('av_frame_unref', 'void', ['pointer']);
const freeFrame = muxCall('av_frame_free', 'void', ['pointer']);
const decoderTimelines = new Map();
const ticksPerFrame = 1001;
const cudaPixelFormat = 117;

function hevcTimeline(context) {
    // Libavcodec in MediaSDK 3.1.5. AVMEDIA_TYPE_VIDEO == 0, HEVC == 173.
    if (context.add(0xc).readS32() !== 0 || context.add(0x18).readS32() !== 173) return null;
    const key = context.toString();
    if (!decoderTimelines.has(key)) {
        decoderTimelines.set(key, {input: 0, output: 0, realPackets: 0, flushed: false, frame: null});
    }
    return decoderTimelines.get(key);
}

Interceptor.replace(packetSend, new NativeCallback((context, packet) => {
    const video = hevcTimeline(context);
    if (!video) return realPacketSend(context, packet);
    if (packet.isNull()) {
        if (!video.frame) return realPacketSend(context, packet);
        video.flushed = true;
        return 0;
    }
    const pts = packet.add(8).readS64().toNumber(), dts = packet.add(16).readS64().toNumber();
    if (pts !== dts || pts !== video.input * ticksPerFrame || video.flushed) {
        throw Error(`Unexpected HEVC packet timeline at PTS ${pts}`);
    }
    if (!video.frame) {
        const status = realPacketSend(context, packet);
        if (status !== 0) return status;
        ++video.realPackets;
    }
    ++video.input;
    return 0;
}, 'int', codecAbi));

Interceptor.replace(frameReceive, new NativeCallback((context, frame) => {
    const video = hevcTimeline(context);
    if (!video) return realFrameReceive(context, frame);
    if (!video.frame) {
        const status = realFrameReceive(context, frame);
        if (status !== 0) return status;
        if (frame.add(0x68).readS32() !== 2880 || frame.add(0x6c).readS32() !== 2880 ||
            frame.add(0x74).readS32() !== cudaPixelFormat || frame.add(0x88).readS64().toNumber() !== 0) {
            throw Error('Unexpected HEVC setup frame');
        }
        video.frame = cloneFrame(frame);
        if (video.frame.isNull()) throw Error('Could not retain HEVC setup frame');
        ++video.output;
        return 0;
    }
    unrefFrame(frame);
    if (video.output >= video.input) return video.flushed ? -541478725 : -11;
    const status = refFrame(frame, video.frame);
    if (status !== 0) return status;
    const pts = video.output++ * ticksPerFrame;
    frame.add(0x88).writeS64(pts);
    frame.add(0x90).writeS64(pts);
    return 0;
}, 'int', codecAbi));

Interceptor.attach(sdk.getExportByName('avcodec_free_context'), {
    onEnter(args) {
        if (args[0].isNull()) return;
        const context = args[0].readPointer();
        this.closeIpc = sharedNv12Ipc && encoder && context.equals(encoder);
        const video = decoderTimelines.get(context.toString());
        if (!video || !video.frame) return;
        const storage = Memory.alloc(Process.pointerSize);
        storage.writePointer(video.frame);
        freeFrame(storage);
        video.frame = null;
    },
    onLeave() {
        if (this.closeIpc) sharedNv12Ipc.dispose();
    },
});

const flowMapEntry = sdk.base.add(0x60711a0); // StitcherImpl::FlowstateAndBlenderToMap
const flowMapAbi = ['pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer'];
const firstFlowMap = new NativeFunction(flowMapEntry, 'uchar', flowMapAbi);
const copyMat = new NativeFunction(sdk.base.add(0x4ff2340), 'pointer', codecAbi);
const assignMat = new NativeFunction(sdk.base.add(0x4ff20b0), 'pointer', codecAbi);
const destroyMat = new NativeFunction(sdk.base.add(0x4ff6440), 'void', ['pointer']);
let retainedMaps, retainedRotation, mapCalls = 0;

Interceptor.replace(flowMapEntry, new NativeCallback((stitcher, input, left, right, alpha, rotation) => {
    const maps = [left, right, alpha];
    ++mapCalls;
    if (!retainedMaps) {
        const status = firstFlowMap(stitcher, input, left, right, alpha, rotation);
        if (!status) return status;
        retainedMaps = maps.map(matrix => {
            const copy = Memory.alloc(96); // cv::Mat header with a retained SDK reference.
            copyMat(copy, matrix);
            return copy;
        });
        retainedRotation = rotation.readByteArray(17);
    } else {
        maps.forEach((matrix, index) => assignMat(matrix, retainedMaps[index]));
        rotation.writeByteArray(retainedRotation);
    }
    return 1;
}, 'uchar', flowMapAbi));

const uploadPath = NV12_MUX_UPLOAD_LIBRARY;
const uploadLibrary = uploadPath ? Module.load(uploadPath) : null;
const allocateFrame = muxCall('av_frame_alloc', 'pointer', []);
const newSurface = muxCall('av_hwframe_get_buffer', 'int', ['pointer', 'pointer', 'int']);
const copyFrameProps = muxCall('av_frame_copy_props', 'int', codecAbi);
const refBuffer = muxCall('av_buffer_ref', 'pointer', ['pointer']);
const unrefBuffer = muxCall('av_buffer_unref', 'void', ['pointer']);
const totalFrames = replayEncoderFrameCount + 1;
const uploadDepth = 8;
let submitted = 0;
let upload, frames, pool, encoder;

function stageMuxFrame(ordinal) {
    const frame = frames[ordinal % uploadDepth];
    if (newSurface(pool, frame, 0) < 0) throw Error('Could not allocate an NV12 mux surface');
    frame.add(0x88).writeS64(ordinal * ticksPerFrame);
    upload.schedule(frame, ordinal);
}

Interceptor.attach(sdk.getExportByName('avcodec_send_frame'), {
    onEnter(args) {
        const frame = args[1];
        if (frame.isNull() || frame.add(0x74).readS32() !== cudaPixelFormat) return;
        const pts = frame.add(0x88).readS64().toNumber();
        const width = frame.add(0x68).readS32(), height = frame.add(0x6c).readS32();
        if (submitted >= totalFrames || pts !== submitted * ticksPerFrame || width !== 1920 || height !== 960) {
            throw Error(`Unexpected NV12 mux encoder input at PTS ${pts}`);
        }
        if (submitted === 0) encoder = args[0];
        if (!encoder.equals(args[0])) throw Error('Expected one continuous H.264 encoder');
        this.ordinal = submitted;
        if (!uploadLibrary) {
            replayEncoderNv12(frame, submitted, String(pts), 'cuda', width, height);
            return;
        }
        if (!upload) {
            const sourcePool = frame.add(0x188).readPointer();
            if (sourcePool.isNull()) throw Error('Missing SDK encoder surface pool');
            pool = refBuffer(sourcePool);
            frames = Array.from({length: uploadDepth}, () => allocateFrame());
            if (pool.isNull() || frames.some(surface => surface.isNull())) {
                throw Error('Could not retain SDK encoder surfaces');
            }
            upload = openEncoderUpload(uploadLibrary, frame, uploadDepth);
            for (let i = 0; i < Math.min(uploadDepth, totalFrames); ++i) stageMuxFrame(i);
        }
        this.surface = frames[submitted % uploadDepth];
        upload.wait(submitted);
        if (copyFrameProps(this.surface, frame) < 0) throw Error('Could not copy encoder frame properties');
        args[1] = this.surface;
    },
    onLeave(status) {
        if (this.ordinal === undefined) return;
        if (status.toInt32() !== 0) throw Error('SDK encoder rejected staged NV12');
        ++submitted;
        if (!this.surface) return;
        unrefFrame(this.surface);
        const future = this.ordinal + uploadDepth;
        if (future < totalFrames) stageMuxFrame(future);
    },
});

let reportedMux = false;
Interceptor.attach(sdk.base.add(0x519f560), { // FMediaFrameWriter::FinishWriting
    onEnter() {
        this.finishMux = !reportedMux;
        reportedMux = true;
    },
    onLeave() {
        if (!this.finishMux) return;
        const storage = Memory.alloc(Process.pointerSize);
        if (upload) {
            upload.close();
            for (const frame of frames) {
                storage.writePointer(frame);
                freeFrame(storage);
            }
            storage.writePointer(pool);
            unrefBuffer(storage);
        }
        if (retainedMaps) retainedMaps.forEach(matrix => destroyMat(matrix));
        const decoders = [...decoderTimelines.values()].map(({input, output, realPackets}) =>
            ({input, output, realPackets}));
        send({record: 'nv12-mux', submitted, mapCalls, decoders});
    },
});
