// Borrow the first video encoder context, with the stock SDK configuration and CUDA pool.
// This benchmark writes video packets directly, bypassing video production and the MP4 muxer.
const encoderSend = sdk.getExportByName('avcodec_send_frame');
const nativeEncoderCall = (name, result, types) => new NativeFunction(sdk.getExportByName(name), result, types);
const submitEncoderFrame = new NativeFunction(encoderSend, 'int', ['pointer', 'pointer']);
const receiveEncoderPacket = nativeEncoderCall('avcodec_receive_packet', 'int', ['pointer', 'pointer']);
const allocateEncoderFrame = nativeEncoderCall('av_frame_alloc', 'pointer', []);
const releaseEncoderFrame = nativeEncoderCall('av_frame_unref', 'void', ['pointer']);
const allocateCudaSurface = nativeEncoderCall('av_hwframe_get_buffer', 'int', ['pointer', 'pointer', 'int']);
const copyEncoderFrameProperties = nativeEncoderCall('av_frame_copy_props', 'int', ['pointer', 'pointer']);
const allocateEncoderPacket = nativeEncoderCall('av_packet_alloc', 'pointer', []);
const releaseEncoderPacket = nativeEncoderCall('av_packet_unref', 'void', ['pointer']);
// The SDK's asynchronous exporter has been intercepted mid-run. Close the
// benchmark files explicitly before exiting without running its global destructors.
const endEncoderBenchmark = new NativeFunction(Process.getModuleByName('libc.so.6').getExportByName('_exit'),
    'void', ['int']);
const encoderUploadLibrary = typeof NV12_UPLOAD_LIBRARY === 'undefined' ? null : Module.load(NV12_UPLOAD_LIBRARY);
const encoderWindow = typeof NV12_ENCODER_WINDOW === 'undefined' ?
    { preroll: 0, appendTail: true } : NV12_ENCODER_WINDOW;
const residentEncoder = typeof NV12_ENCODER_RESIDENT !== 'undefined' && NV12_ENCODER_RESIDENT;
const moveEncoderPacket = residentEncoder
    ? nativeEncoderCall('av_packet_move_ref', 'void', ['pointer', 'pointer']) : null;
const freeEncoderPacket = residentEncoder ? nativeEncoderCall('av_packet_free', 'void', ['pointer']) : null;
const residentCopyLibrary = typeof NV12_RESIDENT_COPY_LIBRARY === 'undefined'
    ? null : Module.load(NV12_RESIDENT_COPY_LIBRARY);

Interceptor.replace(encoderSend, new NativeCallback((context, template) => {
    if (template.isNull() || template.add(0x74).readS32() !== 0x75) return submitEncoderFrame(context, template);
    const width = template.add(0x68).readS32(), height = template.add(0x6c).readS32();
    const framesContext = template.add(0x188).readPointer();
    if (width !== 1920 || height !== 960 || framesContext.isNull() || template.add(0x88).readS64().toNumber() !== 0) {
        throw Error('Unexpected first SDK encoder frame');
    }
    const count = replayEncoderFrameCount + Number(encoderWindow.appendTail);
    const depth = residentEncoder ? count : encoderUploadLibrary ? 8 : 1;
    const frames = Array.from({length: depth}, () => allocateEncoderFrame());
    const pooledFrame = residentCopyLibrary ? allocateEncoderFrame() : null;
    const packet = allocateEncoderPacket();
    const retainedPackets = residentEncoder
        ? Array.from({length: count - encoderWindow.preroll}, () => allocateEncoderPacket()) : [];
    if (frames.some(frame => frame.isNull()) || (pooledFrame && pooledFrame.isNull()) || packet.isNull() ||
        retainedPackets.some(item => item.isNull())) {
        throw Error('Could not allocate encoder benchmark buffers');
    }
    const archive = new File(`${output}/avpackets.bin`, 'wb');
    let received = 0;
    let written = 0;
    let totalBytes = 0;
    const again = -11, eof = -541478725;
    const residentCopy = residentCopyLibrary ? (() => {
        const open = new NativeFunction(residentCopyLibrary.getExportByName('x5_nv12_resident_copy_open'),
            'pointer', ['pointer']);
        const copy = new NativeFunction(residentCopyLibrary.getExportByName('x5_nv12_resident_copy_frame'),
            'void', ['pointer', 'pointer', 'pointer']);
        const close = new NativeFunction(residentCopyLibrary.getExportByName('x5_nv12_resident_copy_close'),
            'void', ['pointer']);
        const session = open(template);
        return {frame: (source, target) => copy(session, source, target), close: () => close(session)};
    })() : null;

    function writePacket(encoded, size) {
        archive.write(new Uint32Array([size]).buffer);
        archive.write(encoded.add(24).readPointer().readByteArray(size));
    }

    function drain() {
        for (;;) {
            const status = receiveEncoderPacket(context, packet);
            if (status === again || status === eof) return status;
            if (status < 0) throw Error(`Could not receive benchmark packet (${status})`);
            const size = packet.add(32).readS32();
            const pts = packet.add(8).readS64().toNumber(), dts = packet.add(16).readS64().toNumber();
            if (pts !== received * 1001 || dts !== pts || size <= 0) {
                throw Error(`Unexpected encoder packet timing or size at frame ${received}`);
            }
            if (received >= encoderWindow.preroll) {
                if (residentEncoder) moveEncoderPacket(retainedPackets[written], packet);
                else writePacket(packet, size);
                ++written;
                totalBytes += size;
            }
            ++received;
            releaseEncoderPacket(packet);
        }
    }

    const preloadStarted = Date.now();
    const upload = encoderUploadLibrary ? openEncoderUpload(encoderUploadLibrary, template, depth) : null;
    function prepare(frame, ordinal) {
        if (allocateCudaSurface(framesContext, frame, 0) < 0 || copyEncoderFrameProperties(frame, template) < 0) {
            throw Error(`Could not allocate SDK surface for frame ${ordinal}`);
        }
        frame.add(0x88).writeS64(ordinal * 1001);
    }
    function stage(ordinal) {
        const frame = frames[ordinal % depth];
        prepare(frame, ordinal);
        if (upload) upload.schedule(frame, ordinal);
        else replayEncoderNv12(frame, ordinal, String(ordinal * 1001), 'cuda', width, height);
    }
    if (residentEncoder) {
        for (let ordinal = 0; ordinal < count; ++ordinal) stage(ordinal);
    }
    const started = residentEncoder ? Date.now() : preloadStarted;
    if (upload) {
        for (let ordinal = 0; ordinal < Math.min(depth, count); ++ordinal) stage(ordinal);
    }
    for (let ordinal = 0; ordinal < count; ++ordinal) {
        const frame = frames[ordinal % depth];
        if (upload) upload.wait(ordinal);
        else if (!residentEncoder) stage(ordinal);
        if (residentCopy) {
            prepare(pooledFrame, ordinal);
            residentCopy.frame(frame, pooledFrame);
        }
        const input = pooledFrame || frame;
        if (submitEncoderFrame(context, input) < 0) throw Error(`Could not encode frame ${ordinal}`);
        releaseEncoderFrame(input);
        if (upload && ordinal + depth < count) stage(ordinal + depth);
        drain();
    }
    if (submitEncoderFrame(context, ptr(0)) < 0 || drain() !== eof || received !== count) {
        throw Error('Could not flush the H.264 encoder window');
    }
    const writeStarted = Date.now();
    if (residentEncoder) {
        const storage = Memory.alloc(Process.pointerSize);
        for (const encoded of retainedPackets) {
            writePacket(encoded, encoded.add(32).readS32());
            storage.writePointer(encoded);
            freeEncoderPacket(storage);
        }
    }
    archive.close();
    if (upload) upload.close();
    if (residentCopy) residentCopy.close();
    const result = new File(`${output}/encoder-timing.json`, 'wb');
    const seconds = ((residentEncoder ? writeStarted : Date.now()) - started) / 1000;
    const phases = residentEncoder ? {preloadSeconds: (started - preloadStarted) / 1000,
                                      writeSeconds: (Date.now() - writeStarted) / 1000} : {};
    result.write(JSON.stringify({packets: written, encodedPackets: received, totalBytes, seconds, ...phases}));
    result.close();
    endEncoderBenchmark(0);
    return 0;
}, 'int', ['pointer', 'pointer']));
