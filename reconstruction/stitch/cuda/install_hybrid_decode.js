const hybridConfig = X5_HYBRID_CONFIG;
const hybridLibrary = Module.load(hybridConfig.library);
const hybridNative = (name, result, inputs) => new NativeFunction(sdk.getExportByName(name), result, inputs);
const hybridUpload = (name, result, inputs) => new NativeFunction(hybridLibrary.getExportByName(name), result, inputs);
const hybridSend = sdk.getExportByName('avcodec_send_packet');
const hybridReceive = sdk.getExportByName('avcodec_receive_frame');
const hybridCodecAbi = ['pointer', 'pointer'];
const hybridRealSend = new NativeFunction(hybridSend, 'int', hybridCodecAbi);
const hybridRealReceive = new NativeFunction(hybridReceive, 'int', hybridCodecAbi);
const hybridCloneAddress = sdk.getExportByName('av_frame_clone');
const hybridFreeAddress = sdk.getExportByName('av_frame_free');
const hybridClone = hybridNative('av_frame_clone', 'pointer', ['pointer']);
const hybridUnref = hybridNative('av_frame_unref', 'void', ['pointer']);
const hybridFree = hybridNative('av_frame_free', 'void', ['pointer']);
const hybridNewFrame = hybridNative('av_hwframe_get_buffer', 'int', ['pointer', 'pointer', 'int']);
const hybridCopyProps = hybridNative('av_frame_copy_props', 'int', hybridCodecAbi);
const hybridOpen = hybridUpload('x5_hybrid_upload_open', 'pointer',
    ['pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'uint']);
const hybridRead = hybridUpload('x5_hybrid_upload_read', 'void', ['pointer', 'pointer', 'int64', 'pointer']);
const hybridMetrics = hybridUpload('x5_hybrid_upload_metrics', 'void', ['pointer', 'pointer']);
function uploadMetrics(upload) {
    if (!upload) return null;
    const metrics = Memory.alloc(40);
    hybridMetrics(upload, metrics);
    return Object.fromEntries(['count', 'waitCpuNs', 'copyHostNs', 'waitCudaNs', 'registered'].map((name, i) =>
        [name, metrics.add(i * 8).readU64().toNumber()]));
}
const hybridClose = hybridUpload('x5_hybrid_upload_close', 'void', ['pointer']);
const hybridRecordReady = sdkRenderLibrary.getExportByName('x5_record_uploaded_decoder_frame');
const hybridCpuFrames = new Uint8Array(12084);
for (const [first, count] of hybridConfig.ranges) hybridCpuFrames.fill(1, first, first + count);
const hybridDecoders = new Map();
const hybridReports = [];
const hybridAgain = -11, hybridEof = -541478725;

function hybridDecoder(context) {
    if (context.add(0xc).readS32() !== 0 || context.add(0x18).readS32() !== 173) return null;
    const key = context.toString();
    let decoder = hybridDecoders.get(key);
    if (!decoder) {
        decoder = {input: 0, output: 0, cpu: 0, native: 0, track: -1, ended: false,
            cpuStart: -1, forwarded: 0, discarded: 0};
        hybridDecoders.set(key, decoder);
        hybridReports.push(decoder);
    }
    return decoder;
}

Interceptor.replace(hybridSend, new NativeCallback((context, packet) => {
    const decoder = hybridDecoder(context);
    if (!decoder) return hybridRealSend(context, packet);
    if (packet.isNull()) {
        if (decoder.ended) return hybridEof;
        const status = hybridCpuFrames[decoder.input - 1] ? 0 : hybridRealSend(context, packet);
        if (status === 0) decoder.ended = true;
        return status;
    }
    const pts = packet.add(8).readS64().toNumber();
    const dts = packet.add(16).readS64().toNumber();
    const track = packet.add(0x24).readS32();
    const index = decoder.input;
    if (index >= hybridCpuFrames.length || decoder.ended || pts !== dts || pts !== 1001 * index ||
            (track !== 0 && track !== 1) || (decoder.track >= 0 && decoder.track !== track)) {
        throw Error(`Unexpected X5 decoder packet at index ${index} with PTS ${pts}`);
    }
    decoder.track = track;
    const useCpu = hybridCpuFrames[index];
    const previousCpu = hybridCpuFrames[index - 1] || 0;
    if (useCpu !== previousCpu) {
        if (!(packet.add(0x28).readU32() & 1)) throw Error(`Expected an IDR at X5 decoder cut ${index}`);
        if (useCpu) decoder.cpuStart = index;
    }
    const forward = useCpu && decoder.output < decoder.cpuStart;
    const status = !useCpu || forward ? hybridRealSend(context, packet) : 0;
    if (status === 0) {
        ++decoder.input;
        if (forward) ++decoder.forwarded;
    }
    return status;
}, 'int', hybridCodecAbi));

// Feed just enough of a CPU GOP to release the last pending NVDEC pictures.
// Discard these GPU duplicates when NVDEC later returns them.
function hybridNativeFrame(context, frame, decoder, index) {
    while (true) {
        const status = hybridRealReceive(context, frame);
        if (status !== 0) return status;
        const pts = frame.add(0x88).readS64().toNumber();
        const decoded = pts / 1001;
        if (decoded < index && hybridCpuFrames[decoded]) {
            ++decoder.discarded;
            hybridUnref(frame);
            continue;
        }
        if (decoded !== index) throw Error(`Unexpected NVDEC frame ${decoded} while waiting for ${index}`);
        return 0;
    }
}

Interceptor.replace(hybridReceive, new NativeCallback((context, frame) => {
    const decoder = hybridDecoder(context);
    if (!decoder) return hybridRealReceive(context, frame);
    const index = decoder.output;
    if (index >= decoder.input) {
        hybridUnref(frame);
        if (decoder.ended) return hybridEof;
        if (decoder.discarded < decoder.forwarded) {
            const status = hybridNativeFrame(context, frame, decoder, index);
            if (status === 0) throw Error('Unexpected NVDEC output without an accepted packet');
            return status;
        }
        return hybridAgain;
    }
    const pts = index * 1001;
    if (!hybridCpuFrames[index]) {
        const status = hybridNativeFrame(context, frame, decoder, index);
        if (status !== 0) {
            if (status === hybridEof) throw Error(`NVDEC drained before X5 frame ${index}`);
            return status;
        }
        if (frame.add(0x88).readS64().toNumber() !== pts ||
                frame.add(0x74).readS32() !== 117 || frame.add(0x188).readPointer().isNull()) {
            throw Error(`Unexpected native X5 decoder output at ${index}`);
        }
        if (!decoder.template) {
            decoder.template = hybridClone(frame);
            if (decoder.template.isNull()) throw Error('Could not retain an SDK decoder frame template');
            decoder.properties = Memory.alloc(8);
        }
        ++decoder.native;
    } else {
        if (!decoder.template) throw Error('CPU decoding began before the SDK CUDA decoder was initialized');
        hybridUnref(frame);
        const pool = decoder.template.add(0x188).readPointer();
        if (hybridNewFrame(pool, frame, 0) < 0 || hybridCopyProps(frame, decoder.template) < 0) {
            throw Error('Could not allocate the CPU output in the SDK CUDA decoder pool');
        }
        decoder.upload ??= hybridOpen(Memory.allocUtf8String(hybridConfig.rings[decoder.track]), frame, hybridRecordReady,
            hybridCloneAddress, hybridFreeAddress, Number(hybridConfig.pin));
        hybridRead(decoder.upload, frame, pts, decoder.properties);
        frame.add(0x88).writeS64(pts);
        frame.add(0x158).writeS64(pts); // best_effort_timestamp in the verified SDK AVFrame ABI.
        frame.add(0x78).writeS32(decoder.properties.readS32());
        frame.add(0x7c).writeS32(decoder.properties.add(4).readS32());
        ++decoder.cpu;
    }
    ++decoder.output;
    return 0;
}, 'int', hybridCodecAbi));

Interceptor.attach(sdk.getExportByName('avcodec_free_context'), {
    onEnter(args) {
        if (args[0].isNull()) return;
        const key = args[0].readPointer().toString();
        const decoder = hybridDecoders.get(key);
        if (!decoder) return;
        if (decoder.upload) {
            decoder.metrics = uploadMetrics(decoder.upload);
            hybridClose(decoder.upload);
            decoder.upload = null;
        }
        if (decoder.template) {
            const storage = Memory.alloc(Process.pointerSize);
            storage.writePointer(decoder.template);
            hybridFree(storage);
        }
        hybridDecoders.delete(key);
    },
});
let hybridReported = false;
Interceptor.attach(sdk.base.add(0x519f560), {
    onLeave() {
        if (hybridReported) return;
        hybridReported = true;
        send({record:'hybrid-decode', decoders:hybridReports.map(decoder => {
            const {track, input, output, cpu, native, forwarded, discarded} = decoder;
            return {track, input, output, cpu, native, forwarded, discarded,
                upload: decoder.metrics || uploadMetrics(decoder.upload)};
        })});
    },
});
