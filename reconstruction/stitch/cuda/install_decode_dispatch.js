// Hoisted so install_sdk_render.js leaves the two FFmpeg entry points
// exclusively to the native dispatcher. Keep its prefetch setup/teardown.
function installX5NativeDecoder(config) {
    const library = Module.load(config.dispatch);
    const upload = config.library ? Module.load(config.library) : null;
    const entry = name => library.getExportByName('x5_dispatch_' + name);
    const configure = new NativeFunction(entry('configure'), 'void',
        ['pointer', 'pointer', 'pointer', 'pointer', 'uint']);
    const close = new NativeFunction(entry('close'), 'void', ['pointer']);
    const read = new NativeFunction(entry('counts'), 'void', ['uint', 'pointer']);
    const api = name => sdk.getExportByName(name);
    const render = name => sdkRenderLibrary.getExportByName('x5_' + name);
    const functions = [
        Interceptor.replaceFast(api('avcodec_send_packet'), entry('send')),
        Interceptor.replaceFast(api('avcodec_receive_frame'), entry('receive')),
        sdkSeamPrefetch ? render('prefetch_decoded_seam') : ptr(0),
        api('av_frame_clone'), api('av_frame_free'), api('av_frame_unref'),
        api('av_hwframe_get_buffer'), api('av_frame_copy_props'),
        upload || config.lanes ? render('record_uploaded_decoder_frame') : ptr(0),
        ...['open', 'read', 'metrics', 'close'].map(name =>
            upload ? upload.getExportByName('x5_hybrid_upload_' + name) : ptr(0)),
        api('av_frame_alloc'), api('av_frame_move_ref'), api('av_packet_alloc'), api('av_new_packet'),
        api('av_packet_unref'), api('av_packet_free'),
    ];
    const table = Memory.alloc(functions.length * Process.pointerSize);
    functions.forEach((fn, i) => table.add(i * Process.pointerSize).writePointer(fn));
    if (upload) {
        const plan = new Uint8Array(2 * 12084);
        config.trackRanges.forEach((ranges, track) => {
            for (const [index, [first, count]] of ranges.entries()) {
                const offset = track * 12084 + first;
                const owner = config.owners[track][index];
                if (owner !== 0 && !(config.parallel && owner === 1)) throw Error('Invalid X5 GOP owner');
                plan.fill(1 + owner, offset, offset + count);
            }
        });
        const packed = Memory.alloc(plan.length);
        packed.writeByteArray(plan.buffer);
        const paths = config.rings.map(value => Memory.allocUtf8String(value));
        configure(table, paths[0], paths[1], packed, Number(config.pin));
        if (config.parallel) {
            const parallel = new NativeFunction(entry('parallel'), 'void', ['pointer', 'pointer']);
            parallel(paths[2], paths[3]);
        }
    } else {
        configure(table, ptr(0), ptr(0), ptr(0), 0);
    }
    if (config.window) {
        if (config.depth || upload) throw Error('Shard windows require the SDK decoder');
        const readPacket = api('av_read_frame');
        new NativeFunction(entry('window'), 'void', ['uint', 'uint', 'pointer'])(...config.window, readPacket);
        registerWindowReader = new NativeFunction(entry('reader'), 'void', ['uint', 'pointer']);
        Interceptor.replace(readPacket, entry('read'));
    }
    if (config.depth) {
        if (config.depth > 128 && (!config.earlyLanes || !library.findExportByName('x5_dispatch_producer_waits')))
            throw Error('Deep NVDEC queues require early launch and an updated sdk_decode_dispatch.so');
        const expectedPackets = 2 * (12084 - (config.earlyLanes ? 0 : 5));
        if (config.packets.length !== expectedPackets || (config.earlyLanes && !config.lanes))
            throw Error('Invalid packet index for the selected NVDEC launch mode');
        const configureIndex = new NativeFunction(entry('index'), 'void', ['pointer', 'pointer', 'uint', 'uint']);
        const index = new Uint32Array(3 * config.packets.length);
        config.packets.forEach(([offset, size, template], i) => {
            if (offset > 0xffffffff || size > 0x7fffffff) throw Error('X5 sample exceeds the index layout');
            index[3 * i] = offset;
            index[3 * i + 1] = size;
            index[3 * i + 2] = template & 1;
        });
        const packed = Memory.alloc(index.byteLength);
        packed.writeByteArray(index.buffer);
        configureIndex(Memory.allocUtf8String(config.source), packed, config.packets.length, config.depth);
        if (config.earlySeams) new NativeFunction(entry('early_seams'), 'void', [])();
        if (config.lanes) {
            if (config.mapped) {
                const map = new NativeFunction(entry('map_frames'), 'void', ['uint', 'pointer', 'pointer']);
                map(config.mapped, api('av_buffer_create'), api('av_buffer_unref'));
            }
            if (config.overlapCopy) new NativeFunction(entry('overlap_copy'), 'void', [])();
            const add = new NativeFunction(entry('add_lane'), 'void', ['uint', 'uint']);
            config.lanes.forEach((devices, track) => devices.forEach(device => add(track, device)));
        }
    }
    const uploadCounts = config.uploadDepth
        ? new NativeFunction(entry('upload_counts'), 'void', ['uint', 'pointer']) : null;
    if (uploadCounts) new NativeFunction(entry('upload_ahead'), 'void', ['uint'])(config.uploadDepth);
    Interceptor.attach(api('avcodec_free_context'), {
        onEnter(args) {
            if (!args[0].isNull()) close(args[0].readPointer());
        },
    });
    let reported = false;
    // FinishWriting precedes the reader and render queue destructors.
    // Check the final AVBuffer callbacks after the exporter has shut down.
    if (config.mapped) {
        const get = new NativeFunction(entry('mapped_counts'), 'void', ['uint', 'uint', 'pointer']);
        let checked = false;
        Interceptor.attach(api('_ZN3ins13PlatformSetupD1Ev'), {
            onEnter() {
                if (!reported || checked) return;
                checked = true;
                const data = Memory.alloc(24);
                const retired = [];
                config.lanes.forEach((devices, track) => devices.forEach((_, index) => {
                    get(track, index, data);
                    retired.push({track, index, returned: data.add(16).readU64().toNumber()});
                }));
                // A final asynchronous send can race Frida's process detach.
                const file = new File(output + '/nvdec-retired.json', 'w');
                file.write(JSON.stringify(retired) + '\n');
                file.close();
            },
        });
    }
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (reported) return;
            reported = true;
            const decoders = [0, 1].map(track => {
                const data = Memory.alloc(96);
                read(track, data);
                const field = i => data.add(i * 8).readU64().toNumber();
                const metrics = ['count', 'waitCpuNs', 'copyHostNs', 'waitCudaNs', 'registered'];
                if (config.depth) send({record: 'decoder-ahead', track, peak: field(10), waitNs: field(11)});
                return {track, input: field(0), output: field(1), cpu: field(2), native: field(1) - field(2),
                    forwarded: field(3), discarded: field(4),
                    upload: upload ? Object.fromEntries(metrics.map((key, i) => [key, field(5 + i)])) : null};
            });
            if (uploadCounts) {
                const metrics = Memory.alloc(24);
                for (const row of decoders) {
                    uploadCounts(row.track, metrics);
                    row.upload.queue = {depth: config.uploadDepth, peak: metrics.readU64().toNumber(),
                        waitNs: metrics.add(8).readU64().toNumber(), pending: metrics.add(16).readU64().toNumber()};
                }
            }
            if (config.window) {
                const cut = new NativeFunction(entry('cut'), 'uint', ['uint']);
                for (const row of decoders) row.cut = cut(row.track);
            }
            send({record: upload ? 'hybrid-decode' : 'native-decode', decoders});
            if (config.lanes) {
                const get = new NativeFunction(entry('lane_counts'), 'void', ['uint', 'uint', 'pointer']);
                const mapped = config.mapped ? new NativeFunction(entry('mapped_counts'), 'void',
                    ['uint', 'uint', 'pointer']) : null;
                const startup = config.earlyLanes ? new NativeFunction(entry('startup'), 'void',
                    ['uint', 'uint', 'pointer']) : null;
                const waitEntry = library.findExportByName('x5_dispatch_producer_waits');
                const waits = waitEntry ? new NativeFunction(waitEntry, 'void', ['uint', 'uint', 'pointer']) : null;
                const copies = config.overlapCopy ? new NativeFunction(entry('copy_counts'), 'void',
                    ['uint', 'uint', 'pointer']) : null;
                const data = Memory.alloc(144);
                const field = i => data.add(i * 8).readU64().toNumber();
                config.lanes.forEach((devices, track) => devices.forEach((device, index) => {
                    get(track, index, data);
                    if (mapped) mapped(track, index, data.add(40));
                    if (startup) startup(track, index, data.add(64));
                    if (waits) waits(track, index, data.add(88));
                    if (copies) copies(track, index, data.add(120));
                    send({record: 'nvdec-lane', track, index, device, frames: field(0), peak: field(1),
                          copies: copies ? {retired: field(15), waits: field(16), retireNs: field(17)} : undefined,
                          waitNs: field(2), destination: field(3), peerCopies: field(4),
                          direct: mapped ? field(5) : 0, peakDirect: mapped ? field(6) : 0,
                          returned: mapped ? field(7) : 0,
                          producer: waits ? {depth: field(11), waits: field(12), fullNs: field(13),
                                             startupFullNs: field(14)} : undefined,
                          startup: startup ? {input: field(8), leadNs: field(9), queued: field(10)} : null});
                }));
            }
        },
    });
}
installX5NativeDecoder(X5_DISPATCH_CONFIG);
