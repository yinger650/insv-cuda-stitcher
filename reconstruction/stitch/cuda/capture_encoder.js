// Executed together with capture_stitch_draw.js in a new owned SDK process.
// ELF VMAs and AVFrame layout are for SDK 3.1.5 Linux x86-64, not system FFmpeg.
const captureEncoder = CAPTURE_ENCODER;
const hashEncoder = HASH_ENCODER;
const archiveEncoder = typeof ARCHIVE_ENCODER_NV12 !== 'undefined' && ARCHIVE_ENCODER_NV12;
const archivePath = typeof ARCHIVE_ENCODER_PATH === 'undefined' ? `${output}/encoder.nv12` : ARCHIVE_ENCODER_PATH;
const archiveIpc = typeof ARCHIVE_ENCODER_IPC_LIBRARY !== 'undefined';
const archiveIpcDirect = typeof ARCHIVE_ENCODER_IPC_DIRECT !== 'undefined' && ARCHIVE_ENCODER_IPC_DIRECT;
const archiveIpcRender = typeof ARCHIVE_ENCODER_IPC_RENDER !== 'undefined' && ARCHIVE_ENCODER_IPC_RENDER;
const archiveIpcRenderReadback = typeof ARCHIVE_ENCODER_IPC_RENDER_READBACK !== 'undefined'
    && ARCHIVE_ENCODER_IPC_RENDER_READBACK;
const archiveIpcAsyncHash = typeof ARCHIVE_ENCODER_IPC_ASYNC_HASH !== 'undefined' && ARCHIVE_ENCODER_IPC_ASYNC_HASH;
const liveAsyncHash = typeof LIVE_NV12_DIGEST_LIBRARY !== 'undefined';
let configureArchiveRenderSlots;
if (captureEncoder || hashEncoder || archiveEncoder) {
    const ff = {
        alloc: new NativeFunction(sdk.base.add(0x8093a60), 'pointer', []),
        free: new NativeFunction(sdk.base.add(0x8093d10), 'void', ['pointer']),
        transfer: new NativeFunction(sdk.base.add(0x8096480), 'int', ['pointer', 'pointer', 'int']),
        pixelFormat: new NativeFunction(sdk.base.add(0x80b1de0), 'pointer', ['int']),
        getRational: new NativeFunction(sdk.base.add(0x80adb80), 'int', ['pointer', 'pointer', 'int', 'pointer']),
    };
    const timeBaseName = Memory.allocUtf8String('time_base');
    const encoderStop = firstDraw + drawLimit + 4;
    let videoOrdinal = 0;
    let archive;
    let archiveOpen;
    let archiveWrite;
    let archiveClose;
    let archiveContext;
    let openIpc;
    let sendIpc;
    let closeIpc;
    let ipcSender;
    let getRenderReadback;
    let waitReadback;
    let enqueueDigest;
    let finishDigests;
    let hashMetadata = [];
    function flushHashMetadata() {
        if (!hashMetadata.length) return;
        send({record: 'encoder-hash-batch', frames: hashMetadata});
        hashMetadata = [];
    }
    if (archiveIpc) {
        const library = Module.load(ARCHIVE_ENCODER_IPC_LIBRARY);
        let sendName = 'x5_nv12_ipc_send';
        let closeName = 'x5_nv12_ipc_close_sender';
        if (archiveIpcRender) {
            sendName = archiveIpcRenderReadback ? 'x5_nv12_ipc_send_readback' : 'x5_nv12_ipc_send_rendered';
            closeName = 'x5_nv12_ipc_close_render_sender';
            configureArchiveRenderSlots = renderLibrary => {
                const createName = archiveIpcRenderReadback
                    ? 'x5_nv12_ipc_create_readback_sender' : 'x5_nv12_ipc_create_render_sender';
                const createSender = new NativeFunction(library.getExportByName(createName),
                    'pointer', ['pointer', 'uint']);
                const configure = new NativeFunction(renderLibrary.getExportByName('x5_set_sdk_render_slots'),
                    'void', ['pointer', 'pointer']);
                ipcSender = createSender(Memory.allocUtf8String(archivePath), sourceFrameCount);
                configure(ipcSender, library.getExportByName('x5_nv12_ipc_reserve_render_slot'));
                if (archiveIpcRenderReadback) {
                    new NativeFunction(renderLibrary.getExportByName('x5_enable_sdk_render_slot_readback'),
                        'void', [])();
                    getRenderReadback = new NativeFunction(renderLibrary.getExportByName('x5_get_sdk_render_slot_readback'),
                        'pointer', ['pointer']);
                }
            };
        } else {
            const openName = archiveIpcDirect ? 'x5_nv12_ipc_open_shared_sender' : 'x5_nv12_ipc_open_sender';
            openIpc = new NativeFunction(library.getExportByName(openName), 'pointer', ['pointer', 'uint', 'pointer']);
            if (archiveIpcDirect) sendName = 'x5_nv12_ipc_send_shared';
        }
        const sendArgs = ['pointer', 'uint', 'pointer'];
        if (archiveIpcRenderReadback) sendArgs.push('pointer');
        sendIpc = new NativeFunction(library.getExportByName(sendName), archiveIpcDirect ? 'pointer' : 'void', sendArgs);
        closeIpc = new NativeFunction(library.getExportByName(closeName), 'void', ['pointer']);
    } else if (archiveEncoder) {
        const libc = Process.getModuleByName('libc.so.6');
        archiveOpen = new NativeFunction(libc.getExportByName('fopen'), 'pointer', ['pointer', 'pointer']);
        archiveWrite = new NativeFunction(libc.getExportByName('fwrite'), 'ulong',
            ['pointer', 'ulong', 'ulong', 'pointer']);
        archiveClose = new NativeFunction(libc.getExportByName('fclose'), 'int', ['pointer']);
    }
    if (liveAsyncHash) {
        if (archiveEncoder || archiveIpc || !hashEncoder) throw Error('Unexpected live digest configuration');
        configureArchiveRenderSlots = renderLibrary => {
            new NativeFunction(renderLibrary.getExportByName('x5_enable_sdk_encoder_readback'), 'void', [])();
            waitReadback = renderLibrary.getExportByName('x5_wait_sdk_encoder_readback');
            getRenderReadback = new NativeFunction(renderLibrary.getExportByName('x5_get_sdk_encoder_readback'),
                'pointer', ['pointer', 'pointer']);
        };
    }
    if (archiveIpcAsyncHash || liveAsyncHash) {
        // The shard's sourceFrameCount is defined by the script loaded after
        // this one. Resolve it only when the encoder receives its first frame.
        let count;
        const library = Module.load(liveAsyncHash ? LIVE_NV12_DIGEST_LIBRARY : ARCHIVE_ENCODER_IPC_LIBRARY);
        const crypto = Module.load('libcrypto.so.3');
        const open = new NativeFunction(library.getExportByName('x5_nv12_ipc_open_digests'), 'pointer',
            ['uint', 'pointer', 'pointer', 'pointer']);
        const submit = new NativeFunction(library.getExportByName('x5_nv12_ipc_submit_digest'), 'void',
            ['pointer', 'uint', 'pointer', 'pointer']);
        const submitPending = liveAsyncHash
            ? new NativeFunction(library.getExportByName('x5_nv12_submit_pending_digest'), 'void',
                ['pointer', 'uint', 'pointer', 'pointer', 'pointer', 'pointer']) : null;
        const finish = liveAsyncHash
            ? new NativeFunction(library.getExportByName('x5_nv12_finish_pending_digests'), 'uint',
                ['pointer', 'pointer', 'pointer'])
            : new NativeFunction(library.getExportByName('x5_nv12_ipc_finish_digests'), 'uint',
                ['pointer', 'pointer']);
        let queue;
        enqueueDigest = (ordinal, frame, pixels, pending) => {
            if (!queue) {
                count = liveAsyncHash ? 12085 : sourceFrameCount;
                queue = open(count, crypto.getExportByName('SHA256'),
                    sdk.getExportByName('av_buffer_ref'), sdk.getExportByName('av_buffer_unref'));
            }
            if (pending) submitPending(queue, ordinal, frame, pixels, waitReadback, pending.readPointer());
            else submit(queue, ordinal, frame, pixels);
        };
        finishDigests = () => {
            flushHashMetadata();
            const bytes = 32 * count;
            const output = Memory.alloc(bytes);
            const timings = liveAsyncHash ? Memory.alloc(24) : null;
            const peak = timings ? finish(queue, output, timings) : finish(queue, output);
            queue = null;
            if (timings) {
                const field = i => timings.add(8 * i).readU64().toNumber();
                send({record: 'encoder-hash-worker', count, peak,
                      waits: field(0), waitNs: field(1), hashNs: field(2)});
            }
            const digits = Array.from({length: 256}, (_unused, byte) => byte.toString(16).padStart(2, '0'));
            const sha256s = Array.from(new Uint8Array(output.readByteArray(bytes)), byte => digits[byte]).join('');
            send({record: 'encoder-digests', sha256s, peak});
        };
    }
    let sha;
    if (hashEncoder && !enqueueDigest) {
        const crypto = Module.load('libcrypto.so.3');
        const call = (name, result, inputs) => new NativeFunction(crypto.getExportByName(name), result, inputs);
        sha = {
            alloc: call('EVP_MD_CTX_new', 'pointer', []),
            free: call('EVP_MD_CTX_free', 'void', ['pointer']),
            algorithm: call('EVP_sha256', 'pointer', [])(),
            start: call('EVP_DigestInit_ex', 'int', ['pointer', 'pointer', 'pointer']),
            update: call('EVP_DigestUpdate', 'int', ['pointer', 'pointer', 'ulong']),
            finish: call('EVP_DigestFinal_ex', 'int', ['pointer', 'pointer', 'pointer']),
        };
    }

    function format(frame) {
        const name = ff.pixelFormat(frame.add(0x74).readS32());
        return name.isNull() ? 'unknown' : name.readUtf8String();
    }

    function planeOf(frame, plane, width, height) {
        const data = frame.add(plane * Process.pointerSize).readPointer();
        const pitch = frame.add(0x40 + 4 * plane).readS32();
        if (data.isNull() || pitch < width || pitch > width * 8) throw Error('Unsupported AVFrame plane');
        return {data, pitch, width, height};
    }

    function visitPlane({data, pitch, width, height}, visit) {
        if (pitch === width) visit(data, width * height);
        else for (let row = 0; row < height; ++row) visit(data.add(row * pitch), width);
    }

    function dumpPlane(image, prefix, plane) {
        const name = `${prefix}-plane-${plane}.bin`;
        const file = new File(`${output}/${name}`, 'wb');
        try { visitPlane(image, (data, size) => file.write(data.readByteArray(size))); }
        finally { file.close(); }
        return {name, pitch: image.pitch, bytes: image.width * image.height};
    }

    function hashPlanes(images) {
        const digest = Memory.alloc(32);
        const ctx = sha.alloc();
        if (ctx.isNull()) throw Error('Could not allocate EVP digest context');
        try {
            if (sha.start(ctx, sha.algorithm, ptr(0)) !== 1) throw Error('Could not initialize SHA-256');
            for (const image of images) visitPlane(image, (data, size) => {
                if (sha.update(ctx, data, size) !== 1) throw Error('SHA-256 update failed');
            });
            if (sha.finish(ctx, digest, ptr(0)) !== 1) throw Error('SHA-256 finalization failed');
            return Array.from(new Uint8Array(digest.readByteArray(32)),
                byte => byte.toString(16).padStart(2, '0')).join('');
        } finally {
            sha.free(ctx);
        }
    }

    Interceptor.attach(sdk.base.add(0x7d72640), {
        onEnter(args) {
            const frame = args[1];
            const renderActive = typeof sdkRenderDeliver !== 'undefined';
            if (frame.isNull()) {
                if (archiveContext && args[0].equals(archiveContext)) {
                    if (finishDigests) {
                        finishDigests();
                        finishDigests = undefined;
                    }
                    if (ipcSender) {
                        closeIpc(ipcSender);
                        ipcSender = null;
                    } else if (archive) {
                        if (archiveClose(archive)) throw Error('Could not finalize encoder NV12 archive');
                        archive = null;
                    }
                }
                return;
            }
            if (!renderActive && !hashEncoder && !archiveEncoder && videoOrdinal >= encoderStop) return;
            const width = frame.add(0x68).readS32(), height = frame.add(0x6c).readS32();
            if (width <= 0 || height <= 0 || (width | height) & 1 || width > 8192 || height > 8192) return;
            if (typeof fdsLookaheadFrame !== 'undefined' &&
                frame.add(0x88).readS64().toNumber() === (fdsLookaheadFrame - firstSourceFrame) * 1001) {
                const lookaheadCounters = {
                    skippedUploads: sdkRenderSkippedUploads.readU32(),
                    skippedIntermediateUploads: sdkRenderSkippedIntermediateUploads.readU32(),
                };
                if (sdkSeamCounts) {
                    const seam = Memory.alloc(8);
                    sdkSeamCounts(seam);
                    lookaheadCounters.seamLumaRemaps = seam.readU32();
                    lookaheadCounters.skippedSeamLumaCopies = seam.add(4).readU32();
                }
                if (sdkSeamDownloadCounts) {
                    const results = Memory.alloc(8);
                    sdkSeamDownloadCounts(results);
                    lookaheadCounters.seamLumaDownloads = results.readU32();
                    lookaheadCounters.seamPairDownloads = results.add(4).readU32();
                }
                if (sdkSeamEventWaits) lookaheadCounters.seamDecodeEventWaits = sdkSeamEventWaits();
                send({record: 'fds-lookahead-output', pts: videoOrdinal * 1001, lookaheadCounters,
                    cudaMedianCalls: sdkMedianCalls(),
                    cudaFlowTransfers: typeof flowTransferCounts === 'undefined' ? null : flowTransferCounts()});
                return;
            }
            const ordinal = videoOrdinal++;
            const wantPixels = captureEncoder && ordinal >= Math.max(0, firstDraw - 4) && ordinal < encoderStop;
            if (!renderActive && !wantPixels && !hashEncoder && !archiveEncoder) return;
            const prefix = `encoder-${ordinal}`;
            const pts = frame.add(0x88).readS64().toString();
            const nativeFormat = format(frame);
            if (typeof replayEncoderNv12 === 'function') {
                replayEncoderNv12(frame, ordinal, pts, nativeFormat, width, height);
            }
            let cudaRender;
            if (renderActive) {
                const counts = Memory.alloc(sdkRenderAsync ? 32 : sdkRenderDirectEncoder ? 28 : 24);
                sdkRenderDeliver(frame, counts);
                cudaRender = {frames: counts.readU32(), submitted: counts.add(4).readU32()};
                if (sdkRenderDecoderInputs) cudaRender.decoderFrames = counts.add(8).readU32();
                if (sdkRenderMapBypass) {
                    cudaRender.hostMapFrames = counts.add(12).readU32();
                    cudaRender.hostMapUploads = counts.add(16).readU32();
                }
                if (sdkRenderFootprints) cudaRender.footprintFrames = counts.add(20).readU32();
                if (sdkRenderDirectEncoder) cudaRender.directEncoderFrames = counts.add(24).readU32();
                if (sdkRenderAsync) cudaRender.asyncFrames = counts.add(28).readU32();
                if (sdkRenderSkippedUploads) cudaRender.skippedUploads = sdkRenderSkippedUploads.readU32();
                if (sdkRenderSkippedIntermediateUploads) {
                    cudaRender.skippedIntermediateUploads = sdkRenderSkippedIntermediateUploads.readU32();
                }
                if (sdkSeamCounts) {
                    const seam = Memory.alloc(8);
                    sdkSeamCounts(seam);
                    cudaRender.seamLumaRemaps = seam.readU32();
                    cudaRender.skippedSeamLumaCopies = seam.add(4).readU32();
                }
                if (sdkSeamDownloadCounts) {
                    const results = Memory.alloc(8);
                    sdkSeamDownloadCounts(results);
                    cudaRender.seamLumaDownloads = results.readU32();
                    cudaRender.seamPairDownloads = results.add(4).readU32();
                }
                if (sdkSeamEventWaits) cudaRender.seamDecodeEventWaits = sdkSeamEventWaits();
            }
            if (!wantPixels && !hashEncoder && !archiveEncoder) return;
            let validationPixels, pending;
            if (liveAsyncHash) {
                if (nativeFormat !== 'cuda' || width !== LIVE_NV12_SIZE[0] || height !== LIVE_NV12_SIZE[1] ||
                    (archiveContext && !args[0].equals(archiveContext)) || pts !== String(ordinal * 1001))
                    throw Error('Unexpected continuous CUDA encoder input');
                archiveContext = args[0];
                if (!wantPixels) pending = Memory.alloc(Process.pointerSize);
                validationPixels = getRenderReadback(frame, pending || ptr(0));
            } else if (archiveIpc) {
                if (nativeFormat !== 'cuda' || (archiveContext && !args[0].equals(archiveContext))) {
                    throw Error('Expected a single CUDA NV12 stream for IPC');
                }
                if (!ipcSender) {
                    if (archiveContext || archiveIpcRender) throw Error('CUDA NV12 sender is unavailable');
                    ipcSender = openIpc(Memory.allocUtf8String(archivePath), sourceFrameCount, frame);
                }
                archiveContext = args[0];
                validationPixels = getRenderReadback
                    ? sendIpc(ipcSender, ordinal, frame, getRenderReadback(frame))
                    : sendIpc(ipcSender, ordinal, frame);
            }
            let host = frame;
            let owned = false;
            try {
                if (nativeFormat === 'cuda' && !validationPixels) {
                    host = ff.alloc();
                    if (host.isNull()) throw Error('Could not allocate FFmpeg frame for readback');
                    owned = true;
                    const rc = ff.transfer(host, frame, 0);
                    if (rc < 0) throw Error(`Hardware frame readback failed (${rc})`);
                }
                const hostFormat = validationPixels ? 'nv12' : format(host);
                const images = validationPixels
                    ? [{data: validationPixels, pitch: width, width, height},
                        {data: validationPixels.add(width * height), pitch: width, width, height: height / 2}]
                    : [planeOf(host, 0, width, height)];
                if (hostFormat === 'nv12') {
                    if (!validationPixels) images.push(planeOf(host, 1, width, height / 2));
                }
                else if (hostFormat === 'yuv420p' || hostFormat === 'yuvj420p') {
                    images.push(planeOf(host, 1, width / 2, height / 2), planeOf(host, 2, width / 2, height / 2));
                } else throw Error(`Unsupported encoder pixel format ${hostFormat}`);
                const frameInfo = {ordinal, pts, width, height, nativeFormat, hostFormat};
                if (archiveEncoder && !archiveIpc) {
                    if (hostFormat !== 'nv12' || width !== 1920 || height !== 960 ||
                        (archiveContext && !args[0].equals(archiveContext))) {
                        throw Error('Expected a single 1920x960 NV12 encoder stream');
                    }
                    if (!archive) {
                        if (archiveContext) throw Error('NV12 archive already closed');
                        archive = archiveOpen(Memory.allocUtf8String(archivePath), Memory.allocUtf8String('wb'));
                        if (archive.isNull()) throw Error('Could not open packed encoder NV12 archive');
                    }
                    archiveContext = args[0];
                    for (const image of images) visitPlane(image, (data, size) => {
                        if (archiveWrite(data, 1, size, archive).toNumber() !== size) {
                            throw Error('Could not write packed encoder NV12 frame');
                        }
                    });
                }
                if (cudaRender) frameInfo.cudaRender = cudaRender;
                if (typeof sdkRenderBypass !== 'undefined' && sdkRenderBypass) {
                    frameInfo.cudaRenderBypass = readSdkRenderBypassCounts();
                }
                if (typeof sdkMedianCalls !== 'undefined') frameInfo.cudaMedianCalls = sdkMedianCalls();
                if (typeof flowTransferCounts !== 'undefined') frameInfo.cudaFlowTransfers = flowTransferCounts();
                if (ordinal === 12084 && typeof readCompactFlows !== 'undefined' && readCompactFlows) {
                    frameInfo.cudaCompactFlowTransfers = compactFlowCounts();
                }
                if (typeof sdkInversePairs !== 'undefined') {
                    frameInfo.cudaInversePairs = sdkInversePairs();
                    frameInfo.cudaInverseSplits = sdkInverseSplits();
                    if (ordinal === 12084 && sdkWaveLaunches) frameInfo.cudaWaveLaunches = sdkWaveLaunches();
                    if (ordinal === 12084 && sdkStepStats) frameInfo.cudaStepGraph = sdkStepStats();
                }
                if (wantPixels) {
                    const q = Memory.alloc(8);
                    const encoderContextTimeBase = ff.getRational(args[0], timeBaseName, 0, q) < 0 ? null :
                        [q.readS32(), q.add(4).readS32()];
                    const planes = images.map((image, index) => dumpPlane(image, prefix, index));
                    this.encoder = {record: 'encoder', prefix, encoderContextTimeBase, ...frameInfo, planes};
                }
                if (hashEncoder) {
                    this.hash = {record: 'encoder-hash', ...frameInfo};
                    if (enqueueDigest) enqueueDigest(ordinal, frame, validationPixels, pending);
                    else this.hash.sha256 = hashPlanes(images);
                }
            } finally {
                if (owned) {
                    const address = Memory.alloc(Process.pointerSize);
                    address.writePointer(host);
                    ff.free(address);
                }
            }
        },
        onLeave(result) {
            const sendStatus = result.toInt32();
            if (this.encoder) send({...this.encoder, sendStatus});
            if (this.hash) {
                const frame = {...this.hash, sendStatus};
                if (enqueueDigest) {
                    hashMetadata.push(frame);
                    if (hashMetadata.length === 64) flushHashMetadata();
                } else {
                    send(frame);
                }
            }
        },
    });
}
