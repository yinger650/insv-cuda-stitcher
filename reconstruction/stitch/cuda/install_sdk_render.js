// The original GL path remains available during the direct encoder comparison.
const sdkRenderLibrary = Module.load(CUDA_RENDER_LIBRARY);
const sdkRenderInit = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_sdk_render'),
    'void', ['pointer']);
const sdkRenderGl = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_sdk_render_gl'),
    'void', ['pointer']);
const sdkRenderSubmit = new NativeFunction(sdkRenderLibrary.getExportByName('x5_render_sdk_frame'),
    'void', ['int64', 'uint', 'uchar']);
const sdkRenderDeliver = new NativeFunction(sdkRenderLibrary.getExportByName('x5_deliver_sdk_frame'),
    'void', ['pointer', 'pointer']);
const sdkRenderDiscardOutput = CUDA_RENDER_DISCARD_OUTPUT;
if (sdkRenderDiscardOutput) {
    new NativeFunction(sdkRenderLibrary.getExportByName('x5_discard_sdk_map_uploads'), 'void', [])();
} else {
    sdkRenderInit(Memory.allocUtf8String(CUDA_RENDER_PROJECTION));
}
const sdkEncoderSourceOffset = CUDA_RENDER_ENCODER_OFFSET;
if (sdkEncoderSourceOffset) {
    const setEncoderSourceOffset = new NativeFunction(sdkRenderLibrary.getExportByName('x5_set_encoder_source_offset'),
        'void', ['int64']);
    setEncoderSourceOffset(sdkEncoderSourceOffset);
}

const sdkRenderTime = new Map();
const sdkRenderPrograms = new Set();
const sdkRenderBypass = CUDA_RENDER_BYPASS;
const sdkRenderDecoderInputs = CUDA_RENDER_DECODER_INPUTS;
const sdkRenderDirectEncoder = CUDA_RENDER_DIRECT_ENCODER;
if (sdkRenderDirectEncoder) {
    const configure = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_sdk_encoder_buffers'),
        'void', ['pointer', 'pointer']);
    configure(sdk.getExportByName('av_buffer_create'), sdk.getExportByName('av_buffer_unref'));
}
if (typeof configureArchiveRenderSlots === 'function') configureArchiveRenderSlots(sdkRenderLibrary);
const sdkRenderAsync = CUDA_RENDER_ASYNC;
if (sdkRenderAsync) {
    const configure = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_sdk_render_async'),
        'void', ['pointer', 'pointer']);
    configure(sdk.getExportByName('av_frame_clone'), sdk.getExportByName('av_frame_free'));
}
const sdkRenderMapBypass = CUDA_RENDER_MAP_BYPASS;
const sdkMapDeltaCounts = sdkRenderLibrary.findExportByName('x5_map_delta_counts');
if (sdkMapDeltaCounts && sdkRenderAsync && sdkRenderMapBypass && !sdkRenderDiscardOutput) {
    const read = new NativeFunction(sdkMapDeltaCounts, 'void', ['pointer']);
    let done = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (done) return;
            done = true;
            const counts = Memory.alloc(32);
            read(counts);
            const [full, partial, unchanged, chunks] = [0, 8, 16, 24].map(i => counts.add(i).readU64().toNumber());
            send({record: 'map-deltas', full, partial, unchanged, chunks});
        }
    });
}
const sdkRenderHostHistory = CUDA_RENDER_HOST_HISTORY;
const sdkRenderReadSubmittedMaps = sdkRenderHostHistory
    ? new NativeFunction(sdkRenderLibrary.getExportByName('x5_get_submitted_sdk_maps'), 'void', ['int64', 'pointer'])
    : null;
const sdkRenderMapHash = sdkRenderHostHistory
    ? new NativeFunction(Module.load('libcrypto.so.3').getExportByName('SHA256'),
        'pointer', ['pointer', 'ulong', 'pointer'])
    : null;
const sdkRenderHexBytes = sdkRenderHostHistory
    ? Array.from({length: 256}, (_unused, byte) => byte.toString(16).padStart(2, '0'))
    : null;
function hashSdkRenderMap(data, bytes, digest) {
    if (sdkRenderMapHash(data, bytes, digest).isNull()) throw Error('Could not hash submitted stitch map');
    return Array.from(new Uint8Array(digest.readByteArray(32)), byte => sdkRenderHexBytes[byte]).join('');
}
const sdkRenderFootprints = CUDA_RENDER_FOOTPRINTS;
if (CUDA_RENDER_FLOWSTATE) {
    new NativeFunction(sdkRenderLibrary.getExportByName('x5_use_flowstate'), 'void', [])();
    const stats = new NativeFunction(sdkRenderLibrary.getExportByName('x5_flowstate_stats'), 'void', ['pointer']);
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (reported) return;
            reported = true;
            const counts = Memory.alloc(8);
            stats(counts);
            send({record: 'flowstate', frames: counts.readU32(), changes: counts.add(4).readU32()});
        },
    });
}
if (sdkRenderFootprints) {
    const enableFootprints = new NativeFunction(sdkRenderLibrary.getExportByName('x5_use_projection_footprints'),
        'void', []);
    enableFootprints();
}
const sdkSeamLuma = CUDA_SEAM_LUMA;
const sdkSeamPair = CUDA_SEAM_PAIR;
const sdkSeamDecodeEvents = CUDA_SEAM_DECODE_EVENTS;
const sdkSeamPrefetch = CUDA_SEAM_PREFETCH;
const sdkSeamReplayPath = CUDA_SEAM_REPLAY_LIBRARY;
const sdkSeamReplayLibrary = sdkSeamReplayPath ? Module.load(sdkSeamReplayPath) : null;
const sdkSeamThunks = [];
let sdkSeamCounts;
let sdkSeamDownloadCounts;
let sdkSeamEventWaits;
let sdkFinishSeamLuma;
let sdkRenderSkippedUploads;
let sdkRenderSkippedIntermediateUploads;
let sdkRenderUploadThunk;
let sdkRenderMapThunk;
let sdkRenderIntermediateThunk;
let sdkRenderMapScope;
if (sdkRenderDecoderInputs && typeof installX5NativeDraw !== 'function') {
    const register = new NativeFunction(sdkRenderLibrary.getExportByName('x5_register_sdk_decoder_frame'),
        'void', ['uint', 'uint', 'pointer']);
    observeX5DecoderFrames((_thread, input) => register(input.names[0], input.names[1], input.frame));
}
if (CUDA_RENDER_DECODER_BYPASS) {
    // CudaNV12TextureLoader::LoadFrame has already retained its local AVFrame reference here.
    // Resume at SetUnderlyingSample and rotation handling after skipping the GL transfers.
    const entry = sdk.base.add(0x60423a4);
    const resume = sdk.base.add(0x60425f2);
    const first = Instruction.parse(entry);
    if (Process.arch !== 'x64' || first.size !== 7 || first.toString() !== 'mov rdx, qword ptr [r14 + 0x188]') {
        throw Error(`Unexpected NV12 loader entry: ${first}`);
    }
    // Keep the allocation alive after the installer returns.
    sdkRenderUploadThunk = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x10000000});
    sdkRenderSkippedUploads = Memory.alloc(4);
    sdkRenderSkippedUploads.writeU32(0);
    Memory.patchCode(sdkRenderUploadThunk, 128, code => {
        const writer = new X86Writer(code, {pc: sdkRenderUploadThunk});
        writer.putPushReg('rax');
        for (const [offset, value] of [[0x68, 2880], [0x6c, 2880], [0x74, 0x75]]) {
            writer.putMovRegRegOffsetPtr('eax', 'r14', offset);
            writer.putCmpRegI32('eax', value);
            writer.putJccShortLabel('jne', 'upload', 'no-hint');
        }
        writer.putMovRegAddress('rax', sdkRenderSkippedUploads);
        writer.putBytes([0xf0, 0xff, 0x00]); // lock inc dword ptr [rax]
        writer.putPopReg('rax');
        writer.putJmpAddress(resume);
        writer.putLabel('upload');
        writer.putPopReg('rax');
        writer.putBytes(entry.readByteArray(first.size));
        writer.putJmpAddress(entry.add(first.size));
        writer.flush();
    });
    Memory.patchCode(entry, first.size, code => {
        const writer = new X86Writer(code, {pc: entry});
        writer.putJmpAddress(sdkRenderUploadThunk);
        writer.putNop();
        writer.putNop();
        writer.flush();
    });
}
if (sdkRenderMapBypass) {
    const configure = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_sdk_map_upload'),
        'void', ['pointer', 'pointer']);
    const callback = sdkRenderLibrary.getExportByName('x5_sdk_texture_upload');
    sdkRenderMapScope = new NativeFunction(sdkRenderLibrary.getExportByName('x5_capture_sdk_map_updates'),
        'void', ['uchar']);
    const entry = sdk.base.add(0x9029ed3); // glRenderer::updateTexture's 2-D upload call
    const original = sdk.base.add(0x4ff3e30); // glTexSubImage2D
    const instruction = Instruction.parse(entry);
    if (Process.arch !== 'x64' || instruction.size !== 5 || instruction.toString() !== `call ${original}`) {
        throw Error(`Unexpected stitch-map upload call: ${instruction}`);
    }
    configure(original, sdk.base.add(0x4ff3c60)); // glGetIntegerv
    sdkRenderMapThunk = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x10000000});
    Memory.patchCode(sdkRenderMapThunk, 32, code => {
        const writer = new X86Writer(code, {pc: sdkRenderMapThunk});
        writer.putMovRegAddress('rax', callback);
        writer.putJmpReg('rax');
        writer.flush();
    });
    Memory.patchCode(entry, instruction.size, code => {
        const writer = new X86Writer(code, {pc: entry});
        writer.putCallAddress(sdkRenderMapThunk);
        writer.flush();
    });
}
if (CUDA_RENDER_INTERMEDIATE_BYPASS) {
    // The YUV420p loader has kept its frame reference and allocated textures.
    // Resume at its snapshot of the MediaSample's metadata and rotation.
    const entry = sdk.base.add(0x604b37f);
    const resume = sdk.base.add(0x604b4e7);
    const instruction = Instruction.parse(entry);
    if (Process.arch !== 'x64' || instruction.size !== 5 || instruction.toString() !== 'mov esi, 1') {
        throw Error(`Unexpected intermediate upload entry: ${instruction}`);
    }
    sdkRenderIntermediateThunk = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x10000000});
    sdkRenderSkippedIntermediateUploads = Memory.alloc(4);
    sdkRenderSkippedIntermediateUploads.writeU32(0);
    Memory.patchCode(sdkRenderIntermediateThunk, 128, code => {
        const writer = new X86Writer(code, {pc: sdkRenderIntermediateThunk});
        writer.putPushReg('rax');
        writer.putPushReg('rcx');
        writer.putMovRegRegOffsetPtr('rax', 'rbp', -0x68);
        for (const [offset, value] of [[0x68, CUDA_RENDER_WIDTH], [0x6c, CUDA_RENDER_HEIGHT], [0x74, 0]]) {
            writer.putMovRegRegOffsetPtr('ecx', 'rax', offset);
            writer.putCmpRegI32('ecx', value);
            writer.putJccShortLabel('jne', 'upload', 'no-hint');
        }
        writer.putMovRegAddress('rax', sdkRenderSkippedIntermediateUploads);
        writer.putBytes([0xf0, 0xff, 0x00]); // lock inc dword ptr [rax]
        writer.putPopReg('rcx');
        writer.putPopReg('rax');
        writer.putJmpAddress(resume);
        writer.putLabel('upload');
        writer.putPopReg('rcx');
        writer.putPopReg('rax');
        writer.putBytes(entry.readByteArray(instruction.size));
        writer.putJmpAddress(entry.add(instruction.size));
        writer.flush();
    });
    Memory.patchCode(entry, instruction.size, code => {
        const writer = new X86Writer(code, {pc: entry});
        writer.putJmpAddress(sdkRenderIntermediateThunk);
        writer.flush();
    });
}
if (sdkSeamLuma) {
    const copy = sdk.base.add(0x742b5d0);
    const remap = sdk.base.add(0x5ac7f80);
    const configure = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_seam_luma'),
        'void', ['pointer', 'pointer', 'uchar']);
    configure(copy, remap, sdkSeamLuma === 'verify' ? 1 : 0);
    sdkSeamCounts = new NativeFunction(sdkRenderLibrary.getExportByName('x5_seam_luma_counts'),
        'void', ['pointer']);
    if (sdkSeamPair) {
        const load = Instruction.parse(sdk.base.add(0x5aad441));
        if (load.toString() !== 'mov rdx, qword ptr [rbp - 0x4b0]') {
            throw Error(`Unexpected right seam map argument: ${load}`);
        }
        sdkSeamDownloadCounts = new NativeFunction(sdkRenderLibrary.getExportByName('x5_seam_download_counts'),
            'void', ['pointer']);
    }
    // Patch the luma-only copy in SetFrameToBlender and its two normalized 8-bit seam remaps.
    for (const [vma, original, exportName] of [
        [0x606ca83, copy, 'x5_register_seam_luma'],
        [0x5aad420, remap, 'x5_remap_seam_luma'],
        [0x5aad464, remap, 'x5_remap_seam_luma'],
    ]) {
        const entry = sdk.base.add(vma);
        const instruction = Instruction.parse(entry);
        if (Process.arch !== 'x64' || instruction.size !== 5 || instruction.toString() !== `call ${original}`) {
            throw Error(`Unexpected seam luma call: ${instruction}`);
        }
        const pair = sdkSeamPair && vma === 0x5aad420;
        const target = sdkSeamReplayLibrary
            ? sdkSeamReplayLibrary.getExportByName(vma === 0x606ca83 ? 'x5_replay_register' : 'x5_replay_remap')
            : sdkRenderLibrary.getExportByName(pair ? 'x5_remap_seam_luma_pair' : exportName);
        const thunk = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x10000000});
        sdkSeamThunks.push(thunk);
        Memory.patchCode(thunk, 32, code => {
            const writer = new X86Writer(code, {pc: thunk});
            // The right map is already on the stack. Pass it in the fifth argument, originally zero.
            if (pair) writer.putMovRegRegOffsetPtr('r8', 'rbp', -0x4b0);
            writer.putMovRegAddress('rax', target);
            writer.putJmpReg('rax');
            writer.flush();
        });
        Memory.patchCode(entry, instruction.size, code => {
            const writer = new X86Writer(code, {pc: entry});
            writer.putCallAddress(thunk);
            writer.flush();
        });
    }
    const finish = sdkRenderLibrary.getExportByName('x5_finish_seam_luma');
    sdkFinishSeamLuma = new NativeFunction(finish, 'void', []);
    Interceptor.attach(sdk.base.add(0x606c380), {onLeave: finish});
}
if (sdkSeamDecodeEvents || sdkRenderAsync || sdkSeamPrefetch) {
    const entry = sdk.base.add(0x7d60483);
    const instruction = Instruction.parse(entry);
    if (Process.arch !== 'x64' || instruction.size !== 6 ||
        instruction.toString() !== 'call qword ptr [rax + 0xa0]') {
        throw Error(`Unexpected NVDEC output-copy call: ${instruction}`);
    }
    const hook = sdkRenderLibrary.getExportByName('x5_decode_copy');
    const thunk = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x10000000});
    sdkSeamThunks.push(thunk);
    Memory.patchCode(thunk, 32, code => {
        const writer = new X86Writer(code, {pc: thunk});
        writer.putMovRegRegOffsetPtr('rdx', 'rax', 0xa0);
        writer.putMovRegAddress('rax', hook);
        writer.putJmpReg('rax');
        writer.flush();
    });
    Memory.patchCode(entry, instruction.size, code => {
        const writer = new X86Writer(code, {pc: entry});
        writer.putCallAddress(thunk);
        writer.putNop();
        writer.flush();
    });
    if (sdkSeamDecodeEvents) {
        new NativeFunction(sdkRenderLibrary.getExportByName('x5_use_seam_decode_events'), 'void', [])();
        sdkSeamEventWaits = new NativeFunction(sdkRenderLibrary.getExportByName('x5_seam_event_waits'), 'uint', []);
    }
}
if (sdkSeamPrefetch) {
    const configure = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_seam_prefetch'),
        'void', ['pointer', 'pointer']);
    const prefetch = new NativeFunction(sdkRenderLibrary.getExportByName('x5_prefetch_decoded_seam'),
        'void', ['pointer', 'uint']);
    const readCounts = new NativeFunction(sdkRenderLibrary.getExportByName('x5_seam_prefetch_counts'),
        'void', ['pointer']);
    const release = new NativeFunction(sdkRenderLibrary.getExportByName('x5_release_prefetched_seams'), 'void', []);
    configure(sdk.getExportByName('av_frame_clone'), sdk.getExportByName('av_frame_free'));
    if (typeof installX5NativeDecoder !== 'function') {
        const streamForDecoder = new Map();
        Interceptor.attach(sdk.getExportByName('avcodec_send_packet'), {
            onEnter(args) {
                const context = args[0], packet = args[1];
                if (packet.isNull() || context.add(0xc).readS32() !== 0 || context.add(0x18).readS32() !== 173) return;
                const key = context.toString();
                const stream = packet.add(0x24).readS32();
                // The verified X5 SDK puts video stream 1 into the first seam input.
                if (!streamForDecoder.has(key)) streamForDecoder.set(key, stream);
                else if (streamForDecoder.get(key) !== stream) streamForDecoder.set(key, -1);
            },
        });
        Interceptor.attach(sdk.getExportByName('avcodec_receive_frame'), {
            onEnter(args) {
                const stream = streamForDecoder.get(args[0].toString());
                if (stream === 0 || stream === 1) {
                    this.side = 1 - stream;
                    this.frame = args[1];
                }
            },
            onLeave(status) {
                if (this.frame && status.toInt32() === 0) prefetch(this.frame, this.side);
            },
        });
    }
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), { // FMediaFrameWriter::FinishWriting
        onLeave() {
            if (reported) return;
            reported = true;
            release();
            const counts = Memory.alloc(8);
            readCounts(counts);
            send({record: 'seam-prefetch', submitted: counts.readU32(), used: counts.add(4).readU32()});
        },
    });
}
let sdkRenderGlConfigured = false;
const sdkRenderShaderHashes = {
    35632: 'c346d49e9d500b55171402116dce74a3d917f619ab62488eb45eb8a05e6d6113',
    35633: '9012517c19e448739d660042f21764dc18dcf08bb9c0c241fc9dffea0e63382e',
};

if (typeof installX5NativeDraw !== 'function') Interceptor.attach(sdk.base.add(0x54016e0), { // UpdateMediaTextures(..., IdxTimed)
    onEnter() {
        if (sdkRenderMapScope) sdkRenderMapScope(1);
        const source = this.context.rsp.add(8);
        this.ticks = source.add(8).readDouble();
        this.timebase = source.add(16).readS64().toString();
    },
    onLeave(status) {
        if (sdkRenderMapScope) sdkRenderMapScope(0);
        if ((status.toInt32() & 255) === 0) return;
        if (this.timebase !== '60000' || !Number.isSafeInteger(this.ticks)) throw Error('Unexpected stitch time base');
        sdkRenderTime.set(this.threadId, this.ticks);
    },
});

function assertShaderHashes(program, expected) {
    const attached = Memory.alloc(32);
    const count = readInt(out => gl.GetAttachedShaders(program, 8, out, attached));
    if (count !== 2) throw Error('Unexpected stitch program shader count');
    for (let i = 0; i < count; ++i) {
        const shader = attached.add(i * 4).readU32();
        const kind = readInt(gl.GetShaderiv, shader, 0x8b4f);
        const maximum = readInt(gl.GetShaderiv, shader, 0x8b88);
        const bytes = Memory.alloc(maximum);
        const length = readInt(out => gl.GetShaderSource(shader, maximum, out, bytes));
        const hash = Checksum.compute('sha256', bytes.readByteArray(length));
        if (hash !== expected[kind]) throw Error(`Unsupported CUDA render shader ${kind} ${hash}`);
    }
}

function sdkRenderProgram(program) {
    if (!program) return false;
    if (sdkRenderPrograms.has(program)) return true;
    if (location(program, 'leftUVLookupMap') < 0 || location(program, 'leftAlphaLookupMap') < 0) return false;
    assertShaderHashes(program, sdkRenderShaderHashes);
    sdkRenderPrograms.add(program);
    return true;
}

function configureSdkRenderGl() {
    if (!sdkRenderDiscardOutput && !sdkRenderGlConfigured) {
        const functions = [gl.GetUniformLocation, gl.GetUniformiv, gl.GetUniformfv, gl.GetIntegerv,
            gl.ActiveTexture, gl.GetTexLevelParameteriv, gl.GetTexParameteriv];
        const table = Memory.alloc(functions.length * Process.pointerSize);
        functions.forEach((func, i) => table.add(i * Process.pointerSize).writePointer(func));
        sdkRenderGl(table);
        sdkRenderGlConfigured = true;
    }
}

function assertPlaneShader(program) {
    assertShaderHashes(program, {
        35632: '6c1c29217e25b3abda94e14d0b130094d420a49e177be7e09350b973340b8683',
        35633: '840e234b618ddc974a1cf9265efddf27bf6484b01ae43776bda9bcf556eb77ba',
    });
}

const sdkRenderSkipDraw = new Set();
const sdkRenderSkipRead = new Map();
const sdkRenderSkipFill = new Map();
const sdkPlanePending = new Set();
const sdkPlanePrograms = new Set();
const sdkRenderBypassCounts = {stitch: 0, plane: 0, draws: 0};
let readSdkRenderBypassCounts = () => ({...sdkRenderBypassCounts});

function skipSdkRenderDraw(scope, stage) {
    scope.stage = stage;
    sdkRenderSkipDraw.add(scope.threadId);
}

if (sdkRenderBypass && typeof installX5NativeDraw !== 'function') {
    Interceptor.attach(sdk.base.add(0x5432db0), { // PlaneRenderObject::ApplyTexParam
        onLeave() { sdkPlanePending.add(this.threadId); },
    });
    for (const [vma, parameters] of [
        [0x4ff3ac0, ['uint', 'int', 'int']],                        // glDrawArrays
        [0x4ff3a70, ['uint', 'int', 'uint', 'pointer']],           // glDrawElements
        [0x901f010, ['uint', 'int', 'int', 'int']],                 // DrawArraysInstanced
        [0x901f030, ['uint', 'int', 'uint', 'pointer', 'int']],    // DrawElementsInstanced
    ]) {
        const entry = sdk.base.add(vma);
        const original = new NativeFunction(entry, 'void', parameters);
        Interceptor.replace(entry, new NativeCallback(function (...args) {
            if (sdkRenderSkipDraw.has(this.threadId)) ++sdkRenderBypassCounts.draws;
            else original(...args);
        }, 'void', parameters));
    }
    const reader = sdk.base.add(0x6051880); // CudaTextureReader::ReadFrame2
    const readerSignature = ['pointer', 'pointer', 'pointer', 'pointer', 'pointer'];
    const readOriginal = new NativeFunction(reader, 'uchar', readerSignature);
    const fillParameters = new NativeFunction(sdk.base.add(0x603f000), 'void', ['pointer', 'pointer']);
    const fillSample = new NativeFunction(sdk.base.add(0x6050960), 'uchar', ['pointer', 'pointer', 'pointer']);
    const prepareFrame = new NativeFunction(sdkRenderLibrary.getExportByName('x5_prepare_sdk_render_frame'),
        'void', ['pointer', 'uchar']);
    for (const vma of [0x604e3d0, 0x604dd80]) { // FillCudaFrame and FillRgbaFrame
        const fill = sdk.base.add(vma);
        const fillOriginal = new NativeFunction(fill, 'uchar', ['pointer', 'pointer']);
        Interceptor.replace(fill, new NativeCallback(function (object, sharedFrame) {
            const stage = sdkRenderSkipFill.get(this.threadId);
            if (!stage) return fillOriginal(object, sharedFrame);
            prepareFrame(sharedFrame.readPointer(), stage === 'plane' ? 1 : 0);
            ++sdkRenderBypassCounts[stage];
            return 1;
        }, 'uchar', ['pointer', 'pointer']));
    }
    Interceptor.replace(reader, new NativeCallback(function (object, pass, parameters, sample, callback) {
        const stage = sdkRenderSkipRead.get(this.threadId);
        if (!stage) return readOriginal(object, pass, parameters, sample, callback);
        sdkRenderSkipRead.delete(this.threadId);
        const resolved = Memory.alloc(48);
        resolved.writeByteArray(parameters.readByteArray(48));
        fillParameters(resolved, sample);
        sdkRenderSkipFill.set(this.threadId, stage);
        try { return fillSample(object, sample, resolved); }
        finally { sdkRenderSkipFill.delete(this.threadId); }
    }, 'uchar', readerSignature));
}

if (typeof installX5NativeDraw !== 'function') Interceptor.attach(render, {
    onEnter() {
        if (!gl && !initialize()) return;
        const program = state(0x8b8d);
        if (sdkRenderBypass && sdkPlanePending.delete(this.threadId)) {
            if (!sdkPlanePrograms.has(program)) {
                assertPlaneShader(program);
                sdkPlanePrograms.add(program);
            }
            skipSdkRenderDraw(this, 'plane');
            return;
        }
        const pts = sdkRenderTime.get(this.threadId);
        if (pts === undefined) return;
        if (!sdkRenderProgram(program)) return;
        sdkRenderTime.delete(this.threadId);
        if (typeof fdsLookaheadFrame !== 'undefined' && pts === fdsLookaheadFrame * 1001) {
            skipSdkRenderDraw(this, 'stitch');
            return;
        }
        configureSdkRenderGl();
        if (!sdkRenderDiscardOutput) sdkRenderSubmit(pts, program, sdkRenderDecoderInputs ? 1 : 0);
        if (sdkRenderReadSubmittedMaps) {
            const maps = Memory.alloc(2 * Process.pointerSize);
            const digest = Memory.alloc(32);
            sdkRenderReadSubmittedMaps(pts, maps);
            const uv = hashSdkRenderMap(maps.readPointer(), 320000, digest);
            const alpha = hashSdkRenderMap(maps.add(Process.pointerSize).readPointer(), 80000, digest);
            send({record: 'stitch-history', sourcePts: pts, uv, alpha});
        }
        if (sdkRenderBypass) skipSdkRenderDraw(this, 'stitch');
    },
    onLeave() {
        if (!this.stage) return;
        sdkRenderSkipDraw.delete(this.threadId);
        sdkRenderSkipRead.set(this.threadId, this.stage);
    },
});
