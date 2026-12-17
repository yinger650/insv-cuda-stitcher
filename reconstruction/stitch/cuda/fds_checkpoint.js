// Data-only checkpoint for the two FDS workers in MediaSDK 3.1.5 Linux x86-64.
const fdsCheckpoint = FDS_CHECKPOINT_CONFIG;
const fdsCheckpointPts = new Set(fdsCheckpoint.frames.map(frame => frame * 1001));
const fdsNextCheckpointPts = fdsCheckpoint.recordNext === undefined ? undefined : fdsCheckpoint.recordNext * 1001;
if (fdsNextCheckpointPts !== undefined) fdsCheckpointPts.add(fdsNextCheckpointPts);
let fdsCheckpointRecord = fdsCheckpoint.mode === 'record';
let fdsCheckpointSource;
let fdsDeferred;
function transferCheckpoint(operation, ...objects) {
    if (fdsDeferred) fdsDeferred.push(() => operation(...objects));
    else operation(...objects);
}
const fdsArchiveWriter = fdsCheckpointRecord && fdsCheckpoint.writer ? (() => {
    const library = Module.load(fdsCheckpoint.writer);
    const native = (name, result, signature) => new NativeFunction(library.getExportByName(name), result, signature);
    const open = native('x5_fds_archive_open', 'pointer', ['pointer', 'uint', 'pointer']);
    const allocate = native('x5_fds_archive_allocate', 'pointer', ['ulong']);
    // Keep the native queue ordinal and the JS record in the same order when
    // both FDS threads submit. The native writer can drain without the JS lock.
    const submit = new NativeFunction(library.getExportByName('x5_fds_archive_submit'), 'void',
        ['pointer', 'pointer', 'pointer', 'ulong'], {scheduling: 'exclusive'});
    const close = native('x5_fds_archive_finish', 'uint', ['pointer', 'pointer']);
    const sha256 = Module.load('libcrypto.so.3').getExportByName('SHA256');
    const count = fdsCheckpoint.frames.length * 4;
    const writer = open(Memory.allocUtf8String(fdsCheckpoint.directory), count, sha256);
    const records = [];
    return {
        allocate,
        write(entry, sourcePts) {
            submit(writer, Memory.allocUtf8String(entry.file), entry.host, entry.size);
            records.push({record: 'fds-checkpoint', sourcePts, file: entry.file, bytes: entry.size});
        },
        finish() {
            const hashes = Memory.alloc(count * 32);
            const peak = close(writer, hashes);
            const digits = Array.from({length: 256}, (_unused, byte) => byte.toString(16).padStart(2, '0'));
            records.forEach((record, index) => {
                const sha256 = Array.from(new Uint8Array(hashes.add(32 * index).readByteArray(32)),
                    byte => digits[byte]).join('');
                send({...record, sha256});
            });
            send({record: 'fds-archive-writer', files: records.length, peak});
        },
    };
})() : null;

if (!fdsCheckpoint.replaySeamLuma) {
    Interceptor.attach(sdk.base.add(0x6071c60), { // StitcherImpl::Process
        onEnter() {
            const time = this.context.rsp.add(8);
            const source = time.add(8).readDouble();
            const defer = fdsCheckpoint.afterFrame !== undefined && source === fdsCheckpoint.afterFrame * 1001;
            const pts = defer ? source + 1001 : source;
            if (!fdsCheckpointPts.has(pts)) return;
            if (fdsCheckpointSource !== undefined || time.add(16).readS64().toString() !== '60000') {
                throw Error('Unexpected checkpoint source timing');
            }
            fdsCheckpointSource = pts;
            fdsCheckpointRecord = fdsCheckpoint.mode === 'record' || pts === fdsNextCheckpointPts;
            if (defer) {
                if (!fdsCheckpointRecord || !fdsCheckpoint.motion) throw Error('Expected a relay snapshot');
                fdsDeferred = [];
            }
            this.marked = true;
        },
        onLeave() {
            if (!this.marked) return;
            try {
                // Process joins both FDS workers. Read the persistent objects
                // here, before another frame can overwrite their contents.
                if (fdsDeferred) {
                    if (fdsDeferred.length !== 4) throw Error('Incomplete post-frame FDS state');
                    for (const save of fdsDeferred) save();
                }
            } finally {
                fdsDeferred = undefined;
                fdsCheckpointSource = undefined;
            }
        },
    });
}

if (fdsCheckpoint.bootstrap) {
    // Allocate the SDK's history on the current GOP's first decoded frame.
    // These two calls stay inside Process and produce no additional output frame.
    const setFrame = sdk.base.add(0x606c380); // StitcherImpl::SetFrameToBlender
    const signature = ['pointer', 'pointer', 'uchar', 'pointer'];
    const original = new NativeFunction(setFrame, 'uchar', signature);
    const waitForManifest = fdsCheckpoint.waitManifest ? (() => {
        const libc = Process.getModuleByName('libc.so.6');
        const access = new SystemFunction(libc.getExportByName('access'), 'int', ['pointer', 'int']);
        const usleep = new NativeFunction(libc.getExportByName('usleep'), 'int', ['uint']);
        const manifestPath = Memory.allocUtf8String(fdsCheckpoint.waitManifest);
        return pts => {
            const started = Date.now();
            for (;;) {
                const result = access(manifestPath, 0);
                if (result.value === 0) break;
                if (result.errno !== 2) throw Error(`Accessing FDS manifest failed with errno ${result.errno}`);
                usleep(10000);
            }
            const archive = JSON.parse(File.readAllText(fdsCheckpoint.waitManifest));
            if (!fdsCheckpoint.versions.includes(archive.version) ||
                archive.frames.length !== 1 ||
                archive.frames[0] * 1001 !== pts || Object.keys(archive.files).length !== 4) {
                throw Error(`Invalid FDS relay manifest for source PTS ${pts}`);
            }
            fdsCheckpoint.files = archive.files;
            fdsCheckpoint.compact = archive.version >= fdsCheckpoint.compactVersion;
            fdsCheckpoint.gopState = archive.version === fdsCheckpoint.gopVersion;
            if (fdsCheckpoint.gopState && (pts <= 0 || pts % 120120 !== 0))
                throw Error('Invalid compact X5 GOP time');
            send({record: 'fds-checkpoint-wait', sourcePts: pts, milliseconds: Date.now() - started,
                  compact: fdsCheckpoint.compact});
        };
    })() : null;
    function setFrameAndFinishSeam(stitcher, input, twoLenses, timer) {
        const status = original(stitcher, input, twoLenses, timer);
        // Calls through the replacement's original trampoline bypass its
        // regular onLeave listener. Reset the CUDA sampler after each pass.
        if (typeof sdkFinishSeamLuma === 'function') sdkFinishSeamLuma();
        return status;
    }
    let initialized = false;
    Interceptor.replace(setFrame, new NativeCallback((stitcher, input, twoLenses, timer) => {
        if (fdsCheckpointSource !== undefined && !fdsCheckpointRecord && !initialized) {
            const pts = fdsCheckpointSource;
            fdsCheckpointSource = undefined;
            try {
                for (let pass = 0; pass < 2; ++pass) {
                    if (!setFrameAndFinishSeam(stitcher, input, twoLenses, timer)) {
                        throw Error('FDS bootstrap pass rejected the first frame');
                    }
                }
            } finally { fdsCheckpointSource = pts; }
            if (waitForManifest) waitForManifest(pts);
            initialized = true;
            send({record: 'fds-checkpoint-bootstrap', sourcePts: pts, passes: 2});
        }
        return setFrameAndFinishSeam(stitcher, input, twoLenses, timer);
    }, 'uchar', signature));
}

// Both side snapshots are needed before Calc to regenerate the initial flow.
// Keep those verified buffers for the two later pyramid restores.
const fdsPendingSides = new Map();
function checkpointBytes(role, size) {
    const file = `fds-${fdsCheckpointSource}-${role}.bin`;
    if (!fdsCheckpointRecord && fdsPendingSides.has(file)) {
        const entry = fdsPendingSides.get(file);
        fdsPendingSides.delete(file);
        return entry;
    }
    const host = fdsArchiveWriter && fdsCheckpointRecord ? fdsArchiveWriter.allocate(size) : Memory.alloc(size);
    if (!fdsCheckpointRecord) {
        const expected = fdsCheckpoint.files[file];
        const bytes = File.readAllBytes(`${fdsCheckpoint.restoreDirectory || fdsCheckpoint.directory}/${file}`);
        if (!expected || expected.bytes !== size || size !== bytes.byteLength ||
            Checksum.compute('sha256', bytes) !== expected.sha256) {
            throw Error(`Invalid FDS checkpoint file ${file}`);
        }
        host.writeByteArray(bytes);
    }
    return {host, size, file};
}

function finishCheckpoint(entry) {
    if (fdsArchiveWriter && fdsCheckpointRecord) {
        fdsArchiveWriter.write(entry, fdsCheckpointSource);
    } else if (fdsCheckpointRecord) {
        const bytes = entry.host.readByteArray(entry.size);
        const directory = fdsCheckpoint.recordDirectory || fdsCheckpoint.directory;
        const stream = new File(`${directory}/${entry.file}`, 'wb');
        try { stream.write(bytes); }
        finally { stream.close(); }
        send({record: 'fds-checkpoint', sourcePts: fdsCheckpointSource, file: entry.file,
            bytes: entry.size, sha256: Checksum.compute('sha256', bytes)});
    } else {
        send({record: 'fds-checkpoint-restored', sourcePts: fdsCheckpointSource, file: entry.file});
    }
}

Interceptor.attach(sdk.base.add(0x62502a0), { // OpticalFlow::calcWithMotionCuda(cv::Mat&, ...)
    onEnter(args) {
        if (fdsCheckpointSource === undefined) return;
        transferCheckpoint(transferInitialFlow, [args[3], args[4]]);
    },
});
function transferInitialFlow(matrices) {
    const row = 60 * 8, height = 1080, planeSize = row * height;
    // A relay can restore a compact state and then record a normal v2 checkpoint.
    const compact = fdsCheckpoint.compact && (!fdsCheckpointRecord || fdsCheckpoint.mode === 'record');
    const entry = checkpointBytes('initial-flow', compact ? 20 * row : 2 * planeSize);
    let dense = entry.host;
    if (compact && !fdsCheckpointRecord) {
        const pyramids = [-10, 10].map(scale => {
            const snapshot = checkpointBytes(scale, fdsCheckpoint.gopState ? fdsGopBytes : fdsSideBytes);
            if (snapshot.host.add(4).readFloat() !== scale)
                throw Error('Unexpected FDS pyramid order for initial flow');
            fdsPendingSides.set(snapshot.file, snapshot);
            return snapshot.host.add(8);
        });
        const expand = new NativeFunction(sdkMedianLibrary.getExportByName('x5_expand_checkpoint_flow'),
            'void', ['pointer', 'pointer', 'pointer', 'pointer']);
        dense = Memory.alloc(2 * planeSize);
        expand(pyramids[0], pyramids[1], entry.host, dense);
        send({record: 'fds-expanded-flow', sourcePts: fdsCheckpointSource,
              sha256: Checksum.compute('sha256', dense.readByteArray(2 * planeSize))});
    }
    for (let plane = 0; plane < 2; ++plane) {
        const mat = matrices[plane];
        const data = mat.add(16).readPointer(), pitch = mat.add(72).readPointer().readU64().toNumber();
        if ((mat.readU32() & 4095) !== 13 || mat.add(8).readS32() !== height ||
            mat.add(12).readS32() !== 60 || data.isNull() || pitch < row) {
            throw Error('Unexpected checkpoint initial flow matrix');
        }
        if (compact && fdsCheckpointRecord) {
            const bands = entry.host.add(plane * 10 * row);
            for (let j = 0; j < 10; ++j) {
                const y = j < 5 ? 51 + j : 1022 + j - 5;
                Memory.copy(bands.add(j * row), data.add(y * pitch), row);
            }
            continue;
        }
        const packedPlane = dense.add(plane * planeSize);
        if (pitch === row) {
            if (fdsCheckpointRecord) Memory.copy(packedPlane, data, planeSize);
            else Memory.copy(data, packedPlane, planeSize);
            continue;
        }
        for (let y = 0; y < height; ++y) {
            const packed = packedPlane.add(y * row);
            const pixels = data.add(y * pitch);
            if (fdsCheckpointRecord) Memory.copy(packed, pixels, row);
            else Memory.copy(pixels, packed, row);
        }
    }
    finishCheckpoint(entry);
}

const fdsCheckpointCuda = Process.enumerateModules().find(module => module.name.startsWith('libcuda.so.'));
const fdsCudaCall = (name, args) => new NativeFunction(fdsCheckpointCuda.getExportByName(name), 'int', args);
const fdsCudaOwner = fdsCudaCall('cuPointerGetAttribute', ['pointer', 'int', 'pointer']);
const fdsCudaEnter = fdsCudaCall('cuCtxPushCurrent_v2', ['pointer']);
const fdsCudaLeave = fdsCudaCall('cuCtxPopCurrent_v2', ['pointer']);
const fdsCudaCopy = fdsCudaCall('cuMemcpy2D_v2', ['pointer']);
const fdsMedianCheckpoint = new NativeFunction(sdkMedianLibrary.getExportByName('x5_sdk_median_checkpoint'),
    'void', ['pointer', 'pointer', 'ulong', 'uchar']);
const fdsCheckCuda = (status, action) => { if (status) throw Error(`${action} failed (CUDA ${status})`); };

// The first three pyramids store float2 flows. The last stores previous luma.
const fdsPyramidOffsets = [0xc70, 0xce8, 0xd00, 0xe10];
const fdsLevels = [[30, 540], [15, 270]];
const fdsMedianBytes = 8 * 178 * 8;
const fdsWorkingBufferBytes = 14400;
const fdsSideBytes = 8 + fdsWorkingBufferBytes + fdsMedianBytes + fdsLevels.reduce(
    (sum, [width, height]) => sum + width * height * 25, 0);
// At a cold X5 GOP start retain c70 level 1, both d00 levels and the
// temporal median. Other working planes are initialized to zero on restore.
const fdsGopBytes = 8 + 2 * 30 * 540 * 8 + 15 * 270 * 8 + fdsMedianBytes;
let fdsZeroPlane;

function checkpointPlane(device, pitch, host, row, height, context) {
    const owner = Memory.alloc(Process.pointerSize);
    fdsCheckCuda(fdsCudaOwner(owner, 1, device), 'Query FDS buffer context');
    if (pitch < row || !owner.readPointer().equals(context)) throw Error('Invalid FDS checkpoint buffer layout');
    const copy = Memory.alloc(128); // CUDA_MEMCPY2D on Linux x86-64
    copy.writeByteArray(new Uint8Array(128).buffer);
    copy.add(16).writeU32(fdsCheckpointRecord ? 2 : 1);
    copy.add(24).writePointer(fdsCheckpointRecord ? ptr(0) : host);
    copy.add(32).writePointer(fdsCheckpointRecord ? device : ptr(0));
    copy.add(48).writeU64(fdsCheckpointRecord ? pitch : row);
    copy.add(72).writeU32(fdsCheckpointRecord ? 1 : 2);
    copy.add(80).writePointer(fdsCheckpointRecord ? host : ptr(0));
    copy.add(88).writePointer(fdsCheckpointRecord ? ptr(0) : device);
    copy.add(104).writeU64(fdsCheckpointRecord ? row : pitch);
    copy.add(112).writeU64(row);
    copy.add(120).writeU64(height);
    fdsCheckCuda(fdsCudaCopy(copy), 'Transfer FDS checkpoint plane');
}

if (fdsCheckpoint.motion) {
    Interceptor.attach(sdk.base.add(0x6245c10), { // CalcMotion
        onEnter(args) {
            if (fdsCheckpointSource === undefined) return;
            // shared_ptr wrappers are temporary, the underlying planes belong to the stitcher.
            transferCheckpoint(transferMotion, [args[3], args[4], args[5]].map(shared => shared.readPointer()));
        },
    });
    function transferMotion(planes) {
        const row = 60, height = 1080, bytes = row * height;
        const entry = checkpointBytes('motion', 3 * bytes);
        if (planes.some(plane => plane.isNull() || plane.add(8).readU32() !== row ||
            plane.add(12).readU32() !== height || plane.add(16).readU32() !== row)) {
            throw Error('Unexpected previous-frame or motion-mask checkpoint buffer');
        }
        const pushed = Memory.alloc(Process.pointerSize);
        fdsCheckCuda(fdsCudaOwner(pushed, 1, planes[0].readPointer()), 'Query motion buffer context');
        const context = pushed.readPointer();
        fdsCheckCuda(fdsCudaEnter(context), 'Activate motion checkpoint context');
        try {
            planes.forEach((plane, index) => checkpointPlane(plane.readPointer(),
                plane.add(24).readU64().toNumber(), entry.host.add(index * bytes), row, height, context));
        } finally { fdsCheckCuda(fdsCudaLeave(pushed), 'Restore motion context'); }
        finishCheckpoint(entry);
    }
}

Interceptor.attach(sdk.base.add(0x6ab7950), { // FDSFlowCuda::Calc
    onEnter(args) {
        if (fdsCheckpointSource === undefined) return;
        transferCheckpoint(transferSide, args[1]);
    },
});
function transferSide(fds) {
    const filter = fds.add(0x1d0).readPointer(), work = fds.add(0xd48).readPointer();
    if (filter.isNull() || work.isNull() || work.add(8).readU32() !== fdsWorkingBufferBytes ||
        fds.add(0x4c).readS32() !== 8 || fds.add(0x50).readS32() !== 178) {
        throw Error('Unexpected FDS checkpoint geometry or uninitialized worker');
    }
    const scale = filter.add(0xf8).readFloat();
    if (scale !== 10 && scale !== -10) throw Error('Unexpected FDS median scale');
    const gop = fdsCheckpoint.gopState && (!fdsCheckpointRecord || fdsCheckpoint.mode === 'record');
    const entry = checkpointBytes(scale, gop ? fdsGopBytes : fdsSideBytes);
    if (gop && !fdsCheckpointRecord && !fdsZeroPlane) fdsZeroPlane = Memory.alloc(30 * 540 * 8);
    if (fdsCheckpointRecord) {
        entry.host.writeU32(fds.add(0xc8).readU32());
        entry.host.add(4).writeFloat(scale);
    } else if (entry.host.add(4).readFloat() !== scale) {
        throw Error('FDS checkpoint was recorded for a different worker');
    }
    const device = work.readPointer(), pushed = Memory.alloc(Process.pointerSize);
    fdsCheckCuda(fdsCudaOwner(pushed, 1, device), 'Query FDS work buffer context');
    const context = pushed.readPointer();
    fdsCheckCuda(fdsCudaEnter(context), 'Activate FDS checkpoint context');
    let offset = 8;
    try {
        for (const pyramid of fdsPyramidOffsets) {
            const begin = fds.add(pyramid).readPointer(), end = fds.add(pyramid + 8).readPointer();
            if (begin.isNull() || !end.equals(begin.add(48))) throw Error('Incomplete FDS checkpoint pyramid');
            for (let level = 0; level < fdsLevels.length; ++level) {
                const [width, height] = fdsLevels[level];
                const row = width * (pyramid === 0xe10 ? 1 : 8);
                const buffer = begin.add(16 * (level + 1)).readPointer();
                if (buffer.isNull() || buffer.add(8).readU32() !== width ||
                    buffer.add(12).readU32() !== height || buffer.add(16).readU32() !== row) {
                    throw Error('Unexpected FDS checkpoint pyramid buffer');
                }
                const pitch = buffer.add(24).readU64().toNumber();
                if (!gop || pyramid === 0xd00 || (pyramid === 0xc70 && level === 0)) {
                    checkpointPlane(buffer.readPointer(), pitch, entry.host.add(offset), row, height, context);
                    offset += row * height;
                } else if (!fdsCheckpointRecord) {
                    checkpointPlane(buffer.readPointer(), pitch, fdsZeroPlane, row, height, context);
                }
            }
        }
        if (!gop || !fdsCheckpointRecord) {
            checkpointPlane(device, fdsWorkingBufferBytes, gop ? fdsZeroPlane : entry.host.add(offset),
                            fdsWorkingBufferBytes, 1, context);
        }
        if (!gop) offset += fdsWorkingBufferBytes;
        if (offset + fdsMedianBytes !== entry.size) throw Error('Unexpected checkpoint buffer length');
        fdsMedianCheckpoint(fds, entry.host.add(offset), fdsMedianBytes, fdsCheckpointRecord ? 0 : 1);
    } finally { fdsCheckCuda(fdsCudaLeave(pushed), 'Restore FDS worker context'); }
    if (!fdsCheckpointRecord) fds.add(0xc8).writeU32(entry.host.readU32());
    finishCheckpoint(entry);
}
