// Upload ordered, packed NV12 from the CUDA workers into the original SDK encoder.
const replayEncoderParts = NV12_REPLAY_PARTS;
const replayEncoderFrameCount = replayEncoderParts.reduce((sum, part) => sum + part.count, 0);

function makeNv12IpcReader(path) {
    const library = Module.load(path);
    const open = new NativeFunction(library.getExportByName('x5_nv12_ipc_open_receiver'), 'pointer',
        ['pointer', 'uint', 'pointer']);
    const receive = new NativeFunction(library.getExportByName('x5_nv12_ipc_receive'), 'void',
        ['pointer', 'uint', 'pointer', 'uchar']);
    const close = new NativeFunction(library.getExportByName('x5_nv12_ipc_close_receiver'), 'void', ['pointer']);
    let handle, active;
    let part = 0;
    return (frame, ordinal) => {
        if (!handle) {
            active = replayEncoderParts[part++];
            if (!active || active.first !== ordinal || !active.pipe) {
                throw Error(`Unexpected CUDA IPC shard for NV12 frame ${ordinal}`);
            }
            handle = open(Memory.allocUtf8String(active.path), active.count, frame);
        }
        const tail = ordinal === replayEncoderFrameCount;
        receive(handle, tail ? active.count - 1 : ordinal - active.first, frame, tail ? 1 : 0);
        if (tail || (part < replayEncoderParts.length && ordinal === active.first + active.count - 1)) {
            close(handle);
            handle = null;
        }
    };
}

function makeSharedNv12IpcReader(path) {
    const library = Module.load(path);
    const fn = (name, result, types) => new NativeFunction(library.getExportByName(name), result, types);
    const tuning = typeof NV12_REPLAY_IPC_TUNING === 'undefined' ? null : NV12_REPLAY_IPC_TUNING;
    const ahead = tuning ? tuning.ahead : 0;
    const create = tuning
        ? fn('x5_nv12_ipc_open_prefetched_receiver', 'pointer', ['pointer', 'pointer', 'pointer', 'uint', 'uint'])
        : fn('x5_nv12_ipc_open_shared_receiver', 'pointer', ['pointer', 'pointer', 'pointer']);
    const prepare = ahead ? fn('x5_nv12_ipc_prepare_shared_part', 'void', ['pointer', 'pointer', 'uint']) : null;
    const queuedFrames = ahead ? fn('x5_nv12_ipc_queued_shared_frames', 'uint', ['pointer']) : null;
    const start = fn('x5_nv12_ipc_start_shared_part', 'void', ['pointer', 'pointer', 'uint']);
    const receive = fn('x5_nv12_ipc_receive_shared', 'void', ['pointer', 'uint', 'pointer', 'uchar']);
    const finish = fn('x5_nv12_ipc_finish_shared_part', 'void', ['pointer']);
    const close = fn('x5_nv12_ipc_close_shared_receiver', 'void', ['pointer']);
    const avBufferCreate = sdk.getExportByName('av_buffer_create');
    const avBufferUnref = sdk.getExportByName('av_buffer_unref');
    const ref = new NativeFunction(sdk.getExportByName('av_buffer_ref'), 'pointer', ['pointer']);
    const unref = new NativeFunction(avBufferUnref, 'void', ['pointer']);
    let handle, pool, active;
    let part = 0;
    let prepared = 0;
    let attached = 0;
    const prebuffered = [];
    return {
        submit(frame, ordinal) {
            if (!handle) {
                const frames = frame.add(0x188).readPointer();
                if (frames.isNull()) throw Error('Shared CUDA IPC needs the SDK CUDA frame pool');
                pool = Memory.alloc(Process.pointerSize);
                pool.writePointer(ref(frames));
                if (pool.readPointer().isNull()) throw Error('Could not retain the SDK CUDA frame pool');
                handle = tuning ? create(frame, avBufferCreate, avBufferUnref, ahead, tuning.slots)
                    : create(frame, avBufferCreate, avBufferUnref);
            }
            if (!active) {
                active = replayEncoderParts[part++];
                if (!active || active.first !== ordinal || !active.pipe) {
                    throw Error(`Unexpected shared CUDA IPC shard for NV12 frame ${ordinal}`);
                }
                if (prepare) {
                    while (prepared < Math.min(part + ahead, replayEncoderParts.length)) {
                        const next = replayEncoderParts[prepared++];
                        prepare(handle, Memory.allocUtf8String(next.path), next.count);
                    }
                }
                start(handle, Memory.allocUtf8String(active.path), active.count);
                if (queuedFrames) prebuffered.push(queuedFrames(handle));
            }
            const tail = ordinal === replayEncoderFrameCount;
            receive(handle, tail ? active.count - 1 : ordinal - active.first, frame, tail ? 1 : 0);
            ++attached;
            if (tail || (part < replayEncoderParts.length && ordinal === active.first + active.count - 1)) {
                finish(handle);
                active = null;
            }
        },
        dispose() {
            if (!handle || active) throw Error('Invalid shared CUDA IPC teardown');
            close(handle);
            unref(pool);
            send({record: 'nv12-ipc-direct', attached, parts: part, ...(ahead ? {prebuffered} : {})});
        },
    };
}

function openEncoderUpload(library, template, depth) {
    const fn = (name, result, types) => new NativeFunction(library.getExportByName(name), result, types);
    const open = fn('x5_nv12_upload_open', 'pointer', ['pointer', 'pointer', 'pointer', 'uint', 'uint']);
    const schedule = fn('x5_nv12_upload_schedule', 'void', ['pointer', 'pointer', 'uint']);
    const wait = fn('x5_nv12_upload_wait', 'void', ['pointer', 'uint']);
    const close = fn('x5_nv12_upload_close', 'void', ['pointer']);
    const parts = replayEncoderParts.length;
    const paths = Memory.alloc(parts * Process.pointerSize), lengths = Memory.alloc(parts * 4);
    const strings = replayEncoderParts.map(entry => Memory.allocUtf8String(entry.path));
    replayEncoderParts.forEach((entry, index) => {
        paths.add(index * Process.pointerSize).writePointer(strings[index]);
        lengths.add(index * 4).writeU32(entry.count);
    });
    const handle = open(template, paths, lengths, parts, depth);
    return {
        schedule: (frame, ordinal) => schedule(handle, frame, ordinal),
        wait: ordinal => wait(handle, ordinal),
        close: () => close(handle),
    };
}

const sharedNv12Ipc = typeof NV12_REPLAY_IPC_DIRECT === 'undefined'
    ? null : makeSharedNv12IpcReader(NV12_REPLAY_IPC_LIBRARY);
const replayEncoderNv12 = (() => {
    const ipc = sharedNv12Ipc ? sharedNv12Ipc.submit
        : typeof NV12_REPLAY_IPC_LIBRARY === 'undefined' ? null : makeNv12IpcReader(NV12_REPLAY_IPC_LIBRARY);
    const libc = Process.getModuleByName('libc.so.6');
    const open = new NativeFunction(libc.getExportByName('fopen'), 'pointer', ['pointer', 'pointer']);
    const read = new NativeFunction(libc.getExportByName('fread'), 'ulong',
        ['pointer', 'ulong', 'ulong', 'pointer']);
    const seek = new NativeFunction(libc.getExportByName('fseeko'), 'int', ['pointer', 'int64', 'int']);
    const close = new NativeFunction(libc.getExportByName('fclose'), 'int', ['pointer']);
    const getByte = new NativeFunction(libc.getExportByName('fgetc'), 'int', ['pointer']);
    const readError = new NativeFunction(libc.getExportByName('ferror'), 'int', ['pointer']);
    const alloc = new NativeFunction(sdk.getExportByName('av_frame_alloc'), 'pointer', []);
    const buffer = new NativeFunction(sdk.getExportByName('av_frame_get_buffer'), 'int', ['pointer', 'int']);
    const transfer = new NativeFunction(sdk.getExportByName('av_hwframe_transfer_data'), 'int',
        ['pointer', 'pointer', 'int']);
    const getFormat = new NativeFunction(sdk.getExportByName('av_get_pix_fmt'), 'int', ['pointer']);
    let host;
    let file;
    let part = 0;
    let remaining = 0;
    let submitted = 0;

    return (frame, ordinal, pts, format, width, height) => {
        if (ordinal !== submitted || ordinal > replayEncoderFrameCount || Number(pts) !== ordinal * 1001 ||
            format !== 'cuda' || width !== 1920 || height !== 960) {
            throw Error(`Unexpected continuous encoder frame at ordinal ${ordinal} PTS ${pts}`);
        }
        if (ipc) {
            ipc(frame, ordinal);
            ++submitted;
            return;
        }
        if (!host) {
            host = alloc();
            if (host.isNull()) throw Error('Could not allocate NV12 host frame');
            host.add(0x68).writeS32(width);
            host.add(0x6c).writeS32(height);
            host.add(0x74).writeS32(getFormat(Memory.allocUtf8String('nv12')));
            if (buffer(host, 32) < 0 || host.add(0x40).readS32() !== width ||
                host.add(0x44).readS32() !== width) {
                throw Error('Expected tightly packed NV12 upload planes');
            }
        }
        if (ordinal < replayEncoderFrameCount) {
            if (!remaining) {
                const entry = replayEncoderParts[part++];
                if (entry.first !== ordinal) throw Error('NV12 replay parts are out of order');
                file = open(Memory.allocUtf8String(entry.path), Memory.allocUtf8String('rb'));
                if (file.isNull()) throw Error(`Could not open NV12 part ${entry.path}`);
                if (entry.offset && seek(file, entry.offset, 0) !== 0) {
                    throw Error(`Could not seek to the first NV12 frame in ${entry.path}`);
                }
                remaining = entry.count;
            }
            for (const [plane, bytes] of [[0, width * height], [1, width * height / 2]]) {
                if (read(host.add(plane * Process.pointerSize).readPointer(), 1, bytes, file).toNumber() !== bytes) {
                    throw Error(`Incomplete NV12 replay frame ${ordinal}`);
                }
            }
            if (!--remaining) {
                if (replayEncoderParts[part - 1].pipe && (getByte(file) !== -1 || readError(file))) {
                    throw Error(`Unexpected data after the last frame in NV12 pipe ${part}`);
                }
                if (close(file)) throw Error('Could not close packed NV12 part');
            }
        }
        // The SDK adds one final frame at the next PTS. Reuse the last source pixels.
        const status = transfer(frame, host, 0);
        if (status < 0) throw Error(`NV12 archive upload failed (${status}) at frame ${ordinal}`);
        ++submitted;
    };
})();
