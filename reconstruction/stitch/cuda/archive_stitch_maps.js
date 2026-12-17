// MediaSDK 3.1.5 Linux x86-64, fixed 200x100 X5 stitch map layout.
const archiveMode = MAP_ARCHIVE_MODE;
const archiveEntries = MAP_ARCHIVE_INDEX;
const archiveFile = new File(MAP_ARCHIVE_PATH, archiveMode === 'record' ? 'wb' : 'rb');
const archivePlanes = [
    {type: 13, bytes: 160000},
    {type: 13, bytes: 160000},
    {type: 5, bytes: 80000},
];
const archiveRotation = 400000;
const archiveFrameBytes = archiveRotation + 20;
const archiveStaging = Memory.alloc(archiveFrameBytes);
const archiveSourcePTS = new Map();
const makeArchiveMat = new NativeFunction(sdk.base.add(0x4ff19e0), 'void', ['pointer', 'int', 'int', 'int']);
const initArchiveBlender = new NativeFunction(sdk.base.add(0x60680b0), 'uchar', ['pointer', 'pointer']);
const archiveMapRoutine = sdk.base.add(0x60711a0);
let archivedFrames = 0;

Interceptor.attach(sdk.base.add(0x6071c60), { // StitcherImpl::Process(..., IdxTimed, ...)
    onEnter() {
        const time = this.context.rsp.add(8);
        const pts = time.add(8).readDouble();
        if (time.add(16).readS64().toString() !== '60000' || !Number.isSafeInteger(pts)) {
            throw Error('Unexpected archived stitch time');
        }
        archiveSourcePTS.set(this.threadId, pts);
    },
    onLeave() { archiveSourcePTS.delete(this.threadId); },
});

function archiveMatData(mat, plane) {
    const type = mat.readU32() & 4095;
    const step = mat.add(72).readPointer().readU64().toNumber();
    const data = mat.add(16).readPointer();
    if (type !== plane.type || mat.add(4).readS32() !== 2 ||
        mat.add(8).readS32() !== 100 || mat.add(12).readS32() !== 200 ||
        step !== plane.bytes / 100 || data.isNull()) {
        throw Error('Unexpected archived stitch map layout');
    }
    return data;
}

function closeArchiveAfterFrame() {
    if (++archivedFrames === sourceFrameCount) archiveFile.close();
}

if (archiveMode === 'record') {
    Interceptor.attach(archiveMapRoutine, {
        onEnter(args) {
            this.pts = archiveSourcePTS.get(this.threadId);
            this.matrices = [args[2], args[3], args[4]];
            this.rotation = args[5];
        },
        onLeave(status) {
            if (!(status.toInt32() & 255)) return;
            if (this.pts !== (firstSourceFrame + archivedFrames) * 1001 || archivedFrames >= sourceFrameCount) {
                throw Error('Nonconsecutive archived source PTS');
            }
            let offset = 0;
            archivePlanes.forEach((plane, index) => {
                Memory.copy(archiveStaging.add(offset), archiveMatData(this.matrices[index], plane), plane.bytes);
                offset += plane.bytes;
            });
            const rotation = archiveStaging.add(archiveRotation);
            rotation.writeByteArray(new Uint8Array(20).buffer);
            if (this.rotation.add(16).readU8()) Memory.copy(rotation, this.rotation, 17);
            const bytes = archiveStaging.readByteArray(archiveFrameBytes);
            archiveFile.write(bytes);
            send({record: 'map-archive', sourcePts: this.pts, offset: archivedFrames * archiveFrameBytes,
                  sha256: Checksum.compute('sha256', bytes)});
            closeArchiveAfterFrame();
        },
    });
} else {
    Interceptor.attach(sdk.base.add(0x606c380), { // SetFrameToBlender
        onEnter() { send({record: 'unexpected-temporal-stitch'}); },
    });
    Interceptor.replace(archiveMapRoutine, new NativeCallback(function (stitcher, input, left, right, alpha, rotation) {
        const pts = archiveSourcePTS.get(this.threadId);
        const entry = archiveEntries[pts];
        if (!entry || pts !== (firstSourceFrame + archivedFrames) * 1001 || !initArchiveBlender(stitcher, input)) {
            throw Error(`Cannot restore archived stitch maps for source PTS ${pts}`);
        }
        archiveFile.seek(entry.offset, File.SEEK_SET);
        const bytes = archiveFile.readBytes(archiveFrameBytes);
        if (bytes.byteLength !== archiveFrameBytes || Checksum.compute('sha256', bytes) !== entry.sha256) {
            throw Error(`Invalid archived stitch maps for source PTS ${pts}`);
        }
        archiveStaging.writeByteArray(bytes);
        const matrices = [left, right, alpha];
        let offset = 0;
        archivePlanes.forEach((plane, index) => {
            makeArchiveMat(matrices[index], 100, 200, plane.type);
            Memory.copy(archiveMatData(matrices[index], plane), archiveStaging.add(offset), plane.bytes);
            offset += plane.bytes;
        });
        Memory.copy(rotation, archiveStaging.add(archiveRotation), 17);
        send({record: 'map-replay', sourcePts: pts});
        closeArchiveAfterFrame();
        return 1;
    }, 'uchar', ['pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer']));
}
