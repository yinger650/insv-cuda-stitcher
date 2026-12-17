// Bound the original video exporter without changing the INSV or its metadata.
const firstSourceFrame = FIRST_SOURCE_FRAME;
const sourceFrameCount = SOURCE_FRAME_COUNT;
const fileClip = sdk.base.add(0x528ca90);
const exportClipCaller = sdk.base.add(0x504236f);
const fileClipAbi = ['pointer', 'pointer', 'double', 'double', 'double', 'double', 'pointer', 'double', 'long'];
const constructFileClip = new NativeFunction(fileClip, 'void', fileClipAbi);
Interceptor.replace(fileClip, new NativeCallback(function (object, files, start, end, duration, fps, scales, rate, flags) {
    if (this.returnAddress.equals(exportClipCaller)) {
        if (start !== 0 || end !== duration || Math.abs(fps - 60000 / 1001) > 1e-8) {
            throw Error('Unexpected original video clip');
        }
        start = firstSourceFrame * 1001 / 60;
        const clipFrames = sourceFrameCount + (typeof fdsLookaheadFrame === 'undefined' ? 0 : 1);
        end = (firstSourceFrame + clipFrames - 1) * 1001 / 60;
        send({record: 'history-cut', start, end});
    }
    constructFileClip(object, files, start, end, duration, fps, scales, rate, flags);
}, 'void', fileClipAbi));

const historySources = new Map();
Interceptor.attach(sdk.base.add(0x54016e0), { // UpdateMediaTextures(..., IdxTimed)
    onEnter() {
        const source = this.context.rsp.add(8);
        this.pts = source.add(8).readDouble();
        this.timebase = source.add(16).readS64().toString();
    },
    onLeave(status) {
        if (!(status.toInt32() & 255)) return;
        if (this.timebase !== '60000' || !Number.isSafeInteger(this.pts)) throw Error('Unexpected source PTS');
        historySources.set(this.threadId, this.pts);
    },
});

const historyMaps = [
    {name: 'leftUVLookupMap', format: 0x1908, internal: 0x8814, data: Memory.alloc(320000), bytes: 320000},
    {name: 'leftAlphaLookupMap', format: 0x1903, internal: 0x822e, data: Memory.alloc(80000), bytes: 80000},
];
const historyPrograms = new Map();
Interceptor.attach(render, {
    onEnter() {
        const pts = historySources.get(this.threadId);
        if (pts === undefined || (!gl && !initialize())) return;
        const program = state(0x8b8d);
        if (!program) return;
        let locations = historyPrograms.get(program);
        if (!locations) {
            locations = historyMaps.map(map => location(program, map.name));
            historyPrograms.set(program, locations);
        }
        if (locations.some(loc => loc < 0)) return;
        historySources.delete(this.threadId);
        const originalUnit = state(0x84e0);
        try {
            const [uv, alpha] = withoutPackOverrides(() => historyMaps.map((map, i) => {
                gl.ActiveTexture(0x84c0 + readInt(gl.GetUniformiv, program, locations[i]));
                const shape = [0x1000, 0x1001, 0x1003].map(parameter =>
                    readInt(gl.GetTexLevelParameteriv, 0x0de1, 0, parameter));
                if (shape[0] !== 200 || shape[1] !== 100 || shape[2] !== map.internal) {
                    throw Error(`Unexpected stitching map ${map.name} ${shape}`);
                }
                gl.GetTexImage(0x0de1, 0, map.format, 0x1406, map.data);
                if (gl.GetError()) throw Error(`Could not read stitching map ${map.name}`);
                return Checksum.compute('sha256', map.data.readByteArray(map.bytes));
            }));
            send({record: 'stitch-history', sourcePts: pts, uv, alpha});
        } finally {
            gl.ActiveTexture(originalUnit);
        }
    },
});
