// Associate the SDK's live CUDA decoder frames with the downstream stitch draw.
const x5DecodeInputs = new Map();
let x5DecodeDriver;
observeX5DecoderFrames((thread, input) => {
    const staged = x5DecodeInputs.get(thread) ?? new Map();
    staged.set(input.names[0], input);
    x5DecodeInputs.set(thread, staged);
});

function initializeX5DecodeDriver() {
    const cuda = Process.enumerateModules().find(module => module.name.startsWith('libcuda.so.'));
    if (!cuda) throw Error('CUDA decoder driver unavailable');
    const resolve = (name, inputs) => new NativeFunction(cuda.getExportByName(name), 'int', inputs);
    return {
        context: resolve('cuPointerGetAttribute', ['pointer', 'int', 'pointer']),
        push: resolve('cuCtxPushCurrent_v2', ['pointer']),
        pop: resolve('cuCtxPopCurrent_v2', ['pointer']),
        copy: resolve('cuMemcpyDtoH_v2', ['pointer', 'pointer', 'ulong']),
    };
}

function captureX5DecodeInputs(thread, prefix, textures) {
    const staged = x5DecodeInputs.get(thread);
    const drawNames = ['samplerImage', 'samplerImageRight'].map(name =>
        [textures[name].texture, textures[name + '_sub0'].texture]);
    const matches = drawNames.map(([y, uv]) => {
        const input = staged?.get(y);
        if (!input || input.names[1] !== uv) throw Error(`Missing CUDA decoder frame for GL texture ${y}/${uv}`);
        return input;
    });
    x5DecodeDriver ??= initializeX5DecodeDriver();
    const own = Memory.alloc(Process.pointerSize);
    const restore = Memory.alloc(Process.pointerSize);
    return matches.map(({frame, names}, track) => {
        const width = frame.add(0x68).readS32(), height = frame.add(0x6c).readS32();
        if (width !== 2880 || height !== 2880 || frame.add(0x74).readS32() !== 0x75) {
            throw Error('Expected a CUDA decoder frame at 2880x2880');
        }
        const first = frame.readPointer();
        if (x5DecodeDriver.context(own, 1, first) || x5DecodeDriver.push(own.readPointer())) {
            throw Error('Could not enter CUDA decoder allocation context');
        }
        try {
            const planes = [];
            for (let i = 0; i < 2; ++i) {
                const pointer = frame.add(i * Process.pointerSize).readPointer();
                const pitch = frame.add(0x40 + i * 4).readS32();
                if (pointer.isNull() || pitch < width || pitch > width * 4) throw Error('Invalid decoder plane');
                const rows = i ? height / 2 : height;
                const size = pitch * (rows - 1) + width;
                const data = Memory.alloc(size);
                const status = x5DecodeDriver.copy(data, pointer, size);
                if (status) throw Error(`Decoder plane readback failed (${status})`);
                const path = `${prefix}-decoder-${track}-${i}.bin`;
                save(path, data.readByteArray(size));
                planes.push({pitch, rows, path});
            }
            return {track, width, height, names, pts: frame.add(0x88).readS64().toString(), planes};
        } finally {
            if (x5DecodeDriver.pop(restore)) throw Error('Could not restore CUDA render context');
        }
    });
}
