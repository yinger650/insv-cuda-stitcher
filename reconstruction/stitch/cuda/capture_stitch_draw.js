// libMediaSDK 3.1.5 Linux x86-64. The hook runs in the SDK's current GL context.
const output = OUTPUT_DIR;
const disableDither = DISABLE_DITHER;
const probe = PROBE_MODE;
const drawLimit = DRAW_LIMIT;
const firstDraw = FIRST_DRAW;
const capturePlane = CAPTURE_PLANE;
const sdk = Process.getModuleByName('libMediaSDK.so');
const render = sdk.base.add(0x9028500); // Oryol::_priv::glRenderer::draw(int,int,int)

function observeX5DecoderFrames(onFrame) {
    Interceptor.attach(sdk.base.add(0x60422f0), { // CudaNV12TextureLoader::LoadFrame
        onEnter(args) {
            const sample = args[1].readPointer();
            const textureFrame = args[2].readPointer();
            if (sample.isNull() || textureFrame.isNull()) return;
            const frame = sample.add(0x10).readPointer();
            const begin = textureFrame.add(8).readPointer();
            const end = textureFrame.add(16).readPointer();
            if (frame.isNull() || begin.isNull() || !end.sub(begin).equals(ptr(16))) return;
            const y = begin.readPointer().add(8).readU32();
            const uv = begin.add(8).readPointer().add(8).readU32();
            this.input = {frame, names: [y, uv]};
        },
        onLeave(status) {
            // A successful loader retains the MediaSample in the TextureFrame.
            if (this.input && (status.toInt32() & 255)) onFrame(this.threadId, this.input);
        },
    });
}
const functions = {
    GetIntegerv: ['void', ['uint', 'pointer']],
    GetUniformLocation: ['int', ['uint', 'pointer']],
    GetUniformiv: ['void', ['uint', 'int', 'pointer']],
    GetUniformfv: ['void', ['uint', 'int', 'pointer']],
    GetTexLevelParameteriv: ['void', ['uint', 'int', 'uint', 'pointer']],
    GetTexParameteriv: ['void', ['uint', 'uint', 'pointer']],
    GetTexImage: ['void', ['uint', 'int', 'uint', 'uint', 'pointer']],
    GetSamplerParameteriv: ['void', ['uint', 'uint', 'pointer']],
    GetAttachedShaders: ['void', ['uint', 'int', 'pointer', 'pointer']],
    GetShaderiv: ['void', ['uint', 'uint', 'pointer']],
    GetShaderInfoLog: ['void', ['uint', 'int', 'pointer', 'pointer']],
    GetShaderSource: ['void', ['uint', 'int', 'pointer', 'pointer']],
    CreateProgram: ['uint', []],
    CreateShader: ['uint', ['uint']],
    ShaderSource: ['void', ['uint', 'int', 'pointer', 'pointer']],
    CompileShader: ['void', ['uint']],
    AttachShader: ['void', ['uint', 'uint']],
    LinkProgram: ['void', ['uint']],
    GetProgramiv: ['void', ['uint', 'uint', 'pointer']],
    GetProgramInfoLog: ['void', ['uint', 'int', 'pointer', 'pointer']],
    UseProgram: ['void', ['uint']],
    Uniform4fv: ['void', ['int', 'int', 'pointer']],
    Uniform1i: ['void', ['int', 'int']],
    DeleteProgram: ['void', ['uint']],
    DeleteShader: ['void', ['uint']],
    GenTextures: ['void', ['int', 'pointer']],
    BindTexture: ['void', ['uint', 'uint']],
    TexImage2D: ['void', ['uint', 'int', 'int', 'int', 'int', 'int', 'uint', 'uint', 'pointer']],
    DeleteTextures: ['void', ['int', 'pointer']],
    GenFramebuffers: ['void', ['int', 'pointer']],
    FramebufferTexture2D: ['void', ['uint', 'uint', 'uint', 'uint', 'int']],
    DrawBuffer: ['void', ['uint']],
    DeleteFramebuffers: ['void', ['int', 'pointer']],
    ActiveTexture: ['void', ['uint']],
    BindBuffer: ['void', ['uint', 'uint']],
    BindFramebuffer: ['void', ['uint', 'uint']],
    ReadBuffer: ['void', ['uint']],
    PixelStorei: ['void', ['uint', 'int']],
    ReadPixels: ['void', ['int', 'int', 'int', 'int', 'uint', 'uint', 'pointer']],
    CheckFramebufferStatus: ['uint', ['uint']],
    IsEnabled: ['uchar', ['uint']],
    Enable: ['void', ['uint']],
    Disable: ['void', ['uint']],
    GetError: ['uint', []],
};
const names = [
    'samplerImage', 'samplerImage_sub0', 'samplerImage_sub1', 'samplerImageRight',
    'samplerImageRight_sub0', 'samplerImageRight_sub1', 'leftUVLookupMap',
    'leftAlphaLookupMap', 'leftFusionMap', 'rightFusionMap', 'fisheyeAlphaMap', 'colorAdjustMap',
];
const formats = {
    0x8229: [0x1903, 0x1401, 1], // R8
    0x822b: [0x8227, 0x1401, 2], // RG8
    0x8051: [0x1907, 0x1401, 3], // RGB8
    0x8058: [0x1908, 0x1401, 4], // RGBA8
    0x822a: [0x1903, 0x1403, 2], // R16
    0x822c: [0x8227, 0x1403, 4], // RG16
    0x822e: [0x1903, 0x1406, 4], // R32F
    0x8230: [0x8227, 0x1406, 8], // RG32F
    0x8815: [0x1907, 0x1406, 12], // RGB32F
    0x8814: [0x1908, 0x1406, 16], // RGBA32F
};
const packParams = [0x0d00, 0x0d01, 0x0d02, 0x0d03, 0x0d04, 0x0d05];
let gl, sequence = 0, draws = 0, planeSequence = 0, planeDraws = 0;
const pendingPlaneDraw = new Set();

if (capturePlane) {
    Interceptor.attach(sdk.base.add(0x5432db0), { // PlaneRenderObject::ApplyTexParam
        onLeave() {
            if (planeSequence < drawLimit) pendingPlaneDraw.add(this.threadId);
        },
    });
}

function initialize() {
    const egl = Process.enumerateModules().find(module => module.name.startsWith('libEGL.so'));
    if (!egl) return false;
    const resolve = new NativeFunction(egl.getExportByName('eglGetProcAddress'), 'pointer', ['pointer']);
    gl = {};
    for (const [name, signature] of Object.entries(functions)) {
        const address = resolve(Memory.allocUtf8String(`gl${name}`));
        if (address.isNull()) throw Error(`No OpenGL entry for ${name}`);
        gl[name] = new NativeFunction(address, ...signature);
    }
    return true;
}

function readInt(call, ...args) {
    const value = Memory.alloc(4);
    call(...args, value);
    return value.readS32();
}

function state(parameter) { return readInt(gl.GetIntegerv, parameter); }
function location(program, name) { return gl.GetUniformLocation(program, Memory.allocUtf8String(name)); }

function withoutPackOverrides(work) {
    const original = packParams.map(state);
    const pbo = state(0x88ed);
    gl.BindBuffer(0x88eb, 0);
    packParams.forEach((parameter, index) => gl.PixelStorei(parameter, index === 5 ? 1 : 0));
    try {
        return work();
    } finally {
        packParams.forEach((parameter, index) => gl.PixelStorei(parameter, original[index]));
        gl.BindBuffer(0x88eb, pbo);
    }
}

function save(path, bytes) {
    const file = new File(`${output}/${path}`, 'wb');
    try { file.write(bytes); } finally { file.close(); }
}

function readUniforms(program, name, count) {
    const data = Memory.alloc(16);
    return Array.from({length: count}, (_, index) => {
        const loc = location(program, `${name}[${index}]`);
        if (loc < 0) return null;
        gl.GetUniformfv(program, loc, data);
        return Array.from({length: 4}, (_, channel) => data.add(channel * 4).readFloat());
    });
}

function readTextures(program, prefix) {
    const active = state(0x84e0);
    const saved = {};
    try {
        for (const name of names) {
            const loc = location(program, name);
            if (loc < 0) continue;
            const unit = readInt(gl.GetUniformiv, program, loc);
            gl.ActiveTexture(0x84c0 + unit);
            const texture = state(0x8069);
            const sampler = state(0x8919);
            const width = readInt(gl.GetTexLevelParameteriv, 0x0de1, 0, 0x1000);
            const height = readInt(gl.GetTexLevelParameteriv, 0x0de1, 0, 0x1001);
            const internal = readInt(gl.GetTexLevelParameteriv, 0x0de1, 0, 0x1003);
            const info = {unit, texture, sampler, width, height, internal};
            saved[name] = info;
            const format = formats[internal];
            if (!texture || !width || !height || !format) continue;
            const [channels, type, bytesPerPixel] = format;
            for (const [key, parameter] of Object.entries({wrapS: 0x2802, wrapT: 0x2803,
                minFilter: 0x2801, magFilter: 0x2800})) {
                info[key] = sampler ? readInt(gl.GetSamplerParameteriv, sampler, parameter)
                    : readInt(gl.GetTexParameteriv, 0x0de1, parameter);
            }
            const size = width * height * bytesPerPixel;
            if (size > 64 * 1024 * 1024) throw Error(`Unexpected texture size for ${name}`);
            const data = Memory.alloc(size);
            gl.GetTexImage(0x0de1, 0, channels, type, data);
            info.error = gl.GetError();
            if (info.error) continue;
            info.path = `${prefix}-${name}.bin`;
            save(info.path, data.readByteArray(size));
        }
    } finally {
        gl.ActiveTexture(active);
    }
    return saved;
}

function saveShaders(program, prefix) {
    const shaders = {};
    const attached = Memory.alloc(8 * 4);
    const count = readInt((out) => gl.GetAttachedShaders(program, 8, out, attached));
    for (let index = 0; index < count; ++index) {
        const shader = attached.add(index * 4).readU32();
        const kind = readInt(gl.GetShaderiv, shader, 0x8b4f);
        const length = readInt(gl.GetShaderiv, shader, 0x8b88);
        if (length <= 1 || length > 1024 * 1024) continue;
        const source = Memory.alloc(length);
        const written = readInt((out) => gl.GetShaderSource(shader, length, out, source));
        save(`${prefix}-shader-${kind}.glsl`, source.readByteArray(written));
        shaders[kind] = { shader, source: source.readUtf8String(written) };
    }
    return shaders;
}

function setupProbe(meta, shaders) {
    const fragment = shaders[0x8b30].source;
    const outputs = {geometry: 'vec4(v_originPlaneUV, map_plane_uv(param, param_1,\n' +
        'param_2, param_3, param_4, param_5))', uv: 'finalUV', color: 'fragColor',
        'left-yuv': 'vec4(boxSampling(samplerImage, param_14, param_15, param_16).x,\n' +
            'boxSampling(samplerImage_sub0, param_17, param_18, param_19).xy, alpha)',
        'right-yuv': 'vec4(boxSampling(samplerImageRight, param_20, param_21, param_22).x,\n' +
            'boxSampling(samplerImageRight_sub0, param_23, param_24, param_25).xy, alpha)'};
    const match = fragment.replace('fragColor.w = 1.0;', `fragColor = ${outputs[probe]};`);
    if (match === fragment) throw Error('Unknown fragment output');
    const shader = gl.CreateShader(0x8b30);
    const program = gl.CreateProgram();
    const source = Memory.alloc(Process.pointerSize);
    const text = Memory.allocUtf8String(match);
    source.writePointer(text);
    gl.ShaderSource(shader, 1, source, NULL);
    gl.CompileShader(shader);
    if (!readInt(gl.GetShaderiv, shader, 0x8b81)) {
        const log = Memory.alloc(4096);
        gl.GetShaderInfoLog(shader, 4096, NULL, log);
        gl.DeleteProgram(program);
        gl.DeleteShader(shader);
        throw Error(`Probe shader failed to compile: ${log.readUtf8String()}`);
    }
    gl.AttachShader(program, shaders[0x8b31].shader);
    gl.AttachShader(program, shader);
    gl.LinkProgram(program);
    if (!readInt(gl.GetProgramiv, program, 0x8b82)) {
        const log = Memory.alloc(4096);
        gl.GetProgramInfoLog(program, 4096, NULL, log);
        gl.DeleteProgram(program);
        gl.DeleteShader(shader);
        throw Error(`Probe program failed to link: ${log.readUtf8String()}`);
    }
    gl.UseProgram(program);
    for (const name of ['FSParam', 'VSParam', 'TexFormatParam']) {
        const data = Memory.alloc(16);
        meta[name].forEach((values, index) => {
            const loc = location(program, `${name}[${index}]`);
            if (loc < 0 || !values) return;
            values.forEach((value, component) => data.add(component * 4).writeFloat(value));
            gl.Uniform4fv(loc, 1, data);
        });
    }
    for (const [name, {unit}] of Object.entries(meta.textures)) {
        const loc = location(program, name);
        if (loc >= 0) gl.Uniform1i(loc, unit);
    }

    const texture = readInt(gl.GenTextures, 1);
    const original = state(0x8069);
    const unpackBuffer = state(0x88ef);
    gl.BindTexture(0x0de1, texture);
    gl.BindBuffer(0x88ec, 0);
    gl.TexImage2D(0x0de1, 0, 0x8814, meta.viewport[2], meta.viewport[3], 0, 0x1908, 0x1406, NULL);
    gl.BindBuffer(0x88ec, unpackBuffer);
    gl.BindTexture(0x0de1, original);

    const framebuffer = readInt(gl.GenFramebuffers, 1);
    gl.BindFramebuffer(0x8ca9, framebuffer);
    gl.FramebufferTexture2D(0x8ca9, 0x8ce0, 0x0de1, texture, 0);
    gl.DrawBuffer(0x8ce0);
    if (gl.CheckFramebufferStatus(0x8ca9) !== 0x8cd5) throw Error('Probe draw FBO incomplete');
    return {framebuffer, texture, program, shader};
}

function finishProbe(meta, objects) {
    gl.BindFramebuffer(0x8ca9, meta.drawBinding);
    gl.UseProgram(meta.program);
    try {
        const target = {...meta, drawBinding: objects.framebuffer, drawBuffer: 0x8ce0};
        readOutput(target, probe);
        meta.probeStatus = {mode: probe, framebufferStatus: target.framebufferStatus,
            readError: target.readError};
    } finally {
        const handle = Memory.alloc(4);
        handle.writeU32(objects.framebuffer);
        gl.DeleteFramebuffers(1, handle);
        handle.writeU32(objects.texture);
        gl.DeleteTextures(1, handle);
        gl.DeleteProgram(objects.program);
        gl.DeleteShader(objects.shader);
    }
}

function readOutput(meta, mode) {
    const [x, y, width, height] = meta.viewport;
    if (width <= 0 || height <= 0 || width * height > 34_000_000) throw Error('Unexpected viewport');
    const readBinding = state(0x8caa);
    const readBuffer = state(0x0c02);
    gl.BindFramebuffer(0x8ca8, meta.drawBinding);
    const sourceReadBuffer = state(0x0c02);
    try {
        meta.framebufferStatus = gl.CheckFramebufferStatus(0x8ca8);
        if (meta.framebufferStatus !== 0x8cd5) return;
        const size = width * height * (mode ? 16 : 4);
        const data = Memory.alloc(size);
        gl.ReadBuffer(meta.drawBuffer);
        gl.ReadPixels(x, y, width, height, 0x1908, mode ? 0x1406 : 0x1401, data);
        meta.readError = gl.GetError();
        if (meta.readError) return;
        save(`${meta.prefix}-${mode ? mode + '.float4' : 'output.rgba'}`, data.readByteArray(size));
    } finally {
        gl.ReadBuffer(sourceReadBuffer);
        gl.BindFramebuffer(0x8ca8, readBinding);
        gl.ReadBuffer(readBuffer);
    }
}

const captureX5DrawListener = Interceptor.attach(render, {
    onEnter() {
        const plane = pendingPlaneDraw.delete(this.threadId);
        if ((plane ? planeSequence : sequence) >= drawLimit || (!gl && !initialize())) return;
        const program = state(0x8b8d);
        if (!program) return;
        const isStitch = location(program, 'leftUVLookupMap') >= 0 &&
            location(program, 'leftAlphaLookupMap') >= 0 && location(program, 'TexFormatParam[0]') >= 0;
        if (plane === isStitch) return;
        const drawOrdinal = plane ? planeDraws++ : draws++;
        if (drawOrdinal < firstDraw) return;
        const prefix = plane ? `plane-${++planeSequence}` : `draw-${++sequence}`;
        const priorErrors = [];
        for (let i = 0, error; i < 16 && (error = gl.GetError()); ++i) priorErrors.push(error);
        const viewportData = Memory.alloc(16);
        gl.GetIntegerv(0x0ba2, viewportData);
        const viewport = Array.from({length: 4}, (_, i) => viewportData.add(i * 4).readS32());
        const meta = {record: plane ? 'plane' : 'draw', prefix, program, viewport, priorErrors, drawOrdinal, drawBinding: state(0x8ca6),
            drawBuffer: state(0x8825), dither: Boolean(gl.IsEnabled(0x0bd0)),
            blend: Boolean(gl.IsEnabled(0x0be2)), srgb: Boolean(gl.IsEnabled(0x8db9)),
            diagnosticNoDither: disableDither};
        if (!plane && typeof stitchFrameByThread !== 'undefined') {
            meta.textureFrame = stitchFrameByThread.get(this.threadId) ?? null;
        }
        for (const [name, size] of [['FSParam', 6], ['TexFormatParam', 10], ['VSParam', 8]]) {
            meta[name] = readUniforms(program, name, size);
        }
        const shaders = saveShaders(program, prefix);
        meta.textures = withoutPackOverrides(() => readTextures(program, prefix));
        if (!plane && typeof captureX5DecodeInputs !== 'undefined') {
            meta.decoderInputs = captureX5DecodeInputs(this.threadId, prefix, meta.textures);
        }
        if (probe) this.probeObjects = setupProbe(meta, shaders);
        this.meta = meta;
        if (disableDither) gl.Disable(0x0bd0);
    },
    onLeave() {
        if (!this.meta) return;
        if (disableDither && this.meta.dither) gl.Enable(0x0bd0);
        this.meta.drawError = gl.GetError();
        if (probe) withoutPackOverrides(() => finishProbe(this.meta, this.probeObjects));
        else withoutPackOverrides(() => readOutput(this.meta));
        send(this.meta);
        if (typeof installX5NativeDraw === 'function' && sequence >= drawLimit && !capturePlane) {
            captureX5DrawListener.detach();
        }
    },
});
