
// Linux x86-64 MediaSDK 3.1.5. Keep JS only for validation of new GL programs.
const nativeDrawThunks = [];
const nativeDrawValidate = new NativeCallback((program, plane) => {
    if (!gl && !initialize()) return -1;
    if (plane) {
        assertPlaneShader(program);
    } else {
        if (!sdkRenderProgram(program)) return 0;
        configureSdkRenderGl();
    }
    return 1;
}, 'int', ['uint', 'int']);

function installX5NativeDraw(path) {
    const library = Module.load(path);
    const symbol = name => library.getExportByName('x5_draw_' + name);
    const bridge = name => sdkRenderLibrary.getExportByName('x5_' + name);
    const replace = (vma, name) => Interceptor.replaceFast(sdk.base.add(vma), symbol(name));
    // Only intercept these four GL calls in glRenderer::draw. Other callers
    // retain the SDK's original PLT entries even during a bypass.
    const calls = [
        [0x90287df, 0x4ff3ac0, 'arrays'], [0x90289e0, 0x4ff3a70, 'elements'],
        [0x9028662, 0x901f010, 'arrays_instanced'], [0x90288a5, 0x901f030, 'elements_instanced'],
    ];
    const transfer = [0x6050cc1, 0x8096480, 'transfer'];
    for (const [vma, target, name] of [...calls, transfer]) {
        const entry = sdk.base.add(vma);
        const call = Instruction.parse(entry);
        if (Process.arch !== 'x64' || call.size !== 5 || call.toString() !== `call ${sdk.base.add(target)}`) {
            throw Error(`Unexpected ${name} call: ${call}`);
        }
        const stub = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x10000000});
        nativeDrawThunks.push(stub);
        Memory.patchCode(stub, 32, code => {
            const writer = new X86Writer(code, {pc: stub});
            writer.putMovRegAddress('rax', symbol(name));
            writer.putJmpReg('rax');
            writer.flush();
        });
        Memory.patchCode(entry, call.size, code => {
            const writer = new X86Writer(code, {pc: entry});
            writer.putCallAddress(stub);
            writer.flush();
        });
    }
    const functions = [
        replace(0x54016e0, 'update'), replace(0x60422f0, 'load'), replace(0x6051880, 'read'),
        replace(0x604e3d0, 'cuda'), replace(0x604dd80, 'rgba'),
        sdk.base.add(0x603f000), sdk.base.add(0x6050960), sdk.base.add(0x4ff3c60),
        ...calls.map(([, target]) => sdk.base.add(target)),
        bridge('capture_sdk_map_updates'), bridge('register_sdk_decoder_frame'),
        bridge('render_sdk_frame'), bridge('prepare_sdk_render_frame'), nativeDrawValidate,
        sdk.base.add(transfer[1]), sdk.getExportByName('av_buffer_ref'), sdk.getExportByName('av_buffer_unref'),
    ];
    const table = Memory.alloc(Process.pointerSize * functions.length);
    functions.forEach((fn, i) => table.add(i * Process.pointerSize).writePointer(fn));
    new NativeFunction(symbol('configure'), 'void', ['pointer'])(table);
    const history = sdkRenderHostHistory ? Memory.alloc(64 * sourceFrameCount) : null;
    if (history) {
        const capture = new NativeFunction(symbol('history'), 'void',
            ['pointer', 'pointer', 'pointer', 'uint', 'uint']);
        capture(bridge('get_submitted_sdk_maps'), Module.load('libcrypto.so.3').getExportByName('SHA256'),
                history, firstSourceFrame, sourceFrameCount);
    }
    Interceptor.attach(sdk.base.add(0x5432db0), {onLeave: symbol('plane')});
    Interceptor.attach(render, {onEnter: symbol('enter'), onLeave: symbol('leave')});
    const read = new NativeFunction(symbol('counts'), 'void', ['pointer']);
    const fills = new NativeFunction(symbol('host_fills'), 'uint', []);
    const release = new NativeFunction(symbol('release_planes'), 'uint', []);
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (reported) return;
            reported = true;
            if (history) {
                const count = new NativeFunction(symbol('history_count'), 'uint', [])();
                if (count !== sourceFrameCount) throw Error('Incomplete native map history');
                const file = new File(output + '/native-maps.bin', 'wb');
                try { file.write(history.readByteArray(64 * count)); }
                finally { file.close(); }
            }
            send({record: 'native-draw', hostFills: fills(), reused: release()});
        },
    });
    const counts = Memory.alloc(12);
    readSdkRenderBypassCounts = () => {
        read(counts);
        return {stitch: counts.readU32(), plane: counts.add(4).readU32(), draws: counts.add(8).readU32()};
    };
}
installX5NativeDraw(X5_NATIVE_DRAW_LIBRARY);
