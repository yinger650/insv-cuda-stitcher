// Leave avcodec_open2 in place for the stream descriptor and MP4 headers.
function installNativeNvenc(path) {
    const library = Module.load(path);
    const entry = name => library.getExportByName('x5_nvenc_' + name);
    const names = ['avcodec_send_frame', 'avcodec_receive_packet', 'av_frame_clone',
        'av_frame_free', 'av_packet_unref', 'av_new_packet'];
    const table = Memory.alloc(names.length * Process.pointerSize);
    const functions = names.map(name => sdk.getExportByName(name));
    functions.forEach((fn, index) => table.add(index * Process.pointerSize).writePointer(fn));
    new NativeFunction(entry('setup'), 'void', ['pointer'])(table);
    const mode = X5_NVENC_TUNING;
    const getter = library.findExportByName('x5_nvenc_tuning');
    const readTuning = getter ? new NativeFunction(getter, 'pointer', []) : null;
    if (mode) {
        const set = new NativeFunction(entry('set_tuning'), 'int', ['pointer']);
        if (!readTuning || !set(Memory.allocUtf8String(mode))) throw Error('Could not select NVENC tuning');
    }
    let readWaits;
    if (X5_NVENC_EVENTS) {
        new NativeFunction(sdkRenderLibrary.getExportByName('x5_enable_nvenc_events'), 'void', [])();
        new NativeFunction(entry('events'), 'void', ['pointer'])(
            sdkRenderLibrary.getExportByName('x5_nvenc_render_ready'));
        readWaits = new NativeFunction(entry('waits'), 'uint', []);
    }
    Interceptor.replace(functions[0], entry('send'));
    Interceptor.replace(functions[1], entry('receive'));
    const read = new NativeFunction(entry('counts'), 'void', ['pointer']);
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (reported) return;
            reported = true;
            const data = Memory.alloc(40);
            read(data);
            const field = i => data.add(i * 8).readU64().toNumber();
            const tuning = readTuning ? readTuning() : null;
            send({record: 'native-nvenc', submitted: field(0), packets: field(1),
                  tuning: tuning && !tuning.isNull() ? tuning.readUtf8String() : undefined,
                  bytes: field(2), buffers: field(3), closed: field(4), inputWaits: readWaits ? readWaits() : 0});
        },
    });
}
installNativeNvenc(X5_NVENC_LIBRARY);
