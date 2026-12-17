// Global control in the SDK process only. Check the loaded binary before
// using its interface9 object layout (value, next, parameter; 24 bytes).
function limitX5Tbb(requested) {
    const tbb = Process.getModuleByName('libtbb.so.2');
    const hash = Checksum.compute('sha256', File.readAllBytes(tbb.path));
    if (hash !== 'e86b85904e255b48d3e26bb98511e8248197763825fa3d20b194772abad95c15')
        throw new Error('Unexpected libtbb build for MediaSDK 3.1.5');
    const api = (name, ret, args) => new NativeFunction(
        tbb.getExportByName('_ZN3tbb10interface914global_control' + name), ret, args);
    const create = api('15internal_createEv', 'void', ['pointer']);
    const destroy = api('16internal_destroyEv', 'void', ['pointer']);
    const active = api('12active_valueEi', 'ulong', ['int']);
    const maxParallelism = 0;
    const read = () => active(maxParallelism).toNumber();
    const original = read();
    if (!Number.isSafeInteger(requested) || requested < 1 || requested > original)
        throw new Error('X5 TBB thread limit must be between 1 and ' + original);
    const control = Memory.alloc(24);
    control.writeU64(requested);
    control.add(8).writePointer(ptr(0));
    control.add(16).writeS32(maxParallelism);
    let done = false;
    let start;
    Interceptor.attach(sdk.base.add(0x519f560), { // FinishWriting
        onLeave() {
            if (done) return;
            done = true;
            const end = read();
            destroy(control);
            send({record: 'tbb-limit', original, requested, start, end, restored: read()});
        },
    });
    create(control);
    start = read();
}
limitX5Tbb(X5_TBB_THREADS);
