// A fresh, version-checked Linux MediaSDK process. Only replace the CPU
// rolling-shutter map routine. The SDK still prepares its own pose tables.
{
    const library = Module.load(X5_FLOWSTATE_LIBRARY);
    const compare = X5_FLOWSTATE_VERIFY;
    const fn = name => library.getExportByName('x5_' + name);
    const previous = Interceptor.replaceFast(sdk.base.add(0x6740260), fn('flowstate_map'));
    new NativeFunction(fn('configure_flowstate_map'), 'void', ['pointer', 'pointer', 'int'])(
        sdk.base, previous, Number(compare));
    const read = new NativeFunction(fn('flowstate_map_counts'), 'void', ['pointer']);
    let done = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (done) return;
            done = true;
            const counts = Memory.alloc(8);
            read(counts);
            send({record: 'flowstate-maps', maps: counts.readU32(), compared: counts.add(4).readU32()});
        },
    });
}
