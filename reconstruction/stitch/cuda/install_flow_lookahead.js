
// Patch only the continuous X5 DIS call and the second directional blend.
const flowAheadThunks = [];
{
    const library = Module.load(X5_FLOW_AHEAD_LIBRARY);
    const symbol = name => library.getExportByName(name);
    const configure = new NativeFunction(symbol('x5_ahead_configure'), 'void', Array(4).fill('pointer'));
    configure(sdk.base.add(0x623a110), sdk.base.add(0x5a8d420), sdk.base.add(0x4ff1da0), sdk.base.add(0x4ff6440));
    const offer = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_flow_offer'), 'void', ['pointer']);
    offer(symbol('x5_ahead_offer'));
    for (const [site, target, hook] of [
        [0x5aaedee, 0x623a110, 'x5_ahead_calc'],
        [0x5aae6eb, 0x5a8d420, 'x5_ahead_blend'],
    ]) {
        const entry = sdk.base.add(site);
        const instruction = Instruction.parse(entry);
        if (Process.arch !== 'x64' || instruction.size !== 5 || instruction.toString() !== 'call ' + sdk.base.add(target))
            throw Error('Unexpected call at ' + entry + ': ' + instruction);
        const thunk = Memory.alloc(Process.pageSize, {near: entry, maxDistance: 0x08000000});
        flowAheadThunks.push(thunk);
        Memory.patchCode(thunk, 32, code => {
            const writer = new X86Writer(code, {pc: thunk});
            writer.putMovRegAddress('rax', symbol(hook));
            writer.putJmpReg('rax');
            writer.flush();
        });
        Memory.patchCode(entry, 5, code => {
            const writer = new X86Writer(code, {pc: entry});
            writer.putCallAddress(thunk);
            writer.flush();
        });
    }
    const finish = new NativeFunction(symbol('x5_ahead_finish'), 'void', ['pointer']);
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (reported) return;
            reported = true;
            const counts = Memory.alloc(40);
            finish(counts);
            const get = i => counts.add(i * 8).readU64().toNumber();
            send({record: 'flow-ahead', calls: get(0), blends: get(1), ahead: get(2), ready: get(3), waitNs: get(4)});
        },
    });
}
