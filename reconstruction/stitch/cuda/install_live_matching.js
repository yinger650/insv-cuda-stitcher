
// Keep the original SDK matching routine. Only change which CPU thread runs it.
{
    const library = Module.load(CUDA_LIVE_MATCH_LIBRARY);
    const bind = (name, types) => new NativeFunction(library.getExportByName(name), 'void', types);
    function replaceChecked(offset, caller, symbol) {
        const entry = sdk.base.add(offset);
        const call = Instruction.parse(sdk.base.add(caller));
        if (Process.arch !== 'x64' || call.size !== 5 || call.toString() !== `call ${entry}`) {
            throw Error(`Unexpected ${symbol} call: ${call}`);
        }
        return [Interceptor.replaceFast(entry, library.getExportByName(symbol)), call.next];
    }
    const [adjust, afterAdjust] = replaceChecked(0x5a935d0, 0x5aad4c0, 'x5_replay_match_intensity');
    const [erode, afterErode] = replaceChecked(0x5aa6ca0, 0x5aa76d2, 'x5_replay_erode');
    bind('x5_replay_configure_intensity', ['pointer', 'pointer', 'pointer', 'pointer', 'uint'])(
        adjust, sdk.base.add(0x4ff1da0), sdk.base.add(0x4ff6440), afterAdjust, 0);
    bind('x5_replay_configure_erosion', ['pointer', 'pointer'])(erode, afterErode);
    bind('x5_configure_live_intensity', ['pointer'])(sdkRenderLibrary.getExportByName('x5_take_seam_match'));
    const configure = new NativeFunction(sdkRenderLibrary.getExportByName('x5_configure_seam_matching'),
        'void', ['pointer']);
    configure(library.getExportByName('x5_correct_live_pair'));
    const intensity = bind('x5_live_intensity_counts', ['pointer']);
    const erosion = bind('x5_replay_erosion_counts', ['pointer']);
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (reported) return;
            reported = true;
            const counts = Memory.alloc(16);
            intensity(counts);
            erosion(counts.add(8));
            send({record: 'live-intensity', calls: counts.readU32(), used: counts.add(4).readU32(),
                  erosions: counts.add(8).readU32(), maskHits: counts.add(12).readU32()});
        },
    });
}
