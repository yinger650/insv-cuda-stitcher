// Redirect only MediaSDK's cudaLaunchKernel import in the owned test process.
const sdkInverseLibrary = Module.load(CUDA_INVERSE_LIBRARY);
const sdkInverseRuntime = Process.enumerateModules().find(module => module.name.startsWith('libcudart.so.11'));
if (!sdkInverseRuntime) throw Error('Could not locate the SDK CUDA 11 runtime');
const sdkInverseInit = new NativeFunction(sdkInverseLibrary.getExportByName('x5_configure_inverse_pair'),
    'void', ['pointer', 'pointer', 'pointer']);
const sdkInversePairs = new NativeFunction(sdkInverseLibrary.getExportByName('x5_sdk_inverse_pairs'), 'uint', []);
const sdkWaveAddress = sdkInverseLibrary.findExportByName('x5_sdk_inverse_wave_launches');
const sdkWaveLaunches = sdkWaveAddress ? new NativeFunction(sdkWaveAddress, 'uint', []) : null;
const sdkInverseSplits = new NativeFunction(sdkInverseLibrary.getExportByName('x5_sdk_inverse_splits'), 'uint', []);
const sdkInverseSpecializedAddress = sdkInverseLibrary.findExportByName('x5_sdk_inverse_specialized');
const sdkInverseSpecialized = sdkInverseSpecializedAddress
    ? new NativeFunction(sdkInverseSpecializedAddress, 'uint', []) : () => 0;
const sdkInverseSlot = sdk.base.add(0x928e220);
const sdkInverseNative = sdkInverseRuntime.getExportByName('cudaLaunchKernel');
const sdkInverseOld = sdkInverseSlot.readPointer();
const sdkInverseProtection = Process.getRangeByAddress(sdkInverseSlot).protection;
if (Process.arch !== 'x64' ||
        (!sdkInverseOld.equals(sdkInverseNative) && !sdkInverseOld.equals(sdk.base.add(0x4ff1426)))) {
    throw Error(`Unexpected SDK cudaLaunchKernel import: ${sdkInverseOld}`);
}
sdkInverseInit(sdk.base, sdkInverseNative, Memory.allocUtf8String(CUDA_INVERSE_CUBIN));
const sdkInverseWritable = sdkInverseProtection.includes('w');
if (!sdkInverseWritable && !Memory.protect(sdkInverseSlot, Process.pointerSize, 'rw-')) {
    throw Error('Could not make the SDK import slot writable');
}
sdkInverseSlot.writePointer(sdkInverseLibrary.getExportByName('x5_launch_inverse_pair'));
if (!sdkInverseWritable && !Memory.protect(sdkInverseSlot, Process.pointerSize, sdkInverseProtection)) {
    throw Error('Could not restore the SDK import slot protection');
}

// The opt-in combined library captures a full steady FDS step. Keep both
// trampolines reachable for the lifetime of the patched process.
const sdkStepInit = sdkInverseLibrary.findExportByName('x5_step_configure');
const sdkStepThunks = [];
let sdkStepStats = null;
if (sdkStepInit) {
    if (!sdkInverseLibrary.base.equals(sdkMedianLibrary.base))
        throw Error('FDS graph and median must share one library');
    const stepWait = sdk.base.add(0x4ff1010);
    new NativeFunction(sdkStepInit, 'void', ['pointer', 'pointer', 'pointer'])(
        stepWait, sdk.base.add(0x4ff1ca0), sdk.base.add(0x6a7dae0));
    for (const [offset, name] of [[0x6ab117e, 'x5_step_pyramid'], [0x6ab9a22, 'x5_step_finish']]) {
        const site = sdk.base.add(offset);
        if (site.readU8() !== 0xe8 || !site.add(5).add(site.add(1).readS32()).equals(stepWait))
            throw Error('Unexpected FDS stream synchronization site');
        const thunk = Memory.alloc(Process.pageSize, {near: site, maxDistance: 0x10000000});
        sdkStepThunks.push(thunk);
        Memory.patchCode(thunk, 64, code => {
            const writer = new X86Writer(code, {pc: thunk});
            if (name === 'x5_step_pyramid') {
                writer.putMovRegReg('rsi', 'rdi');
                writer.putMovRegReg('rdi', 'rax');
            }
            writer.putMovRegAddress('rax', sdkInverseLibrary.getExportByName(name));
            writer.putJmpReg('rax');
            writer.flush();
        });
        Memory.patchCode(site, 5, code => {
            const writer = new X86Writer(code, {pc: site});
            writer.putCallAddress(thunk);
            writer.flush();
        });
    }
    const counter = name => new NativeFunction(sdkInverseLibrary.getExportByName('x5_step_' + name), 'uint', []);
    const graphs = counter('graphs'), launches = counter('launches'), changes = counter('changes');
    sdkStepStats = () => ({graphs: graphs(), launches: launches(), changes: changes()});
}
