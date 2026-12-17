const weightRowsLibrary = Module.load(CUDA_WEIGHT_ROWS_LIBRARY);
if (typeof sdkStepInit !== 'undefined' && sdkStepInit && !weightRowsLibrary.base.equals(sdkInverseLibrary.base))
    throw Error('FDS graph and work rows must share one library');
const weightRowsConfigure = new NativeFunction(weightRowsLibrary.getExportByName('x5_configure_weight_rows'),
    'void', ['pointer']);
weightRowsConfigure(sdk.base.add(0x6a7c550)); // UErr success constructor
const weightRowsApply = weightRowsLibrary.getExportByName('x5_apply_weight_rows');
const weightRowsCount = new NativeFunction(weightRowsLibrary.getExportByName('x5_weight_rows_updates'), 'uint', []);
const weightRowsStart = sdk.base.add(0x6a94106);
const weightRowsSync = sdk.base.add(0x4ff1010);
const weightRowsResume = sdk.base.add(0x6a94112);
const weightRowsReturn = sdk.base.add(0x6a94441);
const weightRowsThunk = Memory.alloc(Process.pageSize, { near: weightRowsStart, maxDistance: 0x10000000 });
const weightRowsLoad = Instruction.parse(weightRowsStart);
const weightRowsCall = Instruction.parse(weightRowsLoad.next);
if (Process.arch !== 'x64' || weightRowsLoad.toString() !== 'mov rdi, qword ptr [rbx + 0xec0]' ||
        weightRowsCall.mnemonic !== 'call' || !weightRowsCall.next.equals(weightRowsResume)) {
    throw Error('Unexpected SDK work-row synchronization block');
}

Memory.patchCode(weightRowsThunk, 128, code => {
    const writer = new X86Writer(code, { pc: weightRowsThunk });
    writer.putMovRegRegOffsetPtr('rdi', 'rbp', -0x2c8); // Hidden UErr result storage.
    writer.putMovRegReg('rsi', 'rbx'); // FDSFlowCuda this.
    writer.putMovRegAddress('rax', weightRowsApply);
    writer.putCallReg('rax');
    writer.putTestRegReg('eax', 'eax');
    writer.putJccShortLabel('je', 'fallback', 'no-hint');
    writer.putJmpAddress(weightRowsReturn);
    writer.putLabel('fallback');
    writer.putMovRegRegOffsetPtr('rdi', 'rbx', 0xec0);
    writer.putCallAddress(weightRowsSync);
    writer.putJmpAddress(weightRowsResume);
    writer.flush();
});
Memory.patchCode(weightRowsStart, 12, code => {
    const writer = new X86Writer(code, { pc: weightRowsStart });
    writer.putJmpAddress(weightRowsThunk);
    for (let i = 0; i < 7; ++i) writer.putNop();
    writer.flush();
});
let weightRowsReported = false;
Interceptor.attach(sdk.base.add(0x519f560), {
    onLeave() {
        if (weightRowsReported) return;
        weightRowsReported = true;
        send({ record: 'weight-rows', updates: weightRowsCount() });
    },
});
