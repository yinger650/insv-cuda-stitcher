// In-memory redirect in a fresh, version-checked SDK 3.1.5 test process.
const sdkMedianLibrary = Module.load(CUDA_MEDIAN_LIBRARY);
const sdkMedianCalls = new NativeFunction(sdkMedianLibrary.getExportByName('x5_sdk_median_calls'), 'uint', []);
const sdkMedianEntry = sdkMedianLibrary.getExportByName('x5_apply_sdk_median');
const sdkMedianStart = sdk.base.add(0x6abaaea);
const sdkMedianEnd = sdk.base.add(0x6abab9c);
const sdkMedianThunk = Memory.alloc(Process.pageSize, {near: sdkMedianStart, maxDistance: 0x10000000});

const sdkMedianInstruction = Instruction.parse(sdkMedianStart);
if (Process.arch !== 'x64' || sdkMedianInstruction.size !== 7 ||
    sdkMedianInstruction.toString() !== 'mov rdi, qword ptr [r15 + 0xec0]') {
    throw Error(`Unexpected FDS entry: ${sdkMedianInstruction}`);
}
Memory.patchCode(sdkMedianThunk, 64, code => {
    const writer = new X86Writer(code, {pc: sdkMedianThunk});
    writer.putMovRegReg('rdi', 'r15');
    writer.putMovRegAddress('rax', sdkMedianEntry);
    writer.putCallReg('rax');
    writer.putJmpAddress(sdkMedianEnd);
    writer.flush();
});
Memory.patchCode(sdkMedianStart, 7, code => {
    const writer = new X86Writer(code, {pc: sdkMedianStart});
    writer.putJmpAddress(sdkMedianThunk);
    writer.putNop();
    writer.putNop();
    writer.flush();
});
Interceptor.attach(sdk.base.add(0x6a62d50), {
    onEnter() {
        send({record: 'native-median-in-cuda-run', caller: this.returnAddress.sub(sdk.base).toString()});
    },
});
