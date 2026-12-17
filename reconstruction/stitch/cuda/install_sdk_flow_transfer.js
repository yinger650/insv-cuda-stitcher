const flowTransferLibrary = Module.load(CUDA_FLOW_TRANSFER_LIBRARY);
const flowTransferUpload = sdk.base.add(0x5bd1030);
const flowTransferDownload = sdk.base.add(0x5bd18f0);
const flowTransferMemcpy = sdk.base.add(0x4ff1360);
const configureFlowTransfers = new NativeFunction(flowTransferLibrary.getExportByName('x5_configure_flow_transfers'),
    'void', ['pointer', 'pointer', 'pointer']);
configureFlowTransfers(flowTransferUpload, flowTransferDownload, flowTransferMemcpy);
const readFlowTransferCounts = new NativeFunction(flowTransferLibrary.getExportByName('x5_flow_transfer_counts'),
    'void', ['pointer']);
const flowTransferCounts = () => {
    const counts = Memory.alloc(8);
    readFlowTransferCounts(counts);
    return {uploads: counts.readU32(), downloads: counts.add(4).readU32()};
};
// Older full-transfer builds have no compact counters.
const compactFlowSymbol = flowTransferLibrary.findExportByName('x5_compact_flow_counts');
const readCompactFlows = compactFlowSymbol ? new NativeFunction(compactFlowSymbol, 'void', ['pointer']) : null;
const mappedUploadSymbol = flowTransferLibrary.findExportByName('x5_mapped_flow_uploads');
const mappedUploads = mappedUploadSymbol ? new NativeFunction(mappedUploadSymbol, 'uint', []) : null;
const compactFlowCounts = () => {
    if (!readCompactFlows) throw Error('Rebuild sdk_flow_transfer.cu for compact flow replay');
    const counts = Memory.alloc(8);
    readCompactFlows(counts);
    const result = {uploads: counts.readU32(), downloads: counts.add(4).readU32()};
    if (mappedUploads) result.mappedUploads = mappedUploads();
    return result;
};

const flowTransferThunks = [];
const sphereConfig = flowTransferLibrary.findExportByName('x5_configure_sphere');
const sphereCalls = [];
if (typeof x5SphereMode !== 'undefined' && x5SphereMode) {
    if (!sphereConfig) throw Error('Rebuild the flow transfer library with X5_SPHERE_MAPS');
    const left = sdk.base.add(0x5a8d940), right = sdk.base.add(0x5a8de60);
    new NativeFunction(sphereConfig, 'void', ['pointer', 'pointer', 'int'])(left, right, Number(x5SphereMode === 'verify'));
    sphereCalls.push([[0x5a8daff], left, 'x5_left_map'], [[0x5a8e023], right, 'x5_right_map']);
    const readCounts = new NativeFunction(flowTransferLibrary.getExportByName('x5_sphere_counts'),
        'void', ['pointer']);
    let done = false;
    Interceptor.attach(sdk.base.add(0x519f560), {
        onLeave() {
            if (done) return;
            done = true;
            const counts = Memory.alloc(12);
            readCounts(counts);
            send({record: 'line-sphere', left: counts.readU32(), right: counts.add(4).readU32(),
                  verify: !!counts.add(8).readU32()});
        }
    });
}

for (const [sites, original, name] of [
    ...sphereCalls,
    [[0x6250335, 0x625037c, 0x62503c4, 0x625040d], flowTransferUpload, 'x5_flow_upload'],
    [[0x6250559, 0x6250598, 0x62505d6, 0x6250614], flowTransferDownload, 'x5_flow_download'],
    [[0x5bd1147, 0x5bd19fc], flowTransferMemcpy, 'x5_capture_flow_memcpy'],
]) {
    const target = flowTransferLibrary.getExportByName(name);
    const thunk = Memory.alloc(Process.pageSize, {near: sdk.base.add(sites[0]), maxDistance: 0x08000000});
    flowTransferThunks.push(thunk);
    Memory.patchCode(thunk, 32, code => {
        const writer = new X86Writer(code, {pc: thunk});
        writer.putMovRegAddress('rax', target);
        writer.putJmpReg('rax');
        writer.flush();
    });
    for (const vma of sites) {
        const entry = sdk.base.add(vma);
        const instruction = Instruction.parse(entry);
        if (Process.arch !== 'x64' || instruction.size !== 5 || instruction.toString() !== `call ${original}`) {
            throw Error(`Unexpected optical flow transfer call: ${instruction}`);
        }
        Memory.patchCode(entry, instruction.size, code => {
            const writer = new X86Writer(code, {pc: entry});
            writer.putCallAddress(thunk);
            writer.flush();
        });
    }
}
