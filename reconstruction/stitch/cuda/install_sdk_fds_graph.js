// Install the FDS hook in the verified SDK process and use its CUDA 11 runtime.
const fdsGraphLibrary = Module.load(CUDA_FDS_GRAPH_LIBRARY);
const fdsGraphRuntime = Process.enumerateModules().find(module => module.name.startsWith('libcudart.so.11'));
if (!fdsGraphRuntime) throw Error('Could not locate the SDK CUDA 11 runtime');
const fdsGraphRuntimeFunction = name => fdsGraphRuntime.getExportByName(name);
const fdsGraphInit = new NativeFunction(fdsGraphLibrary.getExportByName('x5_configure_fds_graph'),
    'void', Array(9).fill('pointer'));
const fdsGraphCounts = new NativeFunction(fdsGraphLibrary.getExportByName('x5_fds_graph_counts'),
    'void', ['pointer']);

const fdsGraphSlot = sdk.base.add(0x928e220);
const fdsGraphNativeLaunch = fdsGraphRuntimeFunction('cudaLaunchKernel');
const fdsGraphOriginalImport = fdsGraphSlot.readPointer();
if (Process.arch !== 'x64' || (!fdsGraphOriginalImport.equals(fdsGraphNativeLaunch) &&
        !fdsGraphOriginalImport.equals(sdk.base.add(0x4ff1426)))) {
    throw Error(`Unexpected SDK cudaLaunchKernel import: ${fdsGraphOriginalImport}`);
}
const fdsGraphOriginalCalc = Interceptor.replaceFast(sdk.base.add(0x6ab7950),
    fdsGraphLibrary.getExportByName('x5_fds_graph_calc'));
fdsGraphInit(sdk.base, fdsGraphOriginalCalc, fdsGraphNativeLaunch,
    ...['cudaGraphCreate', 'cudaGraphAddKernelNode', 'cudaGraphInstantiate', 'cudaGraphLaunch',
        'cudaGraphExecKernelNodeSetParams', 'cudaGraphDestroy'].map(fdsGraphRuntimeFunction));
const fdsGraphProtection = Process.getRangeByAddress(fdsGraphSlot).protection;
const fdsGraphWritable = fdsGraphProtection.includes('w');
if (!fdsGraphWritable && !Memory.protect(fdsGraphSlot, Process.pointerSize, 'rw-')) {
    throw Error('Could not make the SDK import slot writable');
}
fdsGraphSlot.writePointer(fdsGraphLibrary.getExportByName('x5_fds_graph_enqueue'));
if (!fdsGraphWritable && !Memory.protect(fdsGraphSlot, Process.pointerSize, fdsGraphProtection)) {
    throw Error('Could not restore the SDK import slot protection');
}

// Flush any incomplete batch before a call that could observe or change its work.
const fdsGraphBarrier = fdsGraphLibrary.getExportByName('x5_fds_graph_barrier');
for (const name of ['cudaStreamSynchronize', 'cudaStreamQuery', 'cudaDeviceSynchronize',
    'cudaMemcpy', 'cudaMemcpyAsync', 'cudaMemcpy2D', 'cudaMemcpy2DAsync', 'cudaMemcpy3D', 'cudaMemcpy3DAsync',
    'cudaMemset', 'cudaMemsetAsync', 'cudaMalloc', 'cudaMallocPitch', 'cudaFree', 'cudaFreeArray',
    'cudaStreamWaitEvent', 'cudaEventRecord', 'cudaCreateTextureObject', 'cudaDestroyTextureObject',
    'cudaCreateSurfaceObject', 'cudaDestroySurfaceObject']) {
    const entry = fdsGraphRuntime.findExportByName(name);
    if (entry) Interceptor.attach(entry, { onEnter: fdsGraphBarrier });
}

let fdsGraphReported = false;
Interceptor.attach(sdk.base.add(0x519f560), { // FMediaFrameWriter::FinishWriting
    onLeave() {
        if (fdsGraphReported) return;
        fdsGraphReported = true;
        const counts = Memory.alloc(20);
        fdsGraphCounts(counts);
        send({
            record: 'fds-graph',
            graphs: counts.readU32(),
            kernels: counts.add(4).readU32(),
            updates: counts.add(8).readU32(),
            fallbackKernels: counts.add(12).readU32(),
            graphErrors: counts.add(16).readU32(),
        });
    },
});
