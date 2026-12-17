// Trace the two FDS workers' first three Calc calls. CUDA 11 runtime, Linux x86-64.
const inverseRuntime = Process.enumerateModules().find(module => module.name.startsWith('libcudart.so.11'));
if (!inverseRuntime) throw Error('Could not locate the SDK CUDA 11 runtime');
const inverseKernels = new Map(sdk.enumerateExports()
    .filter(symbol => /KernelPatchInverseSearch(?:Fwd|Bwd)P8IfLi/.test(symbol.name))
    .map(symbol => [symbol.address.toString(), symbol.name]));
if (!inverseKernels.size) throw Error('Could not identify the SDK inverse-search launch stubs');
const inverseActive = new Map();
const inverseOrdinals = new Map();
const inverseBuffers = INVERSE_BUFFERS;
let inverseDriver;
function inverseDriverApi() {
    const cuda = Process.enumerateModules().find(module => module.name.startsWith('libcuda.so.'));
    if (!cuda) throw Error('CUDA driver not loaded at inverse-search launch');
    const resolve = (name, inputs) => new NativeFunction(cuda.getExportByName(name), 'int', inputs);
    return {
        range: resolve('cuMemGetAddressRange_v2', ['pointer', 'pointer', 'pointer']),
        sync: resolve('cuStreamSynchronize', ['pointer']),
        download: resolve('cuMemcpyDtoH_v2', ['pointer', 'pointer', 'ulong']),
    };
}

Interceptor.attach(sdk.base.add(0x6ab7950), { // FDSFlowCuda::Calc
    onEnter(args) {
        const worker = this.threadId;
        const ordinal = inverseOrdinals.get(worker) ?? 0;
        inverseOrdinals.set(worker, ordinal + 1);
        if (ordinal >= 3) return;
        this.active = true;
        inverseActive.set(worker, {ordinal, context: args[1].toString(), launches: 0});
    },
    onLeave() {
        if (this.active) inverseActive.delete(this.threadId);
    },
});

function inverseDim(xy, z) {
    return [xy.toUInt32(), xy.shr(32).toUInt32(), z.toUInt32()];
}

function inverseArgument(index, address) {
    if ((index >= 1 && index <= 7) || index === 10 || index === 32 || index === 33) {
        return {
            fields: [0, 4, 8].map(offset => address.add(offset).readS32()),
            data: address.add(16).readPointer().toString(),
        };
    }
    if ([0, 8, 9, 11, 12, 13, 14, 15, 34, 35].includes(index)) return address.readPointer().toString();
    if (index === 22 || index === 23) return [address.readFloat(), address.add(4).readFloat()];
    if (index === 24 || index === 31) return address.readFloat();
    if (index >= 25 && index <= 30) return address.readU8();
    return address.readS32();
}

function inverseAllocations(args) {
    const ranges = new Map();
    const base = Memory.alloc(Process.pointerSize);
    const size = Memory.alloc(Process.pointerSize);
    for (const arg of args) {
        const address = arg?.data ?? arg;
        if (typeof address !== 'string' || address === '0x0') continue;
        if (inverseDriver.range(base, size, ptr(address)) !== 0) {
            throw Error(`Cannot resolve inverse-search device address ${address}`);
        }
        const key = base.readPointer().toString();
        const bytes = size.readU64().toNumber();
        if (!bytes || bytes > 16 * 1024 * 1024) throw Error(`Unexpected allocation size ${bytes}`);
        ranges.set(key, {base: key, bytes});
    }
    if (!ranges.size) throw Error('Missing inverse-search device allocations');
    return [...ranges.values()];
}

function inverseSnapshot(launch, stage) {
    const status = inverseDriver.sync(ptr(launch.stream));
    if (status !== 0) throw Error(`Inverse-search stream synchronization failed (${status})`);
    return launch.allocations.map(({base, bytes}, index) => {
        const data = Memory.alloc(bytes);
        const status = inverseDriver.download(data, ptr(base), bytes);
        if (status !== 0) throw Error(`Inverse-search snapshot failed (${status})`);
        const path = `inverse-${launch.thread}-${launch.calc}-${launch.launch}-${stage}-${index}.bin`;
        save(path, data.readByteArray(bytes));
        return path;
    });
}

Interceptor.attach(inverseRuntime.getExportByName('cudaLaunchKernel'), {
    onEnter(args) {
        const calc = inverseActive.get(this.threadId);
        if (!calc) return;
        const kernel = inverseKernels.get(args[0].toString());
        if (!kernel) return;
        this.launch = {
            record: 'inverse-search',
            thread: this.threadId, calc: calc.ordinal, context: calc.context, launch: calc.launches++,
            kernel, grid: inverseDim(args[1], args[2]), block: inverseDim(args[3], args[4]),
            sharedBytes: args[6].toUInt32(), stream: args[7].toString(),
            arguments: Array.from({length: 38}, (_, index) =>
                inverseArgument(index, args[5].add(index * Process.pointerSize).readPointer())),
        };
        if (inverseBuffers) {
            inverseDriver ??= inverseDriverApi();
            this.launch.allocations = inverseAllocations(this.launch.arguments);
            if (kernel.includes('FwdP8')) this.launch.before = inverseSnapshot(this.launch, 'before');
        }
    },
    onLeave(status) {
        if (!this.launch) return;
        if (inverseBuffers && status.toInt32() === 0) this.launch.after = inverseSnapshot(this.launch, 'after');
        send({...this.launch, status: status.toInt32()});
    },
});
