(() => {
    const expected = CAPTURE_GPU_UUID;
    const module = prefix => {
        const loaded = Process.enumerateModules().find(item => item.name.startsWith(prefix));
        if (!loaded) throw Error(`SDK did not load ${prefix}`);
        return loaded;
    };
    const cuda = module('libcuda.so.');
    const cudaCall = (name, args) => new NativeFunction(cuda.getExportByName(name), 'int', args);
    const checkCuda = (result, action) => {
        if (result !== 0) throw Error(`${action} failed with CUDA status ${result}`);
    };
    checkCuda(cudaCall('cuInit', ['uint'])(0), 'Initialize CUDA');
    const count = Memory.alloc(4);
    checkCuda(cudaCall('cuDeviceGetCount', ['pointer'])(count), 'Count visible CUDA devices');
    if (count.readS32() !== 1) throw Error('Expected one CUDA device in the SDK process');
    const uuid = Memory.alloc(16);
    checkCuda(cudaCall('cuDeviceGetUuid', ['pointer', 'int'])(uuid, 0), 'Read CUDA device UUID');
    const encodeUuid = value => Array.from(new Uint8Array(value.readByteArray(16)),
        byte => byte.toString(16).padStart(2, '0')).join('');
    const expectedDigits = expected.slice(4).replaceAll('-', '').toLowerCase();
    if (encodeUuid(uuid) !== expectedDigits) {
        throw Error(`SDK sees CUDA UUID ${encodeUuid(uuid)} instead of ${expected}`);
    }

    const egl = module('libEGL.so.');
    const getProc = new NativeFunction(egl.getExportByName('eglGetProcAddress'), 'pointer', ['pointer']);
    const entry = name => {
        const address = getProc(Memory.allocUtf8String(name));
        if (address.isNull()) throw Error(`Missing EGL function ${name}`);
        return address;
    };
    const queryDevices = new NativeFunction(entry('eglQueryDevicesEXT'), 'uint', ['int', 'pointer', 'pointer']);
    const queryBinary = new NativeFunction(entry('eglQueryDeviceBinaryEXT'),
        'uint', ['pointer', 'int', 'int', 'pointer', 'pointer']);
    const EGL_DEVICE_UUID_EXT = 0x335c;
    const EGL_PLATFORM_DEVICE_EXT = 0x313f;
    const EGL_DEVICE_EXT = 0x322c;
    const queryDisplay = new NativeFunction(entry('eglQueryDisplayAttribEXT'),
        'uint', ['pointer', 'int', 'pointer']);

    if (!queryDevices(0, ptr(0), count) || count.readS32() <= 0) throw Error('Cannot enumerate EGL devices');
    const devices = Memory.alloc(count.readS32() * Process.pointerSize);
    if (!queryDevices(count.readS32(), devices, count)) throw Error('Cannot list EGL devices');
    const size = Memory.alloc(4);
    const matches = [];
    for (let index = 0; index < count.readS32(); ++index) {
        const device = devices.add(index * Process.pointerSize).readPointer();
        if (queryBinary(device, EGL_DEVICE_UUID_EXT, 16, uuid, size) && size.readS32() === 16 &&
                encodeUuid(uuid) === expectedDigits) matches.push(device);
    }
    if (matches.length !== 1) throw Error(`Expected one EGL device with UUID ${expected}, found ${matches.length}`);

    // Oryol normally opens the first device returned by eglQueryDevicesEXT.
    Interceptor.attach(entry('eglGetPlatformDisplayEXT'), {
        onEnter(args) {
            if (args[0].toInt32() !== EGL_PLATFORM_DEVICE_EXT) return;
            args[1] = matches[0];
        },
    });
    Interceptor.attach(egl.getExportByName('eglInitialize'), {
        onEnter(args) { this.display = args[0]; },
        onLeave(status) {
            if (!status.toInt32()) return;
            const device = Memory.alloc(Process.pointerSize);
            if (!queryDisplay(this.display, EGL_DEVICE_EXT, device) || !device.readPointer().equals(matches[0])) {
                throw Error(`Initialized EGL display is not bound to ${expected}`);
            }
            send({record: 'capture-gpu-binding', uuid: expected});
        },
    });
})();
