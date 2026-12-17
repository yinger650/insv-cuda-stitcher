// Keep the SDK's chosen NVENC settings and request a deeper queue before initialization.
const nvencSurfaces = NVENC_SURFACES;
const nvencDelay = nvencSurfaces - 1;
const setNvencDictionary = new NativeFunction(sdk.getExportByName('av_dict_set'), 'int',
    ['pointer', 'pointer', 'pointer', 'int']);
const freeNvencDictionary = new NativeFunction(sdk.getExportByName('av_dict_free'), 'void', ['pointer']);
const readNvencOption = new NativeFunction(sdk.getExportByName('av_opt_get_int'), 'int',
    ['pointer', 'pointer', 'int', 'pointer']);
const nvencQueueOptions = [['surfaces', nvencSurfaces], ['delay', nvencDelay]].map(([name, value]) => ({
    name,
    value,
    key: Memory.allocUtf8String(name),
    text: Memory.allocUtf8String(String(value)),
}));

Interceptor.attach(sdk.getExportByName('avcodec_open2'), {
    onEnter(args) {
        if (args[1].isNull() || !['h264_nvenc', 'hevc_nvenc'].includes(args[1].readPointer().readUtf8String())) return;
        this.encoder = args[0];
        if (args[2].isNull()) {
            this.dictionary = Memory.alloc(Process.pointerSize);
            this.dictionary.writePointer(ptr(0));
            args[2] = this.dictionary;
        }
        for (const option of nvencQueueOptions) {
            if (setNvencDictionary(args[2], option.key, option.text, 0) < 0) {
                throw Error(`Could not configure NVENC option ${option.name}`);
            }
        }
    },
    onLeave(status) {
        if (this.dictionary) freeNvencDictionary(this.dictionary);
        if (!this.encoder) return;
        if (status.toInt32() < 0) throw Error('Could not initialize configured NVENC encoder');
        const result = Memory.alloc(8);
        for (const option of nvencQueueOptions) {
            if (readNvencOption(this.encoder, option.key, 1, result) < 0 ||
                result.readS64().toNumber() !== option.value) {
                throw Error(`NVENC option ${option.name} did not take effect`);
            }
        }
        send({record: 'nvenc-queue', surfaces: nvencSurfaces, delay: nvencDelay});
    },
});
