// Continuous X5 export. Hand the encoder a CUDA frame and queue its hash
// without entering the JS runtime on each video or audio submission.
{
    const library = Module.load(X5_ENCODER_LIBRARY);
    const draw = Module.load(X5_ENCODER_DRAW);
    const render = name => sdkRenderLibrary.getExportByName('x5_' + name);
    const entry = name => library.getExportByName('x5_encoder_' + name);
    const sendFrame = sdk.getExportByName('avcodec_send_frame');
    if (!sendFrame.equals(sdk.base.add(0x7d72640))) throw Error('Unexpected SDK send_frame address');
    new NativeFunction(render('enable_sdk_encoder_readback'), 'void', [])();
    const pointers = [
        Interceptor.replaceFast(sendFrame, entry('send')),
        render('deliver_sdk_frame'), render('get_sdk_encoder_readback'), render('wait_sdk_encoder_readback'),
        Module.load('libcrypto.so.3').getExportByName('SHA256'),
        sdk.getExportByName('av_buffer_ref'), sdk.getExportByName('av_buffer_unref'),
        sdkRenderSkippedUploads, sdkRenderSkippedIntermediateUploads,
        render('seam_luma_counts'), render('seam_download_counts'), render('seam_event_waits'),
        draw.getExportByName('x5_draw_counts'), sdkMedianLibrary.getExportByName('x5_sdk_median_calls'),
        flowTransferLibrary.getExportByName('x5_flow_transfer_counts'),
        sdkInverseLibrary.getExportByName('x5_sdk_inverse_pairs'), sdkInverseLibrary.getExportByName('x5_sdk_inverse_splits'),
    ];
    const size = pointers.length * Process.pointerSize;
    const table = Memory.alloc(size);
    pointers.forEach((p, i) => table.add(i * Process.pointerSize).writePointer(p));
    new NativeFunction(entry('setup'), 'void', ['pointer', 'uint'])(table, size);
    const report = new NativeFunction(entry('report'), 'uint', ['pointer', 'uint', 'pointer']);
    let reported = false;
    Interceptor.attach(sdk.base.add(0x519f560), { // FMediaFrameWriter::FinishWriting
        onLeave() {
            if (reported) return;
            reported = true;
            const count = 12085, bytes = count * (120 + 32);
            const buffer = Memory.alloc(bytes), timings = Memory.alloc(24);
            const peak = report(buffer, bytes, timings);
            if (!peak) throw Error('Incomplete native encoder dispatch');
            const field = i => timings.add(8 * i).readU64().toNumber();
            send({record: 'encoder-hash-worker', nativeDispatch: true, count, peak,
                  waits: field(0), waitNs: field(1), hashNs: field(2)});
            const tail = {};
            if (readCompactFlows) tail.cudaCompactFlowTransfers = compactFlowCounts();
            if (sdkWaveLaunches) tail.cudaWaveLaunches = sdkWaveLaunches();
            if (sdkStepStats) tail.cudaStepGraph = sdkStepStats();
            send({record: 'native-encoder', count, peak, tail}, buffer.readByteArray(bytes));
        },
    });
}
