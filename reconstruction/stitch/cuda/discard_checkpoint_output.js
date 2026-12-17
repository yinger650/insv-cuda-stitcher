// Keep the exporter scheduling samples while collecting FDS state only.
// AppendVideoSample and AppendAudioSample return their shared_ptr error via sret.
const writerSuccess = sdk.base.add(0x9beac00);
const discardedSamples = {video: 0, audio: 0};
for (const [vma, kind] of [[0x519e490, 'video'], [0x51a03f0, 'audio']]) {
    Interceptor.replace(sdk.base.add(vma), new NativeCallback(result => {
        if (!writerSuccess.readPointer().isNull() || !writerSuccess.add(8).readPointer().isNull()) {
            throw Error('Unexpected SDK writer success result');
        }
        result.writePointer(ptr(0));
        result.add(8).writePointer(ptr(0));
        ++discardedSamples[kind];
        return result;
    }, 'pointer', ['pointer', 'pointer', 'pointer']));
}
Interceptor.attach(sdk.getExportByName('avcodec_send_frame'), {
    onEnter(args) {
        if (!args[1].isNull()) throw Error('A checkpoint-only sample reached an encoder');
    },
});

let producedFrames = 0;
if (!sdkSeamReplayLibrary) {
    Interceptor.attach(sdk.base.add(0x6071c60), { // StitcherImpl::Process
        onEnter() {
            const time = this.context.rsp.add(8);
            this.pts = time.add(8).readDouble();
            if (time.add(16).readS64().toString() !== '60000' || this.pts !== (firstSourceFrame + producedFrames) * 1001) {
                throw Error(`Unexpected checkpoint source PTS ${this.pts}`);
            }
        },
        onLeave(status) {
            if (!(status.toInt32() & 255)) throw Error(`SDK rejected checkpoint source PTS ${this.pts}`);
            ++producedFrames;
        },
    });
}

let finishCheckpointSeamLuma = () => ({frames: producedFrames});
let reportedWriter = false;
Interceptor.attach(sdk.base.add(0x519f560), { // FMediaFrameWriter::FinishWriting
    onEnter() {
        if (reportedWriter) return;
        reportedWriter = true;
        if (fdsArchiveWriter) fdsArchiveWriter.finish();
        const seam = Memory.alloc(8);
        sdkSeamDownloadCounts(seam);
        const inverseSearch = typeof sdkInversePairs === 'undefined' ? undefined
            : {paired: sdkInversePairs(), split: sdkInverseSplits(), specialized: sdkInverseSpecialized(),
               step: sdkStepStats ? sdkStepStats() : undefined};
        send({record: 'checkpoint-source-complete', ...finishCheckpointSeamLuma(), ...discardedSamples,
            medianCalls: sdkMedianCalls(), seamDownloads: seam.readU32(), seamPairs: seam.add(4).readU32(), inverseSearch});
    },
});
