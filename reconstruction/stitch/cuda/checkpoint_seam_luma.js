const seamLuma = CHECKPOINT_SEAM_LUMA_CONFIG;
if (sdkSeamReplayLibrary) {
    const replayResult = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_result'),
        'double', ['pointer']);
    const residentFrame = seamLuma.residentFlow ? new NativeFunction(
        flowTransferLibrary.getExportByName('x5_flow_replay_frame'), 'void', ['int', 'uchar']) : null;
    const skipLineSphereMaps = seamLuma.skipLineSphereMaps ? (() => {
        // The two TBB tasks here materialize line-to-sphere maps after
        // calcWithMotion and blendFlow have updated the next frame's inputs.
        const entry = sdk.base.add(0x5aad648);
        const original = sdk.base.add(0x4ff1700); // tbb::task_group_context::init
        const afterTasks = sdk.base.add(0x5aad715);
        const instruction = Instruction.parse(entry);
        if (Process.arch !== 'x64' || instruction.size !== 5 ||
            instruction.toString() !== `call ${original}` ||
            Instruction.parse(afterTasks).toString() !== 'cmp byte ptr [r15 + 0x559], 0') {
            throw Error(`Unexpected line-to-sphere mapping task block: ${instruction}`);
        }
        const bytes = entry.readByteArray(instruction.size);
        return pts => {
            // Frame zero produces the reusable maps. Restore the call once
            // replay is over, before handing control back to the exporter.
            if (pts === 1001) {
                Memory.patchCode(entry, instruction.size, code => {
                    const writer = new X86Writer(code, {pc: entry});
                    writer.putJmpAddress(afterTasks);
                    writer.flush();
                });
            } else if (pts === -1) {
                Memory.patchCode(entry, instruction.size, code => code.writeByteArray(bytes));
            }
        };
    })() : null;
    const start = seamLuma.start || 0;
    const resumePts = seamLuma.resumeFrame === undefined ? undefined : seamLuma.resumeFrame * 1001;
    Interceptor.attach(sdkSeamReplayLibrary.getExportByName('x5_replay_mark'), {
        onEnter(args) {
            const pts = args[0].toInt32();
            const source = pts < 0 ? -1 : pts + start * 1001;
            fdsCheckpointRecord = source !== resumePts;
            fdsCheckpointSource = !fdsCheckpointRecord || fdsCheckpointPts.has(source) ? source : undefined;
            if (skipLineSphereMaps) skipLineSphereMaps(pts);
            if (residentFrame) {
                const frame = pts < 0 ? -1 : pts / 1001;
                const denseCheckpoint = source + 1001 === resumePts ||
                    (!fdsCheckpoint.compact && fdsCheckpointPts.has(source + 1001));
                residentFrame(frame, Number(frame === frameCount - 1 || denseCheckpoint));
            }
        },
    });
    const processFrame = Interceptor.replaceFast(sdk.base.add(0x6071c60),
        sdkSeamReplayLibrary.getExportByName('x5_replay_process'));
    const frameCount = fdsCheckpoint.frames.at(-1) + 1 - start;
    let erosionCounts;
    if (seamLuma.cacheBeltMask) {
        const entry = sdk.base.add(0x5aa6ca0);
        const call = Instruction.parse(sdk.base.add(0x5aa76d2));
        if (Process.arch !== 'x64' || call.size !== 5 || call.toString() !== `call ${entry}`) {
            throw Error(`Unexpected belt erosion call: ${call}`);
        }
        const original = Interceptor.replaceFast(entry, sdkSeamReplayLibrary.getExportByName('x5_replay_erode'));
        const configure = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_configure_erosion'),
            'void', ['pointer', 'pointer']);
        configure(original, call.next);
        erosionCounts = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_erosion_counts'),
            'void', ['pointer']);
    }
    let intensityResult;
    if (seamLuma.intensityWorkers) {
        const entry = sdk.base.add(0x5a935d0); // adjustIntensityOfInputImage
        const call = Instruction.parse(sdk.base.add(0x5aad4c0));
        if (Process.arch !== 'x64' || call.size !== 5 || call.toString() !== `call ${entry}`) {
            throw Error(`Unexpected seam intensity call: ${call}`);
        }
        const original = Interceptor.replaceFast(entry, sdkSeamReplayLibrary.getExportByName('x5_replay_match_intensity'));
        const configure = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_configure_intensity'),
            'void', ['pointer', 'pointer', 'pointer', 'pointer', 'uint']);
        configure(original, sdk.base.add(0x4ff1da0), sdk.base.add(0x4ff6440), call.next, seamLuma.intensityWorkers);
        intensityResult = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_intensity_result'),
            'double', ['pointer']);
    }
    let pipeReadTime;
    if (seamLuma.chunks) {
        const configure = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_configure_chunks'),
            'void', ['pointer', 'pointer', 'pointer', 'uint', 'int']);
        const names = seamLuma.chunks.map(chunk => Memory.allocUtf8String(chunk.path));
        const paths = Memory.alloc(Process.pointerSize * names.length);
        const counts = Memory.alloc(4 * names.length);
        names.forEach((name, i) => {
            paths.add(Process.pointerSize * i).writePointer(name);
            counts.add(4 * i).writeU32(seamLuma.chunks[i].count);
        });
        configure(processFrame, paths, counts, names.length, frameCount);
        pipeReadTime = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_pipe_read_ms'), 'double', []);
    } else if (seamLuma.pipes) {
        const configure = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_configure_streams'),
            'void', ['pointer', 'pointer', 'pointer', 'int']);
        const [left, right] = seamLuma.pipes.map(path => Memory.allocUtf8String(path));
        configure(processFrame, left, right, frameCount);
        pipeReadTime = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_pipe_read_ms'), 'double', []);
    } else {
        const configure = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_configure'),
            'void', ['pointer', 'pointer', 'int']);
        configure(processFrame, Memory.allocUtf8String(seamLuma.input), frameCount);
        if (start) new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_seek'), 'void', ['int'])(start);
    }
    let reusedMaps;
    if (seamLuma.reuseDiscardedMaps) {
        const configureMaps = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_configure_maps'),
            'void', ['pointer', 'pointer', 'pointer', 'pointer']);
        const getMap = Interceptor.replaceFast(sdk.base.add(0x6062d80), // StitcherImpl::GetMapFromBlender
            sdkSeamReplayLibrary.getExportByName('x5_replay_get_map'));
        configureMaps(getMap, sdk.base.add(0x4ff2340), sdk.base.add(0x4ff20b0), sdk.base.add(0x4ff6440));
        reusedMaps = new NativeFunction(sdkSeamReplayLibrary.getExportByName('x5_replay_reused_maps'), 'int', []);
    }
    finishCheckpointSeamLuma = () => {
        const result = Memory.alloc(8);
        const replayMilliseconds = replayResult(result);
        const stats = {frames: result.readU32(), strips: result.add(4).readU32(), replayMilliseconds};
        if (residentFrame) {
            const counts = compactFlowCounts();
            stats.compactUploads = counts.uploads;
            stats.compactDownloads = counts.downloads;
        }
        if (pipeReadTime) stats.pipeReadMilliseconds = pipeReadTime();
        if (erosionCounts) {
            const counts = Memory.alloc(8);
            erosionCounts(counts);
            stats.erosions = counts.readU32();
            stats.reusedErosions = counts.add(4).readU32();
        }
        if (reusedMaps) stats.reusedMaps = reusedMaps();
        if (intensityResult) {
            const matched = Memory.alloc(4);
            stats.intensityWaitMilliseconds = intensityResult(matched);
            stats.matchedIntensityPairs = matched.readU32();
        }
        return stats;
    };
} else {
    const archive = new File(`${output}/seam-luma.bin`, 'wb');
    let strips = 0;
    let skippedFlow = 0;
    if (seamLuma.captureOnly) {
        const entry = sdk.base.add(0x62502a0); // OpticalFlow::calcWithMotionCuda(cv::Mat&, ...)
        const signature = ['pointer', 'pointer', 'pointer', 'pointer', 'pointer'];
        const original = new NativeFunction(entry, 'void', signature);
        Interceptor.replace(entry, new NativeCallback((flow, left, right, forward, backward) => {
            // Initialize the SDK's buffers on the first frame. Later calls produce only the input strips.
            if (!producedFrames) original(flow, left, right, forward, backward);
            else ++skippedFlow;
        }, 'void', signature));
    }
    for (const [name, side] of [['x5_remap_seam_luma_pair', 0], ['x5_remap_seam_luma', 1]]) {
        Interceptor.attach(sdkRenderLibrary.getExportByName(name), {
            onEnter(args) {
                const mat = args[1];
                if (2 * producedFrames + side !== strips || (mat.readU32() & 4095) !== 0 ||
                    mat.add(8).readS32() !== 1080 || mat.add(12).readS32() !== 60 ||
                    mat.add(72).readPointer().readU64().toNumber() !== 60) {
                    throw Error('Unexpected source seam strip order or layout');
                }
                this.data = mat.add(16).readPointer();
            },
            onLeave() {
                if (!this.data) return;
                archive.write(this.data.readByteArray(64800));
                ++strips;
            },
        });
    }
    finishCheckpointSeamLuma = () => {
        archive.close();
        return {frames: producedFrames, strips, skippedFlow};
    };
}
