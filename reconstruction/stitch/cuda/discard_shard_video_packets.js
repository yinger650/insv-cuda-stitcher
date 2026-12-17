// The shard supplies NV12 to a separate continuous encoder. Keep the SDK's
// frame submission boundary so the CUDA and archive hooks see every frame.
const discardFrameEntry = sdk.getExportByName('avcodec_send_frame');
const discardPacketEntry = sdk.getExportByName('avcodec_receive_packet');
const discardCodecAbi = ['pointer', 'pointer'];
const sendShardFrame = new NativeFunction(discardFrameEntry, 'int', discardCodecAbi);
const receiveShardPacket = new NativeFunction(discardPacketEntry, 'int', discardCodecAbi);
const unrefShardPacket = new NativeFunction(sdk.getExportByName('av_packet_unref'), 'void', ['pointer']);
const discardAgain = -11, discardEof = -541478725;
let archiveVideoEncoder, archiveVideoFrames = 0, archiveVideoFlushed = false;
let checkpointLookaheadFrames = 0;

Interceptor.replace(discardFrameEntry, new NativeCallback((context, frame) => {
    if (context.add(0xc).readS32() !== 0) return sendShardFrame(context, frame);
    if (archiveVideoFlushed) return discardEof;
    if (frame.isNull()) {
        if (!archiveVideoEncoder || !archiveVideoEncoder.equals(context)) throw Error('Unexpected shard encoder flush');
        archiveVideoFlushed = true;
        const report = {record: 'nv12-only', frames: archiveVideoFrames, flushed: true};
        if (typeof fdsLookaheadFrame !== 'undefined') report.lookahead = checkpointLookaheadFrames;
        send(report);
    } else {
        if (!archiveVideoEncoder) archiveVideoEncoder = context;
        if (!archiveVideoEncoder.equals(context) ||
            frame.add(0x68).readS32() !== 1920 || frame.add(0x6c).readS32() !== 960 ||
            frame.add(0x88).readS64().toNumber() !== archiveVideoFrames * 1001) {
            throw Error('Unexpected NV12 archive encoder input');
        }
        if (typeof fdsLookaheadFrame !== 'undefined' && archiveVideoFrames === sourceFrameCount) {
            ++checkpointLookaheadFrames;
        } else ++archiveVideoFrames;
    }
    return 0;
}, 'int', discardCodecAbi));

Interceptor.replace(discardPacketEntry, new NativeCallback((context, packet) => {
    if (!archiveVideoEncoder || !archiveVideoEncoder.equals(context)) return receiveShardPacket(context, packet);
    unrefShardPacket(packet);
    return archiveVideoFlushed ? discardEof : discardAgain;
}, 'int', discardCodecAbi));
