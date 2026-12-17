// Scope FFmpeg's discard flag to the SDK's two X5 playback readers.
const discardSource = DISCARD_UNUSED_VIDEO_SOURCE;
const activeVideoTrack = new Map();
let registerWindowReader;
const configuredVideoTracks = new Set();
const nextPacket = Interceptor.attach(sdk.base.add(0x522ee80), { // MediaPacketReader::NextPacket
    onEnter(args) {
        this.previous = activeVideoTrack.get(this.threadId);
        activeVideoTrack.delete(this.threadId);
        const track = args[1].add(0x10).readPointer(); // GetVideoTrackID stores the track here.
        if (track.isNull()) return;
        const id = track.add(4).readS32();
        if (id === 0 || id === 1) activeVideoTrack.set(this.threadId, id);
    },
    onLeave() {
        activeVideoTrack.delete(this.threadId);
        if (this.previous !== undefined) activeVideoTrack.set(this.threadId, this.previous);
    },
});

const readFrame = Interceptor.attach(sdk.getExportByName('av_read_frame'), {
    onEnter(args) {
        const id = activeVideoTrack.get(this.threadId);
        if (id === undefined || configuredVideoTracks.has(id)) return;
        const context = args[0];
        const url = context.add(0x38).readPointer();
        if (url.isNull() || url.readCString() !== discardSource) return;
        if (context.add(0x2c).readU32() !== 3) throw Error('Expected two X5 video tracks and one audio track');
        const streams = context.add(0x30).readPointer();
        const discardFields = [];
        for (const [index, type, codecId] of [[0, 0, 173], [1, 0, 173], [2, 1, 86018]]) {
            const stream = streams.add(index * Process.pointerSize).readPointer();
            const codec = stream.add(0x10).readPointer();
            const discard = stream.add(0x44);
            if (stream.add(8).readS32() !== index || codec.readS32() !== type ||
                codec.add(4).readS32() !== codecId || discard.readS32() !== 0) {
                throw Error('Unexpected X5 stream layout or preexisting discard flags');
            }
            discardFields[index] = discard;
        }
        discardFields[1 - id].writeS32(48); // AVDISCARD_ALL
        if (registerWindowReader) registerWindowReader(id, context);
        configuredVideoTracks.add(id);
        send({record: 'discard-unused-video', kept: id, discarded: 1 - id});
        if (configuredVideoTracks.size === 2) {
            nextPacket.detach();
            readFrame.detach();
            activeVideoTrack.clear();
        }
    },
});
