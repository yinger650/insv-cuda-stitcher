// Skip INSV video extents identified by the original MP4 sample tables.
// The original demuxer still assigns stream IDs, packet times and flags.
const hevcIndex = MUX_HEVC_PACKET_INDEX;
const indexedPackets = new Map(hevcIndex.packets.map(([offset, size, template]) => [offset, {size, template}]));
const getPacket = sdk.getExportByName('av_get_packet');
const getPacketAbi = ['pointer', 'pointer', 'int'];
const readPacket = new NativeFunction(getPacket, 'int', getPacketAbi);
const seekPacket = muxCall('avio_seek', 'int64', ['pointer', 'int64', 'int']);
const allocatePacket = muxCall('av_packet_alloc', 'pointer', []);
const freePacket = muxCall('av_packet_free', 'void', ['pointer']);
const initializePacket = muxCall('av_init_packet', 'void', ['pointer']);
const newPacket = muxCall('av_new_packet', 'int', ['pointer', 'int']);
const refPacket = muxCall('av_packet_ref', 'int', ['pointer', 'pointer']);

const sourcePayloads = new File(hevcIndex.source, 'rb');
const hevcTemplates = hevcIndex.templates.map(([offset, length]) => {
    sourcePayloads.seek(offset, File.SEEK_SET);
    const payload = sourcePayloads.readBytes(length);
    const packet = allocatePacket();
    if (payload.byteLength !== length || packet.isNull() || newPacket(packet, length) < 0) {
        throw Error('Could not retain indexed HEVC parser input');
    }
    packet.add(0x18).readPointer().writeByteArray(payload);
    return packet;
});
sourcePayloads.close();

let skippedPackets = 0, skippedBytes = 0;
const skippedOffsets = new Set();
Interceptor.replace(getPacket, new NativeCallback((context, packet, size) => {
    const offset = seekPacket(context, 0, 1).toNumber();
    const index = indexedPackets.get(offset);
    if (!index || index.size !== size) return readPacket(context, packet, size);
    if (seekPacket(context, offset + size, 0).toNumber() !== offset + size) {
        throw Error('Failed to seek over indexed INSV video payload');
    }
    // Keep the first IDR and one predicted payload per lens for the parser.
    // The video decoder shim consumes only packet timing after setup.
    initializePacket(packet);
    const status = refPacket(packet, hevcTemplates[index.template]);
    if (status < 0) return status;
    packet.add(0x48).writeS64(offset);
    ++skippedPackets;
    skippedBytes += size;
    skippedOffsets.add(offset);
    return size;
}, 'int', getPacketAbi));

let reportedPayload = false;
Interceptor.attach(sdk.base.add(0x519f560), { // FMediaFrameWriter::FinishWriting
    onLeave() {
        if (reportedPayload) return;
        reportedPayload = true;
        const storage = Memory.alloc(Process.pointerSize);
        for (const packet of hevcTemplates) {
            storage.writePointer(packet);
            freePacket(storage);
        }
        send({record: 'mux-hevc-payload', packets: skippedPackets, offsets: skippedOffsets.size, bytes: skippedBytes});
    },
});
