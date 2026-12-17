// SDK 3.1.5 Linux x86-64. IdxTimed is a 56-byte by-value stack argument.
// PwTime contains double ticks, a signed 64-bit time base, and milliseconds.
const stitchFrameByThread = new Map();
if (CAPTURE_FLOW) {
    let updateOrdinal = 0;
    let processOrdinal = 0;
    let encoderOrdinal = 0;
    const processing = new Map();
    const filters = new Map();
    const flowStart = firstDraw;
    const flowStop = flowStart + FLOW_COUNT;

    function timeOf(value) {
        return {
            index: value.readS32(),
            ticks: value.add(8).readDouble(),
            timebase: value.add(16).readS64().toString(),
            cachedMs: value.add(24).readDouble(),
        };
    }

    Interceptor.attach(sdk.base.add(0x54016e0), { // UpdateMediaTextures(..., IdxTimed)
        onEnter() {
            this.update = {
                record: 'texture-frame',
                ordinal: updateOrdinal++,
                source: timeOf(this.context.rsp.add(8)),
            };
        },
        onLeave(result) {
            this.update.accepted = (result.toInt32() & 255) !== 0;
            if (this.update.accepted) stitchFrameByThread.set(this.threadId, this.update);
            send(this.update);
        },
    });

    Interceptor.attach(sdk.base.add(0x6071c60), { // StitcherImpl::Process(..., IdxTimed, ...)
        onEnter() {
            this.frame = {
                record: 'stitch-frame',
                ordinal: processOrdinal++,
                source: timeOf(this.context.rsp.add(8)),
            };
            processing.set(this.threadId, this.frame);
        },
        onLeave(result) {
            processing.delete(this.threadId);
            this.frame.accepted = (result.toInt32() & 255) !== 0;
            send(this.frame);
        },
    });

    Interceptor.attach(sdk.base.add(0x7d72640), { // avcodec_send_frame
        onEnter(args) {
            const frame = args[1];
            if (frame.isNull()) return;
            const width = frame.add(0x68).readS32(), height = frame.add(0x6c).readS32();
            if (width <= 0 || height <= 0 || width > 8192 || height > 8192) return;
            this.timing = {
                record: 'encoder-time', ordinal: encoderOrdinal++,
                pts: frame.add(0x88).readS64().toString(),
            };
        },
        onLeave(result) {
            if (this.timing) send({...this.timing, sendStatus: result.toInt32()});
        },
    });

    Interceptor.attach(sdk.base.add(0x6a65c10), { // TemporalMedianFilter constructor
        onEnter(args) {
            this.object = args[0];
            this.dimensions = [args[1].toInt32(), args[2].toInt32()];
        },
        onLeave() {
            filters.set(this.object.toString(), {id: filters.size, calls: 0});
            const id = filters.get(this.object.toString()).id;
            send({record: 'median-init', id, dimensions: this.dimensions,
                window: this.object.add(0xf0).readS32(), origin: this.object.add(0xf4).readFloat(),
                scale: this.object.add(0xf8).readFloat(), bins: this.object.add(0xfc).readS32()});
        },
    });

    Interceptor.attach(sdk.base.add(0x6a62d50), { // TemporalMedianFilter::RunC2
        onEnter(args) {
            const filter = filters.get(args[0].toString());
            if (!filter) throw Error('RunC2 used an untracked filter');
            const call = filter.calls++;
            const frame = processing.size === 1 ? processing.values().next().value : null;
            const width = args[2].toInt32(), height = args[3].toInt32(), stride = args[4].toInt32();
            const begin = args[5].readPointer(), end = args[5].add(Process.pointerSize).readPointer();
            const rows = end.sub(begin).toInt32();
            if (width <= 0 || height <= 0 || stride < width || stride * height > 2000000 ||
                    rows !== height || args[1].isNull()) throw Error('Invalid RunC2 dimensions');
            const mask = begin.readByteArray(rows);
            const activeRows = new Uint8Array(mask).reduce((count, row) => count + Number(row !== 0), 0);
            if (activeRows !== rows) send({record: 'median-inactive-rows', id: filter.id, call, activeRows, rows});
            if (call < flowStart || call >= flowStop) return;
            const prefix = `median-${filter.id}-${call}`;
            this.data = args[1];
            this.bytes = 8 * ((height - 1) * stride + width);
            this.median = {record: 'median', prefix, id: filter.id, call,
                caller: this.returnAddress.sub(sdk.base).toString(), ordinal: frame?.ordinal ?? null,
                source: frame?.source ?? null, width, height, stride, rows};
            save(`${prefix}-input.bin`, this.data.readByteArray(this.bytes));
            save(`${prefix}-rows.bin`, mask);
        },
        onLeave() {
            if (!this.median) return;
            save(`${this.median.prefix}-output.bin`, this.data.readByteArray(this.bytes));
            send(this.median);
        },
    });
}
