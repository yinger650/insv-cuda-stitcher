#include "hybrid_decode_ring.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <emmintrin.h>
#include <cstdio>
#include <memory>
#include <sched.h>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/pixfmt.h>
}

namespace {
void check(int status, const char* what) {
    if (status >= 0) return;
    char message[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(status, message, sizeof(message));
    std::fprintf(stderr, "%s (%s)\n", what, message);
    throw std::runtime_error(what);
}

#ifdef X5_PLANAR_RING
// This X5 sample has one picture per packet, in presentation order.
// Reserve before send_packet so a frame-thread callback never has to block
// the decoder while waiting for the CUDA consumer.
struct PlanarPool {
    std::array<std::atomic<uint8_t*>, 12084> requested;
    std::array<AVBufferRef*, hybrid::capacity> held{};
    unsigned next = 0;

    PlanarPool() {
        for (auto& entry : requested) entry.store(nullptr, std::memory_order_relaxed);
    }
    ~PlanarPool() {
        for (auto& ref : held) av_buffer_unref(&ref);
    }

    void reserve(hybrid::Mapping& ring, int64_t pts, int ordinal) {
        if (pts != ordinal * 1001LL || ordinal < 0 || unsigned(ordinal) >= requested.size())
            throw std::runtime_error("Unexpected X5 packet order for planar decoding");
        auto& ref = held[next % hybrid::capacity];
        if (next >= hybrid::capacity && (!ref || !av_buffer_is_writable(ref)))
            throw std::runtime_error("HEVC still holds a reference to the next X5 slot");
        av_buffer_unref(&ref);
        requested[ordinal].store(ring.slot(next++).pixels, std::memory_order_release);
    }
    static int allocate(AVCodecContext* codec, AVFrame* frame, int) {
        using namespace hybrid;
        auto& pool = *static_cast<PlanarPool*>(codec->opaque);
        if (frame->width != dimension || frame->height != dimension ||
            (frame->format != AV_PIX_FMT_YUV420P && frame->format != AV_PIX_FMT_YUVJ420P) ||
            frame->pts < 0 || frame->pts % 1001 || uint64_t(frame->pts / 1001) >= pool.requested.size())
            return AVERROR(EINVAL);
        int w = dimension, h = dimension, alignment[AV_NUM_DATA_POINTERS]{};
        avcodec_align_dimensions2(codec, &w, &h, alignment);
        if (w != dimension || h != dimension) return AVERROR(EINVAL);
        for (int i = 0; i < 3; ++i)
            if (alignment[i] <= 0 || 64 % alignment[i]) return AVERROR(EINVAL);
        auto* pixels = pool.requested[frame->pts / 1001].exchange(nullptr, std::memory_order_acquire);
        if (!pixels) return AVERROR(EINVAL);
        // The mapping outlives the decoder and owns the storage.
        frame->buf[0] = av_buffer_create(pixels, pixel_bytes, [](void*, uint8_t*) {}, nullptr, 0);
        if (!frame->buf[0]) return AVERROR(ENOMEM);
        frame->data[0] = pixels;
        frame->data[1] = pixels + u_offset;
        frame->data[2] = pixels + v_offset;
        frame->linesize[0] = dimension;
        frame->linesize[1] = frame->linesize[2] = chroma_pitch;
        frame->extended_data = frame->data;
        return 0;
    }
    void retain(const AVFrame& frame, unsigned index) {
        auto& ref = held[index % hybrid::capacity];
        if (ref || !frame.buf[0] || !(ref = av_buffer_ref(frame.buf[0])))
            throw std::runtime_error("Failed to retain planar HEVC reference");
    }
};
#endif

void wait_for_slot(hybrid::Control& state, uint32_t index) {
    while (true) {
        const auto consumed = hybrid::load(state.consumed);
        if (index - consumed < hybrid::capacity) return;
        hybrid::wait(state.consumed, consumed);
    }
}

void pack(hybrid::Slot& slot, const AVFrame& frame, int ordinal) {
    using namespace hybrid;
    if (frame.width != dimension || frame.height != dimension || frame.best_effort_timestamp != ordinal * 1001LL ||
        (frame.format != AV_PIX_FMT_YUVJ420P &&
         (frame.format != AV_PIX_FMT_YUV420P || frame.color_range != AVCOL_RANGE_JPEG))) {
        throw std::runtime_error("Unexpected X5 software decoder output");
    }
    if (!frame.data[0] || !frame.data[1] || !frame.data[2] ||
        frame.linesize[0] < dimension || frame.linesize[1] < dimension / 2 || frame.linesize[2] < dimension / 2) {
        throw std::runtime_error("Unexpected software decoder plane layout");
    }
    slot.pts = frame.best_effort_timestamp;
#if LIBAVUTIL_VERSION_MAJOR >= 59
    slot.flags = !!(frame.flags & AV_FRAME_FLAG_KEY);
#else
    slot.flags = frame.key_frame;
#endif
    slot.picture = frame.pict_type;
#ifdef X5_PLANAR_RING
    if (frame.data[0] != slot.pixels || frame.data[1] != slot.pixels + u_offset ||
        frame.data[2] != slot.pixels + v_offset || frame.linesize[0] != dimension ||
        frame.linesize[1] != chroma_pitch || frame.linesize[2] != chroma_pitch)
        throw std::runtime_error("Decoder did not return the reserved planar slot");
#else
    // The CUDA copy engine is the next reader. Stream the 12 MB of
    // payload without displacing the HEVC references from CPU cache.
    static_assert(offsetof(Slot, pixels) % 16 == 0 && alignof(Slot) >= 16 && dimension % 64 == 0);
    for (unsigned y = 0; y < dimension; ++y) {
        const auto* row = frame.data[0] + y * frame.linesize[0];
        auto* dst = slot.pixels + y * dimension;
        for (unsigned x = 0; x < dimension; x += 64) {
            for (unsigned j = 0; j < 64; j += 16) {
                const auto value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + x + j));
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst + x + j), value);
            }
        }
    }
    for (unsigned y = 0; y < dimension / 2; ++y) {
        auto* out = slot.pixels + y_bytes + y * dimension;
        const auto* u = frame.data[1] + y * frame.linesize[1];
        const auto* v = frame.data[2] + y * frame.linesize[2];
        for (unsigned x = 0; x < dimension / 2; x += 16) {
            const auto ub = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u + x));
            const auto vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + x));
            _mm_stream_si128(reinterpret_cast<__m128i*>(out + 2 * x), _mm_unpacklo_epi8(ub, vb));
            _mm_stream_si128(reinterpret_cast<__m128i*>(out + 2 * x + 16), _mm_unpackhi_epi8(ub, vb));
        }
    }
    _mm_sfence(); // Complete non-temporal stores before publishing the slot.
#endif
}

void decode(const char* source, int track, const std::vector<std::pair<int, int>>& ranges, hybrid::Mapping& ring) {
    AVFormatContext* format = nullptr;
    check(avformat_open_input(&format, source, nullptr, nullptr), "open X5 INSV");
    const auto close_format = [](AVFormatContext* value) { avformat_close_input(&value); };
    const std::unique_ptr<AVFormatContext, decltype(close_format)> input(format, close_format);
    if (track < 0 || static_cast<unsigned>(track) >= format->nb_streams) throw std::runtime_error("Missing X5 source track");
    const auto* stream = format->streams[track];
    if (stream->codecpar->codec_id != AV_CODEC_ID_HEVC || stream->time_base.num != 1 || stream->time_base.den != 60000) {
        throw std::runtime_error("Unexpected X5 HEVC codec or time base");
    }
    for (unsigned i = 0; i < format->nb_streams; ++i) {
        if (i != static_cast<unsigned>(track)) format->streams[i]->discard = AVDISCARD_ALL;
    }

    const auto* decoder = avcodec_find_decoder(AV_CODEC_ID_HEVC);
#ifdef X5_PLANAR_RING
    PlanarPool pool;
    if (!decoder || !(decoder->capabilities & AV_CODEC_CAP_DR1))
        throw std::runtime_error("The HEVC decoder does not support external buffers");
#endif
    const auto free_codec = [](AVCodecContext* value) { avcodec_free_context(&value); };
    const std::unique_ptr<AVCodecContext, decltype(free_codec)> codec(avcodec_alloc_context3(decoder), free_codec);
    const auto free_packet = [](AVPacket* value) { av_packet_free(&value); };
    const std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
    const auto free_frame = [](AVFrame* value) { av_frame_free(&value); };
    const std::unique_ptr<AVFrame, decltype(free_frame)> frame(av_frame_alloc(), free_frame);
    if (!decoder || !codec || !packet || !frame) throw std::runtime_error("Could not allocate CPU HEVC decoder");
    check(avcodec_parameters_to_context(codec.get(), stream->codecpar), "configure CPU decoder");
    codec->thread_count = 8;
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        const int available = CPU_COUNT(&allowed);
        if (available > 0 && available < codec->thread_count) codec->thread_count = available;
    }
    codec->pkt_timebase = stream->time_base;
#ifdef X5_PLANAR_RING
    codec->opaque = &pool;
    codec->get_buffer2 = PlanarPool::allocate;
    std::puts("X5_PLANAR_RING");
#endif
    check(avcodec_open2(codec.get(), decoder, nullptr), "start CPU decoder");
    std::uint32_t produced = 0;

    using Clock = std::chrono::steady_clock;
    using Ns = std::chrono::nanoseconds;
    for (const auto& [first, count] : ranges) {
        const auto start = Clock::now();
        Clock::duration blocked{}, packing{};
        const int end = first + count;
        int expected = first;
#ifdef X5_PLANAR_RING
        int sent = first;
#endif
        auto consider_frames = [&] {
            while (expected < end) {
                const int status = avcodec_receive_frame(codec.get(), frame.get());
                if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) break;
                check(status, "receive CPU decoded frame");
                if (frame->best_effort_timestamp >= first * 1001LL) {
                    auto& state = ring.state();
#ifdef X5_PLANAR_RING
                    const auto before_pack = Clock::now();
                    pool.retain(*frame, produced);
#else
                    const auto before_wait = Clock::now();
                    wait_for_slot(state, produced);
                    const auto before_pack = Clock::now();
                    blocked += before_pack - before_wait;
#endif
                    pack(ring.slot(produced), *frame, expected++);
                    hybrid::set(state.produced, ++produced);
                    packing += Clock::now() - before_pack;
                }
                av_frame_unref(frame.get());
            }
        };
        check(av_seek_frame(format, track, first * 1001LL, AVSEEK_FLAG_BACKWARD), "seek to X5 GOP");
        avcodec_flush_buffers(codec.get());
        bool first_packet = true;
        while (expected < end) {
            const int status = av_read_frame(format, packet.get());
            if (status == AVERROR_EOF) break;
            check(status, "read X5 HEVC packet");
            if (packet->stream_index == track) {
                if (packet->pts >= end * 1001LL) {
                    av_packet_unref(packet.get());
                    break;
                }
                if (first_packet && (!(packet->flags & AV_PKT_FLAG_KEY) || packet->pts != first * 1001LL)) {
                    throw std::runtime_error("Software decoder seek did not land on the requested X5 GOP");
                }
                first_packet = false;
#ifdef X5_PLANAR_RING
                const auto before_wait = Clock::now();
                wait_for_slot(ring.state(), pool.next);
                blocked += Clock::now() - before_wait;
                pool.reserve(ring, packet->pts, sent++);
#endif
                check(avcodec_send_packet(codec.get(), packet.get()), "send CPU HEVC packet");
                consider_frames();
            }
            av_packet_unref(packet.get());
        }
        if (expected < end) {
            check(avcodec_send_packet(codec.get(), nullptr), "drain CPU HEVC decoder");
            consider_frames();
        }
        if (expected != end) throw std::runtime_error("Incomplete software-decoded X5 GOP");
        const auto ns = [](Clock::duration duration) -> long long {
            return std::chrono::duration_cast<Ns>(duration).count();
        };
        std::printf("X5_WINDOW {\"track\":%d,\"first\":%d,\"count\":%d,\"threads\":%d,"
                    "\"elapsedNs\":%lld,\"ringFullNs\":%lld,\"packPublishNs\":%lld}\n",
                    track, first, count, codec->thread_count, ns(Clock::now() - start), ns(blocked), ns(packing));
    }
    hybrid::set(ring.state().status, hybrid::finished);
    hybrid::set(ring.state().produced, produced);
    std::printf("Software track %d produced %u frames\n", track, produced);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 6 || argc % 2 != 0) throw std::runtime_error("usage: cpu_decode source track ring first count [...]");
    const int track = std::stoi(argv[2]);
    if (track != 0 && track != 1) throw std::runtime_error("Expected X5 lens track 0 or 1");
    std::vector<std::pair<int, int>> ranges;
    int previous_end = 0;
    for (int i = 4; i < argc; i += 2) {
        const int first = std::stoi(argv[i]);
        const int count = std::stoi(argv[i + 1]);
        if (first < previous_end || first >= 12084 || count < 1 || count > 12084 - first) {
            throw std::runtime_error("Invalid X5 software decode window");
        }
        ranges.emplace_back(first, count);
        previous_end = first + count;
    }
    hybrid::Mapping ring(argv[3], true);
    try {
        decode(argv[1], track, ranges, ring);
    } catch (...) {
        hybrid::set(ring.state().status, hybrid::failed);
        hybrid::set(ring.state().produced, hybrid::load(ring.state().produced));
        throw;
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "X5 CPU decode: %s\n", error.what());
    return 1;
}
