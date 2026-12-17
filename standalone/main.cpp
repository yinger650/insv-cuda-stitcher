// GPU-resident dual HEVC decode -> stabilized equirectangular NV12 -> HEVC.
#include "stitch.hpp"
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/spherical.h>
#include <libavutil/stereo3d.h>
}
#include <cuda_runtime_api.h>

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <system_error>
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
void check(int result, const char* action) {
    if (result >= 0) return;
    char message[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(result, message, sizeof(message));
    throw std::runtime_error(std::string(action) + ": " + message);
}
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

template <class T, void (*release)(T**)> struct Deleter {
    void operator()(T* p) const { release(&p); }
};
template <class T, void (*release)(T**)> using Owner = std::unique_ptr<T, Deleter<T, release>>;
using Codec = Owner<AVCodecContext, avcodec_free_context>;
using Buffer = Owner<AVBufferRef, av_buffer_unref>;
using Frame = Owner<AVFrame, av_frame_free>;
using Packet = Owner<AVPacket, av_packet_free>;
using Input = Owner<AVFormatContext, avformat_close_input>;
struct CloseOutput {
    void operator()(AVFormatContext* c) const {
        if (c->pb) avio_closep(&c->pb);
        avformat_free_context(c);
    }
};

template <class T> T* valid(T* p) {
    if (!p) throw std::bad_alloc();
    return p;
}

Buffer open_gpu() {
    require(avcodec_find_encoder_by_name("hevc_nvenc"),
            "linked FFmpeg has no hevc_nvenc. Rebuild with NVIDIA-enabled FFmpeg development libraries");
    AVBufferRef* ref = nullptr;
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "primary_ctx", "1", 0);
    int ret = av_hwdevice_ctx_create(&ref, AV_HWDEVICE_TYPE_CUDA, "0", opts, 0);
    av_dict_free(&opts);
    check(ret, "create CUDA primary context");
    return Buffer(ref);
}

struct Decoder {
    AVStream* stream;
    Codec codec;
    std::deque<Frame> queue;
    Decoder(AVStream* input, AVBufferRef* gpu) : stream(input) {
        const auto* hevc = avcodec_find_decoder(AV_CODEC_ID_HEVC);
        require(hevc, "FFmpeg has no HEVC decoder");
        codec.reset(valid(avcodec_alloc_context3(hevc)));
        check(avcodec_parameters_to_context(codec.get(), input->codecpar), "read HEVC parameters");
        codec->hw_device_ctx = valid(av_buffer_ref(gpu));
        codec->pkt_timebase = input->time_base;
        codec->get_format = [](AVCodecContext*, const AVPixelFormat* formats) {
            for (; *formats != AV_PIX_FMT_NONE; ++formats)
                if (*formats == AV_PIX_FMT_CUDA) return *formats;
            return AV_PIX_FMT_NONE;
        };
        codec->thread_count = 1;
        codec->extra_hw_frames = 8;
        check(avcodec_open2(codec.get(), hevc, nullptr), "open HEVC NVDEC");
    }
    void send(const AVPacket* pkt) {
        check(avcodec_send_packet(codec.get(), pkt), "send HEVC packet");
        for (;;) {
            Frame f(valid(av_frame_alloc()));
            int ret = avcodec_receive_frame(codec.get(), f.get());
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            check(ret, "decode HEVC packet");
            require(f->format == AV_PIX_FMT_CUDA && f->hw_frames_ctx &&
                        reinterpret_cast<AVHWFramesContext*>(f->hw_frames_ctx->data)->sw_format ==
                            AV_PIX_FMT_NV12 &&
                        f->width == stream->codecpar->width && f->height == stream->codecpar->height,
                    "need two fixed-size 8-bit NV12 CUDA surfaces");
            require(queue.size() < 16, "dual tracks too far out of sync");
            queue.push_back(std::move(f));
        }
    }
};

void spherical(AVStream* stream) {
    const auto add = [&](AVPacketSideDataType type, void* p, size_t size) {
        valid(p);
#if LIBAVFORMAT_VERSION_MAJOR >= 61
        auto* par = stream->codecpar;
        if (!av_packet_side_data_add(&par->coded_side_data, &par->nb_coded_side_data, type, p, size, 0)) {
            av_free(p);
            throw std::bad_alloc();
        }
#else
        int ret = av_stream_add_side_data(stream, type, static_cast<uint8_t*>(p), size);
        if (ret < 0) {
            av_free(p);
            check(ret, "set spherical metadata");
        }
#endif
    };
    size_t bytes = 0;
    auto* sphere = valid(av_spherical_alloc(&bytes));
    sphere->projection = AV_SPHERICAL_EQUIRECTANGULAR;
    add(AV_PKT_DATA_SPHERICAL, sphere, bytes);
#if LIBAVUTIL_VERSION_MAJOR >= 59
    auto* stereo = valid(av_stereo3d_alloc_size(&bytes));
#else
    auto* stereo = valid(av_stereo3d_alloc());
    bytes = sizeof(AVStereo3D);
#endif
    stereo->type = AV_STEREO3D_2D;
    add(AV_PKT_DATA_STEREO3D, stereo, bytes);
}

struct Output {
    std::unique_ptr<AVFormatContext, CloseOutput> format;
    Codec encoder;
    AVStream *video = nullptr, *audio = nullptr;
    int64_t duration;
    Output(const char* path, AVBufferRef* gpu, AVStream* first, AVStream* second, AVStream* sound) {
        AVFormatContext* ctx = nullptr;
        check(avformat_alloc_output_context2(&ctx, nullptr, "mp4", path), "allocate MP4");
        format.reset(valid(ctx));
        const auto* nvenc = avcodec_find_encoder_by_name("hevc_nvenc");
        encoder.reset(valid(avcodec_alloc_context3(nvenc)));
        auto& e = *encoder;
        e.width = first->codecpar->width * 2;
        e.height = first->codecpar->height;
        e.pix_fmt = AV_PIX_FMT_CUDA;
        e.sw_pix_fmt = AV_PIX_FMT_NV12;
        e.time_base = first->time_base;
        e.framerate = first->avg_frame_rate;
        duration = av_rescale_q(1, av_inv_q(e.framerate), e.time_base);
        require(duration > 0, "invalid frame duration");
        require(first->codecpar->bit_rate > 0 && second->codecpar->bit_rate > 0,
                "missing source video bitrate");
        e.bit_rate = first->codecpar->bit_rate + second->codecpar->bit_rate;
        e.gop_size = 60;
        e.max_b_frames = 0;
        e.color_range = AVCOL_RANGE_JPEG;
        e.colorspace = AVCOL_SPC_BT709;
        e.color_primaries = AVCOL_PRI_BT709;
        e.color_trc = AVCOL_TRC_BT709;
        e.flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        e.hw_frames_ctx = valid(av_hwframe_ctx_alloc(gpu));
        auto* pool = reinterpret_cast<AVHWFramesContext*>(e.hw_frames_ctx->data);
        pool->format = e.pix_fmt;
        pool->sw_format = e.sw_pix_fmt;
        pool->width = e.width;
        pool->height = e.height;
        check(av_hwframe_ctx_init(e.hw_frames_ctx), "allocate NVENC CUDA frames");
        check(av_opt_set(e.priv_data, "preset", "p4", 0), "set NVENC preset");
        check(av_opt_set(e.priv_data, "rc", "vbr", 0), "set NVENC VBR");
        check(avcodec_open2(&e, nvenc, nullptr), "open NVENC");
        video = valid(avformat_new_stream(ctx, nullptr));
        check(avcodec_parameters_from_context(video->codecpar, &e), "copy HEVC parameters");
        video->codecpar->codec_tag = MKTAG('h', 'v', 'c', '1');
        video->time_base = e.time_base;
        video->avg_frame_rate = e.framerate;
        spherical(video);
        if (sound) {
            audio = valid(avformat_new_stream(ctx, nullptr));
            check(avcodec_parameters_copy(audio->codecpar, sound->codecpar), "copy AAC parameters");
            audio->time_base = sound->time_base;
        }
        ctx->strict_std_compliance = FF_COMPLIANCE_UNOFFICIAL;
        check(avio_open(&ctx->pb, path, AVIO_FLAG_WRITE), "open MP4");
        check(avformat_write_header(ctx, nullptr), "write MP4 header");
        std::cerr << e.width << "x" << e.height << " " << av_q2d(e.framerate) << " fps, HEVC " << e.bit_rate
                  << " bit/s, " << (sound ? "AAC copy" : "no audio") << "\n";
    }
    void write(AVPacket* packet, AVStream* stream, AVRational tb) {
        packet->stream_index = stream->index;
        packet->pos = -1;
        av_packet_rescale_ts(packet, tb, stream->time_base);
        check(av_interleaved_write_frame(format.get(), packet), "mux MP4 packet");
    }
    void send(AVFrame* frame) {
        check(avcodec_send_frame(encoder.get(), frame), "submit NVENC surface");
        Packet p(valid(av_packet_alloc()));
        for (;;) {
            int ret = avcodec_receive_packet(encoder.get(), p.get());
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            check(ret, "receive HEVC packet");
            if (!p->duration) p->duration = duration;
            write(p.get(), video, encoder->time_base);
        }
    }
    void finish() {
        send(nullptr);
        check(av_write_trailer(format.get()), "finalize MP4");
        check(avio_closep(&format->pb), "close MP4");
    }
};

insv::Surface surface(const AVFrame& f) {
    return {f.data[0], f.data[1], f.linesize[0], f.linesize[1]};
}

void run(const char* path, const char* dest, int64_t limit) {
    auto begin = std::chrono::steady_clock::now();
    AVFormatContext* ptr = nullptr;
    check(avformat_open_input(&ptr, path, nullptr, nullptr), "open input");
    Input input(ptr);
    check(avformat_find_stream_info(ptr, nullptr), "read track information");
    AVStream *first = nullptr, *second = nullptr, *audio = nullptr;
    for (unsigned i = 0; i < ptr->nb_streams; ++i) {
        auto* s = ptr->streams[i];
        if (s->codecpar->codec_id == AV_CODEC_ID_HEVC) {
            require(!second, "more than two HEVC streams");
            (first ? second : first) = s;
        }
        if (s->codecpar->codec_id == AV_CODEC_ID_AAC && !audio) audio = s;
    }
    require(first && second, "expected two HEVC tracks in one X5 INSV");
    int side = first->codecpar->width;
    require(side == first->codecpar->height && side == second->codecpar->width &&
                side == second->codecpar->height && side % 64 == 0 && side <= 4096 && side >= 1024,
            "expected equal square lens images, 1024..4096");
    require(!av_cmp_q(first->time_base, second->time_base) &&
                !av_cmp_q(first->avg_frame_rate, second->avg_frame_rate) && first->avg_frame_rate.num > 0 &&
                first->avg_frame_rate.den > 0,
            "different lens clocks");
    require(!first->nb_frames || !second->nb_frames || first->nb_frames == second->nb_frames,
            "different lens frame counts");
    auto rec = insv::read(path, side);
    require(!first->nb_frames || size_t(first->nb_frames) <= rec.exposure.size(),
            "fewer exposure timestamps than video frames");
    insv::Stabilizer stabilizer(rec.imu);
    std::cerr << rec.imu.size() << " IMU samples, " << rec.exposure.size() << " exposures from first frame\n";
    Buffer gpu = open_gpu();
    if (rec.reverse) std::swap(first, second);
    Decoder left(first, gpu.get()), right(second, gpu.get());
    insv::Stitcher stitch(rec, side);
    Output out(dest, gpu.get(), first, second, audio);
    int64_t count = 0, start = AV_NOPTS_VALUE;
    const auto report = [&] {
        double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::cerr << count << " pairs in " << t << " s, " << count / t << " fps\n";
    };
    const auto pair = [&] {
        while (!left.queue.empty() && !right.queue.empty() && (!limit || count < limit)) {
            auto& l = *left.queue.front();
            auto& r = *right.queue.front();
            require(l.pts != AV_NOPTS_VALUE && l.pts == r.pts, "unpaired HEVC timestamps");
            if (!count) start = l.pts;
            // Exposure index is only unambiguous on a contiguous, constant-rate track.
            require(l.pts == start + av_rescale_q(count, av_inv_q(first->avg_frame_rate), first->time_base),
                    "gap or variable frame rate in lens timestamps");
            Frame dest_frame(valid(av_frame_alloc()));
            check(av_hwframe_get_buffer(out.encoder->hw_frames_ctx, dest_frame.get(), 0),
                  "allocate output frame");
            dest_frame->pts = l.pts;
            stitch.render(surface(l), surface(r), stabilizer.at(rec, count), surface(*dest_frame));
            left.queue.pop_front();
            right.queue.pop_front();
            out.send(dest_frame.get());
            if (++count % 600 == 0) report();
        }
    };
    Packet pkt(valid(av_packet_alloc()));
    bool audio_done = !audio;
    for (;;) {
        int ret = av_read_frame(input.get(), pkt.get());
        if (ret == AVERROR_EOF) break;
        check(ret, "read INSV packet");
        if (audio && pkt->stream_index == audio->index) {
            if (limit &&
                av_compare_ts(pkt->pts, audio->time_base, limit, av_inv_q(first->avg_frame_rate)) >= 0)
                audio_done = true;
            if (!audio_done) out.write(pkt.get(), out.audio, audio->time_base);
        } else if (!limit || count < limit) {
            if (pkt->stream_index == first->index) left.send(pkt.get());
            if (pkt->stream_index == second->index) right.send(pkt.get());
            pair();
        }
        av_packet_unref(pkt.get());
        if (limit && count == limit && audio_done) break;
    }
    if (!limit || count < limit) {
        left.send(nullptr);
        right.send(nullptr);
        pair();
        require(left.queue.empty() && right.queue.empty(), "unmatched lens frame at EOF");
        require(!first->nb_frames || count == first->nb_frames, "incomplete video track");
    }
    require(count > 0, "empty video");
    out.finish();
    report();
}

// Write next to the destination. A decode or CUDA failure must not leave a
// truncated MP4 under the requested name, or clobber an existing recording.
struct PendingFile {
    std::string name;
    explicit PendingFile(const char* path) : name(std::string(path) + ".part.XXXXXX") {
        int fd = mkstemp(name.data());
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create temporary MP4");
        close(fd);
    }
    void publish(const char* path) {
        if (renameat2(AT_FDCWD, name.c_str(), AT_FDCWD, path, RENAME_NOREPLACE))
            throw std::system_error(errno, std::generic_category(), "publish MP4");
        name.clear();
    }
    ~PendingFile() {
        if (!name.empty()) unlink(name.c_str());
    }
    PendingFile(const PendingFile&) = delete;
    PendingFile& operator=(const PendingFile&) = delete;
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && !std::strcmp(argv[1], "--help")) {
            std::cout << "Usage: insv-stitch input.insv output.mp4 [--frames N]\n"
                         "X5 dual HEVC -> stabilized equirectangular HEVC, source dimensions and AAC.\n";
            return 0;
        }
        if (argc != 3 && (argc != 5 || std::strcmp(argv[3], "--frames"))) {
            std::cerr << "Usage: insv-stitch input.insv output.mp4 [--frames N]\n";
            return 2;
        }
        int64_t limit = 0;
        if (argc == 5) {
            size_t end;
            limit = std::stoll(argv[4], &end);
            require(limit > 0 && end == std::strlen(argv[4]), "expected a positive frame count");
        }
        require(!std::filesystem::exists(argv[2]), "output already exists");
        PendingFile output(argv[2]);
        run(argv[1], output.name.c_str(), limit);
        output.publish(argv[2]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "insv-stitch: " << e.what() << "\n";
        return 1;
    }
}
