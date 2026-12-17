// Probe X5 NVDEC and feed mapped luma into the SDK-equivalent CUDA seam sampler.
#include <cuda.h>
#include <ffnvcodec/dynlink_nvcuvid.h>
#include <openssl/sha.h>

#include "render_stitch.cuh"
#include "seam_luma_chunk.hpp"
#include "seam_luma_stream.hpp"

#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" {
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>

tcuvidCreateVideoParser cuvidCreateVideoParser;
tcuvidParseVideoData cuvidParseVideoData;
tcuvidDestroyVideoParser cuvidDestroyVideoParser;
tcuvidCreateDecoder cuvidCreateDecoder;
tcuvidDecodePicture cuvidDecodePicture;
tcuvidDestroyDecoder cuvidDestroyDecoder;
tcuvidGetDecodeStatus cuvidGetDecodeStatus;
tcuvidMapVideoFrame64 cuvidMapVideoFrame64;
tcuvidUnmapVideoFrame64 cuvidUnmapVideoFrame64;
}

namespace {
constexpr unsigned dimension = 2880;
constexpr unsigned frames = 12084;
constexpr auto clock_rate = 60000;
constexpr auto frame_ticks = 1001;

struct Window {
    unsigned first = 0, count = frames;
};

void check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* error = nullptr;
    cuGetErrorName(status, &error);
    throw std::runtime_error(std::string(operation) + ": " + (error ? error : "unknown CUDA status"));
}

void check(int status, const char* operation) {
    if (status >= 0) return;
    char error[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(status, error, sizeof(error));
    throw std::runtime_error(std::string(operation) + ": " + error);
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

[[noreturn]] void file_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

class SeamArchive {
    std::string path_, temporary_;
    int file_;

public:
    SeamArchive(const char* path, unsigned count) : path_(path), temporary_(path_ + ".partial"),
        file_(open(temporary_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600)) {
        if (file_ < 0) file_error("open seam archive");
        if (ftruncate(file_, static_cast<off_t>(count) * 2 * x5::seam_pixels)) {
            const auto error = errno;
            close(file_);
            unlink(temporary_.c_str());
            throw std::system_error(error, std::generic_category(), "size seam archive");
        }
    }

    ~SeamArchive() {
        if (file_ >= 0) close(file_);
        unlink(temporary_.c_str());
    }

    void write(unsigned ordinal, unsigned side, const unsigned char* pixels) const {
        auto offset = (static_cast<off_t>(ordinal) * 2 + side) * x5::seam_pixels;
        size_t left = x5::seam_pixels;
        while (left) {
            const auto size = pwrite(file_, pixels, left, offset);
            if (size < 0 && errno == EINTR) continue;
            if (size < 0) file_error("write seam archive");
            if (size == 0) throw std::runtime_error("Empty write to seam archive");
            offset += size;
            pixels += size;
            left -= size;
        }
    }

    void finish() {
        const auto status = close(file_);
        file_ = -1;
        if (status) file_error("close seam archive");
        if (link(temporary_.c_str(), path_.c_str())) file_error("publish seam archive");
    }
};

class SeamSampler {
    const SeamArchive* archive_;
    const x5::SeamChunk* chunk_;
    unsigned side_;
    int pipe_ = -1;
    int pipe_capacity_ = 0;
    float2* map_{};
    unsigned char* result_{};
    unsigned char* host_{};
    cudaStream_t stream_{};

public:
    SeamSampler(const SeamArchive* archive, const x5::SeamChunk* chunk, unsigned side)
        : archive_(archive), chunk_(chunk), side_(side) {
        static_assert(x5::seam_pixels == x5::seam_strip_bytes);
    }

    ~SeamSampler() {
        if (stream_) cudaStreamSynchronize(stream_);
        if (host_) cudaFreeHost(host_);
        if (result_) cudaFree(result_);
        if (map_) cudaFree(map_);
        if (stream_) cudaStreamDestroy(stream_);
        if (pipe_ >= 0) close(pipe_);
    }

    void configure(const char* path, const char* fifo, unsigned requested_capacity) {
        std::vector<float2> values(x5::seam_pixels);
        const auto bytes = values.size() * sizeof(float2);
        std::ifstream file(path, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(values.data()), bytes) || file.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error(std::string("Expected a 60x1080 float2 seam map: ") + path);
        }
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create seam sampling stream");
        check(cudaMalloc(&map_, bytes), "allocate CUDA seam map");
        check(cudaMemcpy(map_, values.data(), bytes, cudaMemcpyHostToDevice), "upload CUDA seam map");
        check(cudaMalloc(&result_, x5::seam_pixels), "allocate CUDA seam band");
        check(cudaMallocHost(&host_, x5::seam_pixels), "allocate host seam band");
        if (fifo) {
            pipe_ = open(fifo, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
            if (pipe_ < 0) file_error("open seam luma pipe");
            struct stat status{};
            if (fstat(pipe_, &status)) file_error("inspect seam luma pipe");
            if (!S_ISFIFO(status.st_mode)) throw std::runtime_error("Seam luma output must be a FIFO");
            if (requested_capacity && fcntl(pipe_, F_SETPIPE_SZ, static_cast<int>(requested_capacity)) < 0 && errno != EPERM) {
                file_error("set seam luma pipe capacity");
            }
            pipe_capacity_ = fcntl(pipe_, F_GETPIPE_SZ);
            if (pipe_capacity_ < 0) file_error("read seam luma pipe capacity");
        }
    }

    cudaStream_t stream() const { return stream_; }
    int pipe_capacity() const { return pipe_capacity_; }

    void sample(CUdeviceptr luma, unsigned pitch) {
        const x5::PitchedSeamLuma input{reinterpret_cast<const unsigned char*>(luma), static_cast<int>(pitch), map_};
        check(x5::sample_seam_luma(input, nullptr, result_, stream_), "sample mapped NVDEC luma");
        check(cudaMemcpyAsync(host_, result_, x5::seam_pixels, cudaMemcpyDeviceToHost, stream_), "read seam luma");
        check(cudaStreamSynchronize(stream_), "wait for seam sampling before unmapping");
    }

    void publish(unsigned ordinal, std::int64_t pts) {
        if (archive_) {
            archive_->write(ordinal, side_, host_);
        } else if (chunk_) {
            chunk_->write(ordinal, side_, pts, host_);
        } else {
            const x5::SeamStripHeader header{pts, side_, 0};
            write_pipe(&header, sizeof(header));
            write_pipe(host_, x5::seam_pixels);
        }
    }

private:
    void write_pipe(const void* buffer, size_t left) const {
        auto* data = static_cast<const unsigned char*>(buffer);
        while (left) {
            const auto size = write(pipe_, data, left);
            if (size < 0 && errno == EINTR) continue;
            if (size < 0) file_error("write seam luma pipe");
            if (!size) throw std::runtime_error("Empty write to seam luma pipe");
            data += size;
            left -= size;
        }
    }
};

bool sample(unsigned ordinal) {
    return ordinal == 0 || ordinal == 6000 || ordinal == frames - 1;
}

struct Result {
    unsigned decoded = 0, displayed = 0, mapped = 0;
    unsigned mapping_peak = 0;
    int pipe_capacity = 0;
    std::map<unsigned, std::array<unsigned char, SHA256_DIGEST_LENGTH>> digests;
};

class Decoder {
    CUvideoparser parser_{};
    CUvideodecoder decoder_{};
    bool map_all_;
    Window window_;
    SeamSampler* seam_;
    CUcontext mapping_context_;
    std::exception_ptr callback_error_;
    Result result_;
    std::map<int, CUVIDPARSERDISPINFO> latest_;
    std::vector<unsigned char> pixels_;
    std::mutex mapping_mutex_;
    std::condition_variable mapping_ready_;
    std::deque<CUVIDPARSERDISPINFO> mapping_queue_;
    std::vector<unsigned char> mapping_surfaces_;
    std::exception_ptr mapping_error_;
    bool mapping_closed_ = false;
    std::thread mapper_;

    template <typename Function>
    int callback(Function fn) noexcept {
        try { return fn(); }
        catch (...) {
            callback_error_ = std::current_exception();
            return 0;
        }
    }

    int sequence(const CUVIDEOFORMAT& format) {
        if (format.codec != cudaVideoCodec_HEVC || format.chroma_format != cudaVideoChromaFormat_420 ||
            format.bit_depth_luma_minus8 || format.bit_depth_chroma_minus8 || !format.progressive_sequence ||
            format.coded_width != dimension || format.coded_height != dimension ||
            format.display_area.left != 0 || format.display_area.top != 0 ||
            format.display_area.right != dimension || format.display_area.bottom != dimension ||
            !format.min_num_decode_surfaces || decoder_) {
            throw std::runtime_error("Unsupported X5 decode sequence or midstream format change");
        }
        CUVIDDECODECREATEINFO settings{};
        settings.ulWidth = settings.ulTargetWidth = dimension;
        settings.ulHeight = settings.ulTargetHeight = dimension;
        settings.ulNumDecodeSurfaces = format.min_num_decode_surfaces + (mapping_context_ ? 4 : 0);
        settings.CodecType = format.codec;
        settings.ChromaFormat = format.chroma_format;
        settings.OutputFormat = cudaVideoSurfaceFormat_NV12;
        settings.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
        settings.ulNumOutputSurfaces = 2;
        settings.ulCreationFlags = cudaVideoCreate_PreferCUVID;
        check(cuvidCreateDecoder(&decoder_, &settings), "create HEVC decoder");
        if (mapping_context_) {
            mapping_surfaces_.resize(settings.ulNumDecodeSurfaces);
            mapper_ = std::thread(&Decoder::map_pending, this);
        }
        return settings.ulNumDecodeSurfaces;
    }

    void map(CUVIDPARSERDISPINFO picture, bool digest, bool check_status = false) {
        CUVIDPROCPARAMS params{};
        params.progressive_frame = picture.progressive_frame;
        params.top_field_first = picture.top_field_first;
        params.unpaired_field = picture.repeat_first_field < 0;
        if (seam_) params.output_stream = seam_->stream();
        unsigned long long mapped;
        unsigned pitch;
        check(cuvidMapVideoFrame64(decoder_, picture.picture_index, &mapped, &pitch, &params), "map NVDEC frame");
        ++result_.mapped;
        try {
            if (check_status) {
                CUVIDGETDECODESTATUS status{};
                check(cuvidGetDecodeStatus(decoder_, picture.picture_index, &status), "query final decode surface");
                if (status.decodeStatus != cuvidDecodeStatus_Success) {
                    throw std::runtime_error("Final NVDEC surface did not finish successfully");
                }
            }
            if (seam_) {
                seam_->sample(mapped, pitch);
            } else if (digest) {
                CUDA_MEMCPY2D copy{};
                copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                copy.srcDevice = mapped;
                copy.srcPitch = pitch;
                copy.dstMemoryType = CU_MEMORYTYPE_HOST;
                copy.dstHost = pixels_.data();
                copy.dstPitch = copy.WidthInBytes = dimension;
                copy.Height = dimension * 3 / 2;
                check(cuMemcpy2D(&copy), "read valid NV12 pixels");
                auto& hash = result_.digests[picture.timestamp / frame_ticks];
                if (!SHA256(pixels_.data(), pixels_.size(), hash.data())) throw std::runtime_error("compute SHA-256");
            }
        } catch (...) {
            cuvidUnmapVideoFrame64(decoder_, mapped);
            throw;
        }
        check(cuvidUnmapVideoFrame64(decoder_, mapped), "unmap NVDEC frame");
    }

    void publish_seam(const CUVIDPARSERDISPINFO& picture) {
        seam_->publish(picture.timestamp / frame_ticks - window_.first, picture.timestamp);
    }

    void check_mapping_surface(int index) const {
        if (index < 0 || static_cast<size_t>(index) >= mapping_surfaces_.size()) {
            throw std::runtime_error("NVDEC picture index outside decode surface pool");
        }
    }

    void wait_for_mapping(int index) {
        check_mapping_surface(index);
        std::unique_lock lock(mapping_mutex_);
        mapping_ready_.wait(lock, [&] { return mapping_error_ || !mapping_surfaces_[index]; });
        if (mapping_error_) std::rethrow_exception(mapping_error_);
    }

    void queue_mapping(const CUVIDPARSERDISPINFO& picture) {
        const int index = picture.picture_index;
        check_mapping_surface(index);
        {
            std::lock_guard lock(mapping_mutex_);
            if (mapping_error_) std::rethrow_exception(mapping_error_);
            if (mapping_surfaces_[index]) throw std::runtime_error("NVDEC queued the same surface twice");
            mapping_queue_.push_back(picture);
            mapping_surfaces_[index] = 1;
            if (mapping_queue_.size() > result_.mapping_peak) result_.mapping_peak = mapping_queue_.size();
        }
        mapping_ready_.notify_one();
    }

    void map_pending() noexcept {
        try {
            check(cuCtxSetCurrent(mapping_context_), "activate CUDA mapping context");
            for (;;) {
                CUVIDPARSERDISPINFO picture;
                {
                    std::unique_lock lock(mapping_mutex_);
                    mapping_ready_.wait(lock, [&] { return mapping_closed_ || !mapping_queue_.empty(); });
                    if (mapping_queue_.empty()) return;
                    picture = mapping_queue_.front();
                    mapping_queue_.pop_front();
                }
                map(picture, false);
                {
                    std::lock_guard lock(mapping_mutex_);
                    mapping_surfaces_[picture.picture_index] = 0;
                }
                mapping_ready_.notify_one();
                // The CUDA read is done. Publishing can wait for the reader
                // while the decoder reuses the released input surface.
                publish_seam(picture);
            }
        } catch (...) {
            {
                std::lock_guard lock(mapping_mutex_);
                mapping_error_ = std::current_exception();
            }
            mapping_ready_.notify_all();
        }
    }

    void join_mapper(bool discard_pending) {
        if (!mapper_.joinable()) return;
        {
            std::lock_guard lock(mapping_mutex_);
            mapping_closed_ = true;
            if (discard_pending) mapping_queue_.clear();
        }
        mapping_ready_.notify_one();
        mapper_.join();
    }

public:
    Decoder(bool map_all, Window window, SeamSampler* seam, CUcontext mapping_context)
        : map_all_(map_all), window_(window), seam_(seam), mapping_context_(mapping_context),
        pixels_(seam ? 0 : dimension * dimension * 3 / 2) {
        if (seam_) result_.pipe_capacity = seam_->pipe_capacity();
        CUVIDPARSERPARAMS settings{};
        settings.CodecType = cudaVideoCodec_HEVC;
        settings.ulMaxNumDecodeSurfaces = 1; // use the SPS value returned by the sequence callback
        settings.ulClockRate = clock_rate;
        settings.ulMaxDisplayDelay = 2;
        settings.pUserData = this;
        settings.pfnSequenceCallback = [](void* opaque, CUVIDEOFORMAT* format) {
            auto& self = *static_cast<Decoder*>(opaque);
            return self.callback([&] { return self.sequence(*format); });
        };
        settings.pfnDecodePicture = [](void* opaque, CUVIDPICPARAMS* picture) {
            auto& self = *static_cast<Decoder*>(opaque);
            return self.callback([&] {
                if (self.mapping_context_) self.wait_for_mapping(picture->CurrPicIdx);
                check(cuvidDecodePicture(self.decoder_, picture), "submit HEVC picture");
                ++self.result_.decoded;
                return 1;
            });
        };
        settings.pfnDisplayPicture = [](void* opaque, CUVIDPARSERDISPINFO* picture) {
            auto& self = *static_cast<Decoder*>(opaque);
            return self.callback([&] {
                const auto ordinal = self.window_.first + self.result_.displayed++;
                if (!picture->progressive_frame || picture->timestamp != static_cast<std::int64_t>(ordinal) * frame_ticks) {
                    throw std::runtime_error("Unexpected display field or HEVC source PTS");
                }
                if (self.mapping_context_) {
                    self.queue_mapping(*picture);
                } else if (self.map_all_ || sample(ordinal)) {
                    self.map(*picture, sample(ordinal));
                    if (self.seam_) self.publish_seam(*picture);
                }
                if (!self.map_all_) self.latest_[picture->picture_index] = *picture;
                return 1;
            });
        };
        check(cuvidCreateVideoParser(&parser_, &settings), "create HEVC parser");
    }

    ~Decoder() {
        join_mapper(true);
        cuvidDestroyVideoParser(parser_);
        if (decoder_) cuvidDestroyDecoder(decoder_);
    }

    void submit(CUVIDSOURCEDATAPACKET packet) {
        const auto status = cuvidParseVideoData(parser_, &packet);
        if (callback_error_) std::rethrow_exception(callback_error_);
        check(status, "parse HEVC packet");
    }

    Result finish() {
        CUVIDSOURCEDATAPACKET end{};
        end.flags = CUVID_PKT_ENDOFSTREAM;
        submit(end);
        join_mapper(false);
        if (mapping_error_) std::rethrow_exception(mapping_error_);
        if (!map_all_) {
            for (const auto& entry : latest_) map(entry.second, false, true);
        }
        if (result_.displayed != window_.count || result_.decoded != window_.count ||
            (!seam_ && result_.digests.size() != 3) || (seam_ && result_.mapped != window_.count)) {
            throw std::runtime_error("Incomplete NVDEC decode or display coverage");
        }
        return result_;
    }
};

Result decode(const char* source, CUcontext context, unsigned track, bool map_all, Window window,
              const SeamArchive* archive, const x5::SeamChunk* chunk, const char* map_path,
              const char* fifo, unsigned pipe_capacity, bool overlap_map) {
    check(cuCtxSetCurrent(context), "activate CUDA context");
    AVFormatContext* input = nullptr;
    check(avformat_open_input(&input, source, nullptr, nullptr), "open X5 INSV");
    const auto close = [](AVFormatContext* value) { avformat_close_input(&value); };
    const std::unique_ptr<AVFormatContext, decltype(close)> format(input, close);
    if (track >= format->nb_streams) throw std::runtime_error("Missing X5 video track");
    const auto* video = format->streams[track];
    if (video->codecpar->codec_id != AV_CODEC_ID_HEVC || video->time_base.num != 1 || video->time_base.den != clock_rate) {
        throw std::runtime_error("Expected a 1/60000 HEVC track");
    }
    for (unsigned i = 0; i < format->nb_streams; ++i) {
        if (i != track) format->streams[i]->discard = AVDISCARD_ALL;
    }
    if (window.first) {
        check(av_seek_frame(format.get(), track, static_cast<std::int64_t>(window.first) * frame_ticks, AVSEEK_FLAG_BACKWARD),
              "seek to the shared X5 GOP");
    }
    AVBSFContext* filter = nullptr;
    const auto* annexb = av_bsf_get_by_name("hevc_mp4toannexb");
    if (!annexb) throw std::runtime_error("Missing HEVC Annex B filter");
    check(av_bsf_alloc(annexb, &filter), "allocate HEVC bitstream filter");
    const auto free_filter = [](AVBSFContext* value) { av_bsf_free(&value); };
    const std::unique_ptr<AVBSFContext, decltype(free_filter)> bsf(filter, free_filter);
    check(avcodec_parameters_copy(bsf->par_in, video->codecpar), "copy HEVC parameters");
    bsf->time_base_in = video->time_base;
    check(av_bsf_init(bsf.get()), "initialize HEVC bitstream filter");
    const auto free_packet = [](AVPacket* value) { av_packet_free(&value); };
    const std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
    if (!packet) throw std::runtime_error("allocate HEVC packet");
    std::unique_ptr<SeamSampler> seam;
    if (archive || chunk || fifo) {
        // This sample orders its HEVC tracks as right, then left.
        seam = std::make_unique<SeamSampler>(archive, chunk, 1 - track);
        seam->configure(map_path, fifo, pipe_capacity);
    }
    Decoder decoder(map_all, window, seam.get(), overlap_map ? context : nullptr);
    auto drain = [&] {
        int status;
        while ((status = av_bsf_receive_packet(bsf.get(), packet.get())) == 0) {
            CUVIDSOURCEDATAPACKET data{};
            if (packet->pts == AV_NOPTS_VALUE) throw std::runtime_error("HEVC packet lacks a PTS");
            data.flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;
            data.payload = packet->data;
            data.payload_size = packet->size;
            data.timestamp = packet->pts;
            decoder.submit(data);
            av_packet_unref(packet.get());
        }
        if (status != AVERROR(EAGAIN) && status != AVERROR_EOF) check(status, "receive HEVC packet");
    };
    unsigned consumed = 0;
    int status = 0;
    while (consumed < window.count && (status = av_read_frame(format.get(), packet.get())) == 0) {
        if (static_cast<unsigned>(packet->stream_index) == track) {
            if (packet->pts != static_cast<std::int64_t>(window.first + consumed) * frame_ticks ||
                (consumed == 0 && !(packet->flags & AV_PKT_FLAG_KEY))) {
                throw std::runtime_error("Unexpected packet PTS or window did not start at an HEVC sync sample");
            }
            check(av_bsf_send_packet(bsf.get(), packet.get()), "send HEVC packet to bitstream filter");
            drain();
            ++consumed;
        }
        av_packet_unref(packet.get());
    }
    if (status != AVERROR_EOF) check(status, "read INSV packet");
    if (consumed != window.count) throw std::runtime_error("Incomplete source packet window");
    check(av_bsf_send_packet(bsf.get(), nullptr), "flush bitstream filter");
    drain();
    return decoder.finish();
}

unsigned argument(const char* value) {
    unsigned parsed;
    const auto size = std::char_traits<char>::length(value);
    const auto result = std::from_chars(value, value + size, parsed);
    if (result.ec != std::errc{} || result.ptr != value + size) throw std::runtime_error("Expected a source frame number");
    return parsed;
}
}

int main(int argc, char** argv) try {
    bool overlap_map = false;
    int single_track = -1;
    for (; argc > 3; --argc) {
        const std::string_view option = argv[argc - 1];
        if (option == "--overlap-map" && !overlap_map) {
            overlap_map = true;
        } else if ((option == "--left-only" || option == "--right-only") && single_track == -1) {
            single_track = option == "--left-only" ? 1 : 0;
        } else {
            break;
        }
    }
    const auto mode = argc >= 3 ? std::string(argv[2]) : "";
    const bool pipes = mode == "seam-pipes";
    const bool extract = mode == "seam-luma" || mode == "seam-chunk" || pipes;
    if ((pipes && argc != 9 && argc != 10) || (!pipes && extract && argc != 8) ||
        (!extract && (overlap_map || argc != 3 || (mode != "map-all" && mode != "map-samples"))) ||
        (single_track != -1 && mode != "seam-chunk")) {
        std::fprintf(stderr, "Usage: %s X5.insv {map-all|map-samples}\n"
                             "       %s X5.insv {seam-luma|seam-chunk} FIRST COUNT LEFT_MAP RIGHT_MAP ARCHIVE [--overlap-map]\n"
                             "       %s X5.insv seam-pipes FIRST COUNT LEFT_MAP RIGHT_MAP LEFT_FIFO RIGHT_FIFO [PIPE_BYTES] [--overlap-map]\n"
                             "       seam-chunk also accepts --left-only or --right-only\n",
                     argv[0], argv[0], argv[0]);
        return 2;
    }
    const Window window = extract ? Window{argument(argv[3]), argument(argv[4])} : Window{};
    if (window.first >= frames || !window.count || window.count > frames - window.first) {
        throw std::runtime_error("Invalid source frame window");
    }
    const auto pipe_capacity = pipes && argc == 10 ? argument(argv[9]) : 0;
    if (pipe_capacity > std::numeric_limits<int>::max()) throw std::runtime_error("FIFO capacity is too large");
    const bool map_all = mode == "map-all" || extract;
    check(cuInit(0), "initialize CUDA");
    CUdevice device;
    CUcontext context;
    check(cuDeviceGet(&device, 0), "select CUDA device");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary CUDA context");
    auto archive = mode == "seam-luma" ? std::make_unique<SeamArchive>(argv[7], window.count) : nullptr;
    auto chunk = mode == "seam-chunk" ? std::make_unique<x5::SeamChunk>(argv[7], window.count) : nullptr;
    auto start = std::chrono::steady_clock::now();
    std::array<std::future<Result>, 2> decoders;
    for (unsigned track = 0; track < decoders.size(); ++track) {
        if (single_track != -1 && track != static_cast<unsigned>(single_track)) continue;
        decoders[track] = std::async(std::launch::async, decode, argv[1], context, track, map_all, window,
                                     archive.get(), chunk.get(), extract ? argv[6 - track] : nullptr,
                                     pipes ? argv[8 - track] : nullptr, pipe_capacity, overlap_map);
    }
    for (unsigned track = 0; track < decoders.size(); ++track) {
        if (!decoders[track].valid()) continue;
        const auto result = decoders[track].get();
        std::printf("track %u, decoded %u, displayed %u, mapped %u\n", track, result.decoded, result.displayed, result.mapped);
        if (result.pipe_capacity) std::printf("track %u FIFO capacity %d bytes\n", track, result.pipe_capacity);
        if (overlap_map) std::printf("track %u queued up to %u display pictures\n", track, result.mapping_peak);
        for (const auto& [ordinal, hash] : result.digests) {
            std::printf("sample %u %u %u ", track, ordinal, ordinal * frame_ticks);
            for (const auto byte : hash) std::printf("%02x", byte);
            std::putchar('\n');
        }
    }
    if (archive) archive->finish();
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    check(cuDevicePrimaryCtxRelease(device), "release CUDA context");
    std::printf("%s %.3f s, %.2f decoded %s/s\n",
                argv[2], seconds, window.count / seconds, single_track == -1 ? "frame pairs" : "lens frames");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
