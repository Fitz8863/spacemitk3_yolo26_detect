#pragma once

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

struct DecodedFrame {
    AVFrame* frame = nullptr;  // AVFrame reference owned by caller until release()
    int width = 0;
    int height = 0;
    int pixel_format = AV_PIX_FMT_NONE;
};

class FfmpegMjpegCamera {
public:
    FfmpegMjpegCamera() = default;
    ~FfmpegMjpegCamera();
    FfmpegMjpegCamera(const FfmpegMjpegCamera&) = delete;

    bool open(int camera_index, const std::string& device, int width, int height,
              int fps, int buffer_count = 1, int focus = 0, int zoom = 181);
    bool read(DecodedFrame& out, int timeout_ms = 100);
    bool copyToSoftware(const DecodedFrame& frame, AVFrame* software_frame) const;
    void release(DecodedFrame& frame);
    void close();
    bool isOpen() const { return format_ctx_ && codec_ctx_ && decode_frame_; }
    const std::string& device() const { return device_; }
    const char* decoderName() const { return decoder_ ? decoder_->name : ""; }

private:
    bool configureV4l2();
    void captureLoop();
    bool receiveDecodedFrames();
    static std::string errorString(int err);

    AVFormatContext* format_ctx_ = nullptr;
    AVCodecContext* codec_ctx_ = nullptr;
    const AVCodec* decoder_ = nullptr;
    AVPacket* packet_ = nullptr;
    AVFrame* decode_frame_ = nullptr;
    AVFrame* latest_frame_ = nullptr;
    std::string device_;
    int width_ = 0;
    int height_ = 0;
    int fps_ = 0;
    int buffer_count_ = 1;
    int focus_ = 0;
    int zoom_ = 181;
    int video_stream_index_ = -1;

    mutable std::mutex mutex_;
    std::condition_variable frame_cv_;
    std::thread capture_thread_;
    bool stop_requested_ = false;
    bool capture_done_ = false;
    bool capture_error_ = false;
    uint64_t latest_sequence_ = 0;
    uint64_t last_read_sequence_ = 0;
};
