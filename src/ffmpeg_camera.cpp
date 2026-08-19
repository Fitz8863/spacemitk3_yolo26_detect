#include "ffmpeg_camera.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <unistd.h>

extern "C" {
void avdevice_register_all(void);
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixfmt.h>
#include <libavutil/pixdesc.h>
}

namespace {

static enum AVPixelFormat chooseDecoderFormat(AVCodecContext*, const enum AVPixelFormat* formats) {
    bool have_nv12 = false;
    for (const enum AVPixelFormat* p = formats; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_DRM_PRIME) {
            std::cerr << "mjpeg_stcodec output format: drm_prime\n";
            return AV_PIX_FMT_DRM_PRIME;
        }
        if (*p == AV_PIX_FMT_NV12) have_nv12 = true;
    }
    if (have_nv12) {
        std::cerr << "mjpeg_stcodec DRM PRIME unavailable, output format: nv12\n";
        return AV_PIX_FMT_NV12;
    }
    std::cerr << "mjpeg_stcodec offered no supported output format\n";
    return formats[0];
}

int xioctl(int fd, unsigned long request, void* arg) {
    int rc;
    do { rc = ::ioctl(fd, request, arg); } while (rc < 0 && errno == EINTR);
    return rc;
}
}

FfmpegMjpegCamera::~FfmpegMjpegCamera() { close(); }

std::string FfmpegMjpegCamera::errorString(int err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(err, buf, sizeof(buf));
    return buf;
}

bool FfmpegMjpegCamera::configureV4l2() {
    const int fd = ::open(device_.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        std::cerr << "Cannot open camera " << device_ << ": " << std::strerror(errno)
                  << " (the user needs access to the video group)\n";
        return false;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = static_cast<__u32>(width_);
    fmt.fmt.pix.height = static_cast<__u32>(height_);
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        std::cerr << "VIDIOC_S_FMT(MJPEG " << width_ << "x" << height_ << ") failed: "
                  << std::strerror(errno) << "\n";
        ::close(fd);
        return false;
    }

    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = static_cast<__u32>(fps_);
    if (xioctl(fd, VIDIOC_S_PARM, &parm) < 0) {
        std::cerr << "VIDIOC_S_PARM(" << fps_ << " fps) failed: " << std::strerror(errno) << "\n";
        ::close(fd);
        return false;
    }

    auto set_control = [&](unsigned id, int value, const char* name) {
        if (value < 0) return true;
        v4l2_control ctl{};
        ctl.id = id;
        ctl.value = value;
        if (xioctl(fd, VIDIOC_S_CTRL, &ctl) < 0) {
            std::cerr << "Optional " << name << "=" << value << " failed: "
                      << std::strerror(errno) << "\n";
            return false;
        }
        return true;
    };

    // Match /home/heweijie/v100/ultralytics/detect.py: fixed focus at 0
    // and zoom absolute 181.  Focus auto must be disabled before setting it.
    if (focus_ >= 0 && !set_control(V4L2_CID_FOCUS_AUTO, 0, "focus_auto")) {
        ::close(fd);
        return false;
    }
    if (!set_control(V4L2_CID_FOCUS_ABSOLUTE, focus_, "focus") ||
        !set_control(V4L2_CID_ZOOM_ABSOLUTE, zoom_, "zoom")) {
        ::close(fd);
        return false;
    }

    const double actual_fps = parm.parm.capture.timeperframe.denominator > 0
        ? static_cast<double>(parm.parm.capture.timeperframe.denominator) /
          static_cast<double>(parm.parm.capture.timeperframe.numerator) : 0.0;
    std::cerr << "V4L2 negotiated " << fmt.fmt.pix.width << "x" << fmt.fmt.pix.height
              << " pixfmt=" << std::hex << fmt.fmt.pix.pixelformat << std::dec
              << " timeperframe=" << parm.parm.capture.timeperframe.numerator << "/"
              << parm.parm.capture.timeperframe.denominator << " (" << actual_fps << " fps)\n";
    ::close(fd);
    return true;
}

bool FfmpegMjpegCamera::open(int camera_index, const std::string& device, int width,
                             int height, int fps, int buffer_count, int focus, int zoom) {
    close();
    device_ = device.empty() ? ("/dev/video" + std::to_string(camera_index)) : device;
    width_ = width;
    height_ = height;
    fps_ = fps;
    buffer_count_ = buffer_count;
    focus_ = focus;
    zoom_ = zoom;

    if (width_ <= 0 || height_ <= 0 || fps_ <= 0) {
        std::cerr << "Invalid camera geometry or fps\n";
        return false;
    }
    if (!configureV4l2()) return false;

    avdevice_register_all();
    const AVInputFormat* input_format = av_find_input_format("video4linux2");
    if (!input_format) {
        std::cerr << "FFmpeg v4l2 input format is unavailable\n";
        return false;
    }

    AVDictionary* options = nullptr;
    const std::string size = std::to_string(width_) + "x" + std::to_string(height_);
    const std::string fps_text = std::to_string(fps_);
    const std::string queue = std::to_string(std::clamp(buffer_count_, 1, 2));
    av_dict_set(&options, "input_format", "mjpeg", 0);
    av_dict_set(&options, "video_size", size.c_str(), 0);
    av_dict_set(&options, "framerate", fps_text.c_str(), 0);
    // Keep the FFmpeg input queue deliberately tiny.  The capture thread below
    // continuously drains it and publishes only the newest decoded frame.
    av_dict_set(&options, "thread_queue_size", queue.c_str(), 0);

    int ret = avformat_open_input(&format_ctx_, device_.c_str(), input_format, &options);
    if (ret < 0) {
        std::cerr << "avformat_open_input(" << device_ << ") failed: " << errorString(ret) << "\n";
        av_dict_free(&options);
        close();
        return false;
    }
    av_dict_free(&options);
    format_ctx_->flags |= AVFMT_FLAG_NOBUFFER;

    ret = avformat_find_stream_info(format_ctx_, nullptr);
    if (ret < 0) {
        std::cerr << "avformat_find_stream_info failed: " << errorString(ret) << "\n";
        close();
        return false;
    }

    for (unsigned i = 0; i < format_ctx_->nb_streams; ++i) {
        if (format_ctx_->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_stream_index_ = static_cast<int>(i);
            break;
        }
    }
    if (video_stream_index_ < 0) {
        std::cerr << "No video stream found in " << device_ << "\n";
        close();
        return false;
    }

    const AVCodecParameters* codecpar = format_ctx_->streams[video_stream_index_]->codecpar;
    if (codecpar->codec_id != AV_CODEC_ID_MJPEG) {
        std::cerr << "Camera did not negotiate MJPEG; FFmpeg reports "
                  << avcodec_get_name(codecpar->codec_id) << "\n";
        close();
        return false;
    }

    decoder_ = avcodec_find_decoder_by_name("mjpeg_stcodec");
    if (!decoder_) {
        std::cerr << "K3 decoder mjpeg_stcodec is not installed; refusing software fallback\n";
        close();
        return false;
    }
    codec_ctx_ = avcodec_alloc_context3(decoder_);
    if (!codec_ctx_) {
        std::cerr << "avcodec_alloc_context3 failed\n";
        close();
        return false;
    }
    ret = avcodec_parameters_to_context(codec_ctx_, codecpar);
    if (ret < 0) {
        std::cerr << "avcodec_parameters_to_context failed: " << errorString(ret) << "\n";
        close();
        return false;
    }
    codec_ctx_->flags |= AV_CODEC_FLAG_LOW_DELAY;
    codec_ctx_->thread_count = 1;
    codec_ctx_->get_format = chooseDecoderFormat;
    ret = avcodec_open2(codec_ctx_, decoder_, nullptr);
    if (ret < 0) {
        std::cerr << "avcodec_open2(mjpeg_stcodec) failed: " << errorString(ret) << "\n";
        close();
        return false;
    }

    packet_ = av_packet_alloc();
    decode_frame_ = av_frame_alloc();
    latest_frame_ = av_frame_alloc();
    if (!packet_ || !decode_frame_ || !latest_frame_) {
        std::cerr << "FFmpeg packet/frame allocation failed\n";
        close();
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = false;
        capture_done_ = false;
        capture_error_ = false;
        latest_sequence_ = 0;
        last_read_sequence_ = 0;
    }
    std::cout << "FFmpeg camera opened: " << device_ << " " << width_ << "x" << height_
              << "@" << fps_ << " decoder=" << decoder_->name
              << " output=" << av_get_pix_fmt_name(codec_ctx_->pix_fmt)
              << " low-latency latest-frame mode\n";
    capture_thread_ = std::thread(&FfmpegMjpegCamera::captureLoop, this);
    return true;
}

bool FfmpegMjpegCamera::receiveDecodedFrames() {
    for (;;) {
        const int ret = avcodec_receive_frame(codec_ctx_, decode_frame_);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) return true;
        if (ret < 0) {
            std::cerr << "avcodec_receive_frame failed: " << errorString(ret) << "\n";
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        av_frame_unref(latest_frame_);
        if (av_frame_ref(latest_frame_, decode_frame_) < 0) {
            capture_error_ = true;
            return false;
        }
        ++latest_sequence_;
        frame_cv_.notify_all();
    }
}

void FfmpegMjpegCamera::captureLoop() {
    bool error = false;
    while (true) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_requested_) break;
        }
        int ret = av_read_frame(format_ctx_, packet_);
        if (ret == AVERROR(EAGAIN)) continue;
        if (ret == AVERROR_EOF) break;
        if (ret < 0) {
            std::cerr << "av_read_frame failed: " << errorString(ret) << "\n";
            error = true;
            break;
        }
        if (packet_->stream_index != video_stream_index_) {
            av_packet_unref(packet_);
            continue;
        }
        ret = avcodec_send_packet(codec_ctx_, packet_);
        av_packet_unref(packet_);
        if (ret < 0 && ret != AVERROR(EAGAIN)) {
            std::cerr << "avcodec_send_packet failed: " << errorString(ret) << "\n";
            error = true;
            break;
        }
        if (!receiveDecodedFrames()) {
            error = true;
            break;
        }
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        capture_done_ = true;
        capture_error_ = capture_error_ || error;
    }
    frame_cv_.notify_all();
}

bool FfmpegMjpegCamera::read(DecodedFrame& out, int timeout_ms) {
    out = {};
    std::unique_lock<std::mutex> lock(mutex_);
    const bool ready = frame_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return stop_requested_ || latest_sequence_ > last_read_sequence_ || capture_done_;
    });
    if (!ready || latest_sequence_ <= last_read_sequence_ || !latest_frame_ || !latest_frame_->data[0]) return false;

    AVFrame* copy = av_frame_alloc();
    if (!copy || av_frame_ref(copy, latest_frame_) < 0) {
        if (copy) av_frame_free(&copy);
        return false;
    }
    last_read_sequence_ = latest_sequence_;
    out.frame = copy;
    out.width = copy->width;
    out.height = copy->height;
    out.pixel_format = copy->format;
    return true;
}

bool FfmpegMjpegCamera::copyToSoftware(const DecodedFrame& decoded, AVFrame* software_frame) const {
    if (!decoded.frame || !software_frame) return false;
    av_frame_unref(software_frame);
    int ret = av_hwframe_transfer_data(software_frame, decoded.frame, 0);
    if (ret >= 0) return true;
    if (decoded.frame->format == AV_PIX_FMT_NV12) {
        ret = av_frame_ref(software_frame, decoded.frame);
        return ret >= 0;
    }
    std::cerr << "Cannot transfer decoded frame "
              << av_get_pix_fmt_name(static_cast<AVPixelFormat>(decoded.frame->format))
              << " to software: " << errorString(ret) << "\n";
    return false;
}

void FfmpegMjpegCamera::release(DecodedFrame& frame) {
    if (frame.frame) av_frame_free(&frame.frame);
    frame = {};
}

void FfmpegMjpegCamera::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
    }
    frame_cv_.notify_all();
    if (capture_thread_.joinable()) capture_thread_.join();

    if (latest_frame_) av_frame_free(&latest_frame_);
    if (decode_frame_) av_frame_free(&decode_frame_);
    if (packet_) av_packet_free(&packet_);
    if (codec_ctx_) avcodec_free_context(&codec_ctx_);
    if (format_ctx_) avformat_close_input(&format_ctx_);
    decoder_ = nullptr;
    video_stream_index_ = -1;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        capture_done_ = false;
        capture_error_ = false;
        latest_sequence_ = 0;
        last_read_sequence_ = 0;
    }
}
