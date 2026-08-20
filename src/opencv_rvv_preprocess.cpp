#include "opencv_rvv_preprocess.h"

#include <opencv2/core.hpp>
#include <opencv2/core/version.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/error.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
}

namespace {
using Clock = std::chrono::steady_clock;
constexpr uint8_t kPaddingY = 114;
constexpr uint8_t kPaddingUV = 128;
constexpr double kInv255 = 1.0 / 255.0;

struct AvFrameDeleter {
    void operator()(AVFrame* frame) const {
        if (frame) av_frame_free(&frame);
    }
};
using AvFramePtr = std::unique_ptr<AVFrame, AvFrameDeleter>;

int even_at_least_two(int value) {
    return std::max(2, value & ~1);
}

struct LetterboxGeometry {
    float scale = 1.0f;
    int resized_width = 0;
    int resized_height = 0;
    int pad_x = 0;
    int pad_y = 0;
};

LetterboxGeometry calculate_geometry(int src_width, int src_height,
                                      int dst_width, int dst_height) {
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        throw std::runtime_error("invalid preprocess dimensions");
    }
    // Same convention as the old OpenCL implementation: source pixels per
    // model pixel. For 1280x720 -> 640x640 this is 2.0 and 640x360 + pad 140.
    const float scale = std::max(src_width / static_cast<float>(dst_width),
                                 src_height / static_cast<float>(dst_height));
    const int resized_width = even_at_least_two(
        static_cast<int>(std::lround(src_width / scale)));
    const int resized_height = even_at_least_two(
        static_cast<int>(std::lround(src_height / scale)));
    return {scale, resized_width, resized_height,
            (dst_width - resized_width) / 2,
            (dst_height - resized_height) / 2};
}

void copy_plane_rows(const uint8_t* src, int src_stride,
                     cv::Mat& dst, int rows, int cols) {
    for (int y = 0; y < rows; ++y) {
        std::memcpy(dst.ptr<uint8_t>(y),
                    src + static_cast<size_t>(y) * src_stride,
                    static_cast<size_t>(cols));
    }
}
}  // namespace

struct OpenCvRvvPreprocessor::Impl {
    int out_w = 640;
    int out_h = 640;

    // Scratch buffers are reused by the single preprocessing worker. The
    // tensor itself is allocated per frame because it is held by the queue.
    cv::Mat resized_y;
    cv::Mat resized_uv;
    cv::Mat letterbox_y;
    cv::Mat letterbox_uv;
    cv::Mat source_rgb;
    cv::Mat resized_rgb;
    cv::Mat rgb;
    cv::Mat i420;
    std::array<cv::Mat, 3> rgb_planes;

    void ensure_nv12_buffers(const LetterboxGeometry& g) {
        resized_y.create(g.resized_height, g.resized_width, CV_8UC1);
        resized_uv.create(g.resized_height / 2, g.resized_width / 2, CV_8UC2);
        letterbox_y.create(out_h, out_w, CV_8UC1);
        letterbox_uv.create(out_h / 2, out_w / 2, CV_8UC2);
        rgb.create(out_h, out_w, CV_8UC3);
    }

    void ensure_rgb_buffers(int src_width, int src_height,
                            const LetterboxGeometry& g) {
        source_rgb.create(src_height, src_width, CV_8UC3);
        resized_rgb.create(g.resized_height, g.resized_width, CV_8UC3);
        rgb.create(out_h, out_w, CV_8UC3);
    }

    std::shared_ptr<std::vector<float>> rgb_to_tensor(const cv::Mat& image) {
        if (image.type() != CV_8UC3 || image.cols != out_w || image.rows != out_h) {
            throw std::runtime_error("unexpected RGB image shape in OpenCV preprocessor");
        }

        const size_t plane = static_cast<size_t>(out_w) * out_h;
        auto output = std::make_shared<std::vector<float>>(3 * plane);
        for (int c = 0; c < 3; ++c) {
            rgb_planes[c] = cv::Mat(out_h, out_w, CV_32FC1,
                                    output->data() + static_cast<size_t>(c) * plane);
        }

        // These are the same operations used by
        // projects/preprocess/opencv_opencvrvv_test. With the RVV OpenCV
        // package, resize/cvtColor/split/convertTo select its vector kernels.
        std::array<cv::Mat, 3> channels;
        cv::split(image, channels.data());
        for (int c = 0; c < 3; ++c) {
            channels[c].convertTo(rgb_planes[c], CV_32F, kInv255, 0.0);
        }
        return output;
    }

    std::shared_ptr<std::vector<float>> preprocess_nv12(
        const AVFrame* frame, const LetterboxGeometry& g) {
        if (!frame->data[0] || !frame->data[1]) {
            throw std::runtime_error("NV12 frame has missing plane data");
        }
        if ((frame->width & 1) || (frame->height & 1)) {
            throw std::runtime_error("NV12 frame dimensions must be even");
        }

        const cv::Mat y(frame->height, frame->width, CV_8UC1,
                        frame->data[0], frame->linesize[0]);
        const cv::Mat uv(frame->height / 2, frame->width / 2, CV_8UC2,
                         frame->data[1], frame->linesize[1]);
        ensure_nv12_buffers(g);

        // NV12 -> resize Y/UV separately -> letterbox -> RGB. This follows
        // the reference OpenCV-RVV benchmark and avoids converting a full
        // camera-resolution frame to RGB before resizing.
        cv::resize(y, resized_y, resized_y.size(), 0.0, 0.0, cv::INTER_LINEAR);
        cv::resize(uv, resized_uv, resized_uv.size(), 0.0, 0.0, cv::INTER_LINEAR);

        if ((g.pad_x & 1) || (g.pad_y & 1)) {
            throw std::runtime_error("NV12 letterbox offset must be even");
        }
        letterbox_y.setTo(cv::Scalar(kPaddingY));
        letterbox_uv.setTo(cv::Scalar(kPaddingUV, kPaddingUV));
        resized_y.copyTo(letterbox_y(cv::Rect(g.pad_x, g.pad_y,
                                               g.resized_width, g.resized_height)));
        resized_uv.copyTo(letterbox_uv(cv::Rect(g.pad_x / 2, g.pad_y / 2,
                                                 g.resized_width / 2,
                                                 g.resized_height / 2)));
        cv::cvtColorTwoPlane(letterbox_y, letterbox_uv, rgb,
                             cv::COLOR_YUV2RGB_NV12);
        return rgb_to_tensor(rgb);
    }

    std::shared_ptr<std::vector<float>> preprocess_yuv420p(
        const AVFrame* frame, const LetterboxGeometry& g) {
        if (!frame->data[0] || !frame->data[1] || !frame->data[2]) {
            throw std::runtime_error("YUV420P frame has missing plane data");
        }
        if ((frame->width & 1) || (frame->height & 1)) {
            throw std::runtime_error("YUV420P frame dimensions must be even");
        }

        // OpenCV I420 is a single H*3/2 x W matrix. Copy the FFmpeg planes,
        // respecting their strides. K3 normally transfers to NV12; this is a
        // compatibility path for drivers that expose YUV420P instead.
        i420.create(frame->height + frame->height / 2, frame->width, CV_8UC1);
        copy_plane_rows(frame->data[0], frame->linesize[0], i420,
                        frame->height, frame->width);
        uint8_t* dst_u = i420.data + static_cast<size_t>(frame->width) * frame->height;
        uint8_t* dst_v = dst_u + static_cast<size_t>(frame->width) * frame->height / 4;
        for (int y = 0; y < frame->height / 2; ++y) {
            std::memcpy(dst_u + static_cast<size_t>(y) * (frame->width / 2),
                        frame->data[1] + static_cast<size_t>(y) * frame->linesize[1],
                        static_cast<size_t>(frame->width / 2));
            std::memcpy(dst_v + static_cast<size_t>(y) * (frame->width / 2),
                        frame->data[2] + static_cast<size_t>(y) * frame->linesize[2],
                        static_cast<size_t>(frame->width / 2));
        }

        ensure_rgb_buffers(frame->width, frame->height, g);
        cv::cvtColor(i420, source_rgb, cv::COLOR_YUV2RGB_I420);
        cv::resize(source_rgb, resized_rgb, resized_rgb.size(), 0.0, 0.0,
                   cv::INTER_LINEAR);
        rgb.setTo(cv::Scalar(kPaddingY, kPaddingY, kPaddingY));
        resized_rgb.copyTo(rgb(cv::Rect(g.pad_x, g.pad_y,
                                        g.resized_width, g.resized_height)));
        return rgb_to_tensor(rgb);
    }
};

OpenCvRvvPreprocessor::OpenCvRvvPreprocessor() = default;
OpenCvRvvPreprocessor::~OpenCvRvvPreprocessor() = default;

bool OpenCvRvvPreprocessor::init(int out_width, int out_height) {
    try {
        if (out_width <= 0 || out_height <= 0) {
            throw std::runtime_error("invalid OpenCV preprocess output size");
        }
        impl_ = std::make_unique<Impl>();
        impl_->out_w = out_width;
        impl_->out_h = out_height;
        cv::setUseOptimized(true);
        device_name_ = "OpenCV RVV";
        std::cout << "OpenCV preprocess: RVV backend (OpenCV " << CV_VERSION
                  << ") output=" << out_width << "x" << out_height << "\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "OpenCV RVV init failed: " << e.what() << "\n";
        impl_.reset();
        return false;
    }
}

OpenCvRvvPreprocessor::Result OpenCvRvvPreprocessor::preprocess(
    const AVFrame* frame) {
    if (!impl_) {
        throw std::runtime_error("OpenCV RVV preprocessor is not initialized");
    }
    if (!frame) {
        throw std::runtime_error("OpenCV RVV preprocess received a null frame");
    }

    const auto t0 = Clock::now();
    const int width = frame->width;
    const int height = frame->height;
    const LetterboxGeometry g = calculate_geometry(width, height,
                                                    impl_->out_w, impl_->out_h);

    const AVFrame* software_frame = frame;
    AvFramePtr transferred;
    if (frame->format == AV_PIX_FMT_DRM_PRIME) {
        AVFrame* temp = av_frame_alloc();
        if (!temp) {
            throw std::runtime_error("av_frame_alloc failed for software transfer");
        }
        transferred.reset(temp);
        const int ret = av_hwframe_transfer_data(temp, frame, 0);
        if (ret < 0) {
            char error[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(ret, error, sizeof(error));
            throw std::runtime_error(
                std::string("DRM PRIME to software transfer failed: ") + error);
        }
        software_frame = temp;
    }

    std::shared_ptr<std::vector<float>> tensor;
    switch (static_cast<AVPixelFormat>(software_frame->format)) {
    case AV_PIX_FMT_NV12:
        tensor = impl_->preprocess_nv12(software_frame, g);
        break;
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P:
        tensor = impl_->preprocess_yuv420p(software_frame, g);
        break;
    default:
        throw std::runtime_error(
            std::string("OpenCV RVV unsupported software pixel format: ") +
            av_get_pix_fmt_name(static_cast<AVPixelFormat>(software_frame->format)));
    }

    Result result;
    result.data = std::move(tensor);
    result.scale = g.scale;
    result.pad_x = g.pad_x;
    result.pad_y = g.pad_y;
    result.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return result;
}
