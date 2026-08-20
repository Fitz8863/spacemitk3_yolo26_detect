#pragma once

#include <memory>
#include <string>
#include <vector>

struct AVFrame;

// OpenCV-RVV CPU preprocessor for the K3 camera path.
// The decoder remains FFmpeg + K3 VPU; this class converts the decoded frame
// to [1,3,640,640] RGB FP32 CHW normalized to [0,1].
class OpenCvRvvPreprocessor {
public:
    OpenCvRvvPreprocessor();

    struct Result {
        std::shared_ptr<std::vector<float>> data;
        // Source pixels per model pixel, matching the previous OpenCL path.
        float scale = 1.0f;
        int pad_x = 0;
        int pad_y = 0;
        double ms = 0.0;
    };

    ~OpenCvRvvPreprocessor();

    // The OpenCV RVV implementation is selected by the OpenCV package passed
    // to CMake (normally /opt/opencv-spacemit/lib/cmake/opencv4).
    bool init(int out_width = 640, int out_height = 640);

    // Accepts DRM PRIME, software NV12, or software YUV420P frames. DRM PRIME
    // is transferred through FFmpeg before OpenCV touches the pixels.
    Result preprocess(const AVFrame* frame);

    const char* device_name() const { return device_name_.c_str(); }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string device_name_;
};
