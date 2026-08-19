#pragma once

#include <memory>
#include <string>
#include <vector>

struct AVFrame;

class OpenClPreprocessor {
public:
    OpenClPreprocessor();
    struct Result {
        std::shared_ptr<std::vector<float>> data;
        float scale = 1.0f; // source pixels per model pixel
        int pad_x = 0;
        int pad_y = 0;
        double ms = 0.0;
    };

    ~OpenClPreprocessor();
    bool init(int out_width = 640, int out_height = 640);
    // The frame must remain referenced/held until this call returns. For the
    // K3 hardware path frame->format is expected to be AV_PIX_FMT_DRM_PRIME
    // and frame->data[0] is an AVDRMFrameDescriptor.
    Result preprocess(const AVFrame* frame);
    const char* device_name() const { return device_name_.c_str(); }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string device_name_;
};
