#include "yolo26_detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <chrono>
#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <spacemit_ort_env.h>
#include <stdexcept>
#include <unordered_map>

struct Yolo26Detector::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "yolo26-k3"};
    std::unique_ptr<Ort::Session> session;
};

Yolo26Detector::Yolo26Detector() = default;
Yolo26Detector::~Yolo26Detector() = default;

bool Yolo26Detector::init(const std::string& model_path, int intra_threads,
                          const std::string& ep_affinity) {
    try {
        impl_ = std::make_unique<Impl>();
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, intra_threads));
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        std::unordered_map<std::string, std::string> ep_options;
        const int ep_threads = std::max(1, intra_threads);
        ep_options["SPACEMIT_EP_INTRA_THREAD_NUM"] = std::to_string(ep_threads);
        if (!ep_affinity.empty()) {
            ep_options["SPACEMIT_EP_INTRA_THREAD_AFFINITY"] = ep_affinity;
            std::cout << "SpaceMIT EP affinity: " << ep_affinity << "\n";
        }
        Ort::SessionOptionsSpaceMITEnvInit(opts, ep_options);
        impl_->session = std::make_unique<Ort::Session>(impl_->env, model_path.c_str(), opts);
        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = impl_->session->GetInputNameAllocated(0, allocator).get();
        output_name_ = impl_->session->GetOutputNameAllocated(0, allocator).get();
        auto input_info = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        auto output_info = impl_->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto in_shape = input_info.GetShape(), out_shape = output_info.GetShape();
        std::cout << "Model loaded with SpaceMIT EP: " << model_path << "\n"
                  << "  input " << input_name_ << " [";
        for (size_t i = 0; i < in_shape.size(); ++i) std::cout << (i ? "," : "") << in_shape[i];
        std::cout << "] output " << output_name_ << " [";
        for (size_t i = 0; i < out_shape.size(); ++i) std::cout << (i ? "," : "") << out_shape[i];
        std::cout << "]\n";
        // SpaceMIT EP may report dynamic dimensions as an empty shape before Run().
        // The verified model contract is fixed at runtime by the supplied tensor.
        if (!in_shape.empty() && in_shape.size() != 4) {
            throw std::runtime_error("unexpected input rank; expected rank 4");
        }
        if (!out_shape.empty() && (out_shape.size() != 3 || (out_shape[2] > 0 && out_shape[2] != 6))) {
            throw std::runtime_error("unexpected output rank; expected [N,300,6]");
        }
        session_opaque_ = impl_->session.get();
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Model init failed: " << e.what() << "\n";
        impl_.reset(); session_opaque_ = nullptr; return false;
    }
}

std::vector<Detection> Yolo26Detector::infer(const float* data, size_t count, float conf_threshold,
                                             float scale, int pad_x, int pad_y,
                                             int image_width, int image_height) {
    if (!impl_ || !impl_->session) throw std::runtime_error("detector is not initialized");
    Ort::MemoryInfo memory_info("Cpu", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);
    const std::array<int64_t, 4> input_shape{1, 3, 640, 640};
    Ort::Value input = Ort::Value::CreateTensor<float>(memory_info, const_cast<float*>(data), count,
                                                        input_shape.data(), input_shape.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    const float* values = outputs[0].GetTensorData<float>();
    const size_t n = (shape.size() == 3 && shape[2] == 6) ? static_cast<size_t>(shape[1]) : 0;
    // Keep a small amount of output telemetry. It distinguishes a true
    // low-confidence frame from a bad preprocessing/output-layout mismatch.
    static int debug_frames = 0;
    if (n > 0 && debug_frames < 3) {
        size_t best = 0;
        for (size_t i = 1; i < n; ++i) {
            if (std::isfinite(values[i * 6 + 4]) && values[i * 6 + 4] > values[best * 6 + 4]) best = i;
        }
        std::cerr << "YOLO26 output debug: n=" << n << " best="
                  << std::fixed << std::setprecision(4)
                  << values[best * 6 + 4] << " box=("
                  << values[best * 6] << "," << values[best * 6 + 1] << ","
                  << values[best * 6 + 2] << "," << values[best * 6 + 3]
                  << ") cls=" << values[best * 6 + 5] << "\n";
        ++debug_frames;
    }
    std::vector<Detection> detections; detections.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const float* p = values + i * 6;
        if (!(p[4] >= conf_threshold)) continue;
        Detection d;
        d.x1 = (p[0] - pad_x) * scale; d.y1 = (p[1] - pad_y) * scale;
        d.x2 = (p[2] - pad_x) * scale; d.y2 = (p[3] - pad_y) * scale;
        d.x1 = std::clamp(d.x1, 0.0f, static_cast<float>(image_width));
        d.y1 = std::clamp(d.y1, 0.0f, static_cast<float>(image_height));
        d.x2 = std::clamp(d.x2, 0.0f, static_cast<float>(image_width));
        d.y2 = std::clamp(d.y2, 0.0f, static_cast<float>(image_height));
        d.confidence = p[4]; d.class_id = static_cast<int>(p[5]);
        if (d.x2 > d.x1 && d.y2 > d.y1 && d.class_id >= 0 && d.class_id < 6) detections.push_back(d);
    }
    return detections;
}
