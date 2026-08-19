#include "ffmpeg_camera.h"
#include "opencl_preprocess.h"
#include "yolo26_detector.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>

extern "C" {
#include <libavutil/pixfmt.h>
}
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

struct Args {
    std::string model = "models/best.q.onnx";
    int camera = 1;
    std::string device;
    int width = 1280, height = 720, fps = 25;
    int buffer_count = 1, intra_threads = 1;
    int focus = 0, zoom = 181;
    float conf = 0.25f;
    bool no_display = false;
    int max_frames = 0;
    bool self_test = false;
    std::string dump_input;
};

static void usage(const char* exe) {
    std::cout << "Usage: " << exe << " [options]\n"
              << "  --model PATH       ONNX model\n"
              << "  --camera N         V4L2 camera node index (default 1; USB C920 is /dev/video1)\n"
              << "  --device PATH      explicit V4L2 node, overrides --camera\n"
              << "  --width N --height N --fps N\n"
              << "  --conf FLOAT       confidence threshold (default 0.25)\n"
              << "  --buffers N        FFmpeg/v4l2 capture queue hint (default 1; latest-frame mode)\n"
              << "  --focus N          fixed manual V4L2 focus absolute value (default 0; -1 unchanged)\n"
              << "  --zoom N           V4L2 zoom absolute value (default 181; -1 unchanged)\n"
              << "  --intra-threads N  SpaceMIT EP threads (default 1)\n"
              << "  --no-display       benchmark without OpenCV display\n"
              << "  --max-frames N     exit after N frames (0=unlimited)\n"
              << "  --dump-input PATH  dump first preprocessed tensor as binary float32\n"
              << "  --self-test        initialize OpenCL and model, run one zero-tensor inference\n";
}

static bool parse(int argc, char** argv, Args& a) {
    auto need = [&](int& i) -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--help" || k == "-h") { usage(argv[0]); return false; }
        const char* v = nullptr;
        if (k == "--model" && (v = need(i))) a.model = v;
        else if (k == "--camera" && (v = need(i))) a.camera = std::stoi(v);
        else if (k == "--device" && (v = need(i))) a.device = v;
        else if (k == "--width" && (v = need(i))) a.width = std::stoi(v);
        else if (k == "--height" && (v = need(i))) a.height = std::stoi(v);
        else if (k == "--fps" && (v = need(i))) a.fps = std::stoi(v);
        else if (k == "--conf" && (v = need(i))) a.conf = std::stof(v);
        else if (k == "--buffers" && (v = need(i))) a.buffer_count = std::stoi(v);
        else if (k == "--focus" && (v = need(i))) a.focus = std::stoi(v);
        else if (k == "--zoom" && (v = need(i))) a.zoom = std::stoi(v);
        else if (k == "--intra-threads" && (v = need(i))) a.intra_threads = std::stoi(v);
        else if (k == "--max-frames" && (v = need(i))) a.max_frames = std::stoi(v);
        else if (k == "--no-display") a.no_display = true;
        else if (k == "--dump-input" && (v = need(i))) a.dump_input = v;
        else if (k == "--self-test") a.self_test = true;
        else { std::cerr << "Unknown or incomplete option: " << k << "\n"; usage(argv[0]); return false; }
    }
    return true;
}

static void draw_detections(cv::Mat& bgr, const std::vector<Detection>& ds) {
    for (const auto& d : ds) {
        cv::Rect r(static_cast<int>(d.x1), static_cast<int>(d.y1),
                   std::max(1, static_cast<int>(d.x2 - d.x1)), std::max(1, static_cast<int>(d.y2 - d.y1)));
        cv::rectangle(bgr, r, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        std::ostringstream label; label << (d.class_id + 1) << " " << std::fixed << std::setprecision(2) << d.confidence;
        int baseline = 0; const auto size = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, .6, 1, &baseline);
        cv::rectangle(bgr, cv::Point(r.x, std::max(0, r.y - size.height - 8)),
                      cv::Point(r.x + size.width + 6, std::max(size.height + 2, r.y)), cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(bgr, label.str(), cv::Point(r.x + 3, std::max(size.height + 1, r.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

int main(int argc, char** argv) {
    Args a; if (!parse(argc, argv, a)) return argc > 1 ? 2 : 0;
    if (!std::filesystem::exists(a.model)) { std::cerr << "Model not found: " << a.model << "\n"; return 2; }
    OpenClPreprocessor pre;
    if (!pre.init()) return 4;
    Yolo26Detector detector;
    if (!detector.init(a.model, a.intra_threads)) return 5;
    if (a.self_test) {
        std::vector<float> zeros(3 * 640 * 640, 0.0f);
        try {
            const auto detections = detector.infer(zeros.data(), zeros.size(), a.conf, 1.0f, 0, 0, 640, 640);
            std::cout << "Self-test passed: OpenCL GPU initialized and model inference returned "
                      << detections.size() << " detections on zero tensor.\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Self-test inference failed: " << e.what() << "\n";
            return 6;
        }
    }

    FfmpegMjpegCamera camera;
    if (!camera.open(a.camera, a.device, a.width, a.height, a.fps, a.buffer_count, a.focus, a.zoom)) {
        std::cerr << "Camera open failed. If this is Permission denied, add spacemit to video group and re-login.\n";
        return 3;
    }
    if (!a.no_display) {
        try {
            cv::namedWindow("yolo26-k3", cv::WINDOW_NORMAL);
            cv::resizeWindow("yolo26-k3", a.width, a.height);
        } catch (const cv::Exception& e) {
            std::cerr << "Display initialization failed: " << e.what() << "\n";
            camera.close();
            return 7;
        }
    }

    const auto start = std::chrono::steady_clock::now();
    auto last_report = start;
    int frames = 0, shown = 0, detected_frames = 0, total_detections = 0;
    double decode_ms = 0, pre_ms = 0, infer_ms = 0, display_ms = 0;
    while (a.max_frames <= 0 || frames < a.max_frames) {
        auto t0 = std::chrono::steady_clock::now();
        DecodedFrame frame;
        if (!camera.read(frame, 500)) { std::cerr << "Camera read timeout\n"; break; }
        auto t1 = std::chrono::steady_clock::now();
        OpenClPreprocessor::Result prep;
        std::vector<Detection> detections;
        std::chrono::steady_clock::time_point t2, t3;
        try {
            prep = pre.preprocess(frame.frame);
            t2 = std::chrono::steady_clock::now();
            if (!a.dump_input.empty() && frames == 0) {
                std::ofstream dump(a.dump_input, std::ios::binary);
                if (!dump) throw std::runtime_error("cannot open --dump-input path");
                dump.write(reinterpret_cast<const char*>(prep.data->data()),
                           static_cast<std::streamsize>(prep.data->size() * sizeof(float)));
                std::cerr << "Dumped preprocessed tensor: " << a.dump_input << " ("
                          << prep.data->size() << " float32)\n";
            }
            detections = detector.infer(prep.data->data(), prep.data->size(), a.conf, prep.scale,
                                        prep.pad_x, prep.pad_y, frame.width, frame.height);
            if (!detections.empty()) ++detected_frames;
            total_detections += static_cast<int>(detections.size());
            t3 = std::chrono::steady_clock::now();
        } catch (const std::exception& e) {
            std::cerr << "Frame processing failed: " << e.what() << "\n";
            camera.release(frame);
            break;
        }
        if (!a.no_display) {
            AVFrame* sw = av_frame_alloc();
            if (sw && camera.copyToSoftware(frame, sw)) {
                const AVPixelFormat pf = static_cast<AVPixelFormat>(sw->format);
                cv::Mat bgr;
                if (pf == AV_PIX_FMT_NV12) {
                    cv::Mat nv12(frame.height * 3 / 2, sw->linesize[0], CV_8UC1, sw->data[0]);
                    cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
                } else if (pf == AV_PIX_FMT_YUV420P) {
                    // Pack the three software planes into the contiguous I420
                    // layout expected by cvtColor. The previous row-based V
                    // offset wrote past the end of the Mat and could segfault
                    // as soon as display mode was enabled.
                    cv::Mat yuv(frame.height * 3 / 2, frame.width, CV_8UC1);
                    for (int y = 0; y < frame.height; ++y)
                        std::memcpy(yuv.ptr(y), sw->data[0] + y * sw->linesize[0], frame.width);
                    uint8_t* chroma = yuv.data + frame.width * frame.height;
                    for (int y = 0; y < frame.height / 2; ++y) {
                        std::memcpy(chroma + y * frame.width / 2,
                                    sw->data[1] + y * sw->linesize[1], frame.width / 2);
                    }
                    chroma += frame.width * frame.height / 4;
                    for (int y = 0; y < frame.height / 2; ++y) {
                        std::memcpy(chroma + y * frame.width / 2,
                                    sw->data[2] + y * sw->linesize[2], frame.width / 2);
                    }
                    cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_I420);
                }
                if (!bgr.empty()) {
                    draw_detections(bgr, detections);
                    const double fps = frames > 0 ? frames / std::chrono::duration<double>(t3 - start).count() : 0;
                    cv::putText(bgr, "FPS " + std::to_string(static_cast<int>(fps)) + " det " + std::to_string(detections.size()),
                                {10, 28}, cv::FONT_HERSHEY_SIMPLEX, .75, {0, 255, 255}, 2, cv::LINE_AA);
                    cv::imshow("yolo26-k3", bgr); ++shown;
                    if ((cv::waitKey(1) & 0xff) == 'q') { av_frame_free(&sw); camera.release(frame); break; }
                }
            }
            if (sw) av_frame_free(&sw);
        }
        auto t4 = std::chrono::steady_clock::now();
        camera.release(frame);
        ++frames;
        decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        pre_ms += prep.ms; infer_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        display_ms += std::chrono::duration<double, std::milli>(t4 - t3).count();
        if (t4 - last_report >= std::chrono::seconds(2)) {
            const double elapsed = std::chrono::duration<double>(t4 - start).count();
            std::cout << "frames=" << frames << " fps=" << (frames / elapsed)
                      << " detected_frames=" << detected_frames
                      << " detections=" << total_detections
                      << " decode_ms=" << decode_ms / frames << " pre_ms=" << pre_ms / frames
                      << " infer_ms=" << infer_ms / frames << " display_ms=" << display_ms / frames << "\n";
            last_report = t4;
        }
    }
    cv::destroyAllWindows();
    std::cout << "Done. frames=" << frames << "\n";
    return 0;
}
