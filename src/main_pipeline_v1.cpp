#include "ffmpeg_camera.h"
#include "opencl_preprocess.h"
#include "yolo26_detector.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <csignal>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include <libavutil/pixfmt.h>
#include <libavutil/frame.h>
}

namespace {

using Clock = std::chrono::steady_clock;

volatile sig_atomic_t g_signal_stop = 0;
void on_signal(int) { g_signal_stop = 1; }

// A one-element latest-only queue. A producer replaces the pending item
// instead of waiting behind old frames. This bounds pipeline latency.
template <typename T>
class LatestQueue {
public:
    void push(std::shared_ptr<T> value) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed_) return;
            item_ = std::move(value);
            ++sequence_;
        }
        cv_.notify_one();
    }

    bool pop(std::shared_ptr<T>& value, uint64_t& last_sequence,
             const std::atomic<bool>& stop) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] {
            return closed_ || sequence_ > last_sequence || stop.load();
        });
        if (sequence_ <= last_sequence) return false;
        value = item_;
        last_sequence = sequence_;
        return static_cast<bool>(value);
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::shared_ptr<T> item_;
    uint64_t sequence_ = 0;
    bool closed_ = false;
};

struct PreparedFrame {
    uint64_t id = 0;
    std::shared_ptr<AVFrame> frame;
    int width = 0;
    int height = 0;
    OpenClPreprocessor::Result prep;
};

struct InferenceResult {
    uint64_t id = 0;
    std::shared_ptr<AVFrame> frame;
    int width = 0;
    int height = 0;
    std::vector<Detection> detections;
};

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

struct Stats {
    std::atomic<uint64_t> prepared{0};
    std::atomic<uint64_t> inferred{0};
    std::atomic<uint64_t> presented{0};
    std::atomic<uint64_t> detected_frames{0};
    std::atomic<uint64_t> detections{0};
    std::atomic<uint64_t> overwritten_pre{0};
    std::atomic<uint64_t> overwritten_result{0};
    std::mutex timing_mutex;
    double pre_ms = 0.0;
    double infer_ms = 0.0;
    double display_ms = 0.0;

    void add_pre(double ms) { std::lock_guard<std::mutex> l(timing_mutex); pre_ms += ms; }
    void add_infer(double ms) { std::lock_guard<std::mutex> l(timing_mutex); infer_ms += ms; }
    void add_display(double ms) { std::lock_guard<std::mutex> l(timing_mutex); display_ms += ms; }
    void averages(double& pre, double& infer, double& display) {
        std::lock_guard<std::mutex> l(timing_mutex);
        const auto p = prepared.load();
        const auto i = inferred.load();
        const auto d = presented.load();
        pre = p ? pre_ms / static_cast<double>(p) : 0.0;
        infer = i ? infer_ms / static_cast<double>(i) : 0.0;
        display = d ? display_ms / static_cast<double>(d) : 0.0;
    }
};

static void usage(const char* exe) {
    std::cout << "Usage: " << exe << " [options]\n"
              << "  --model PATH       ONNX model\n"
              << "  --camera N         V4L2 camera node index (default 1; USB C920 is /dev/video1)\n"
              << "  --device PATH      explicit V4L2 node, overrides --camera\n"
              << "  --width N --height N --fps N\n"
              << "  --conf FLOAT       confidence threshold (default 0.25)\n"
              << "  --buffers N        FFmpeg/v4l2 capture queue hint (default 1)\n"
              << "  --focus N          fixed manual V4L2 focus absolute value (default 0; -1 unchanged)\n"
              << "  --zoom N           V4L2 zoom absolute value (default 181; -1 unchanged)\n"
              << "  --intra-threads N  SpaceMIT EP threads (default 1)\n"
              << "  --no-display       run the pipeline without a display window\n"
              << "  --max-frames N     stop after N frames enter the preprocess stage (0=unlimited)\n"
              << "  --dump-input PATH  dump the first preprocessed tensor as float32\n"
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
        else if (k == "--dump-input" && (v = need(i))) a.dump_input = v;
        else if (k == "--no-display") a.no_display = true;
        else if (k == "--self-test") a.self_test = true;
        else { std::cerr << "Unknown or incomplete option: " << k << "\n"; usage(argv[0]); return false; }
    }
    return true;
}

static void draw_detections(cv::Mat& bgr, const std::vector<Detection>& ds) {
    for (const auto& d : ds) {
        cv::Rect r(static_cast<int>(d.x1), static_cast<int>(d.y1),
                   std::max(1, static_cast<int>(d.x2 - d.x1)),
                   std::max(1, static_cast<int>(d.y2 - d.y1)));
        cv::rectangle(bgr, r, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        std::ostringstream label;
        label << (d.class_id + 1) << " " << std::fixed << std::setprecision(2) << d.confidence;
        int baseline = 0;
        const auto size = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, .6, 1, &baseline);
        cv::rectangle(bgr, cv::Point(r.x, std::max(0, r.y - size.height - 8)),
                      cv::Point(r.x + size.width + 6, std::max(size.height + 2, r.y)),
                      cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(bgr, label.str(), cv::Point(r.x + 3, std::max(size.height + 1, r.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

static bool make_bgr(const FfmpegMjpegCamera& camera, const InferenceResult& item, cv::Mat& bgr) {
    AVFrame* sw = av_frame_alloc();
    if (!sw) return false;
    DecodedFrame decoded;
    decoded.frame = item.frame.get();
    decoded.width = item.width;
    decoded.height = item.height;
    decoded.pixel_format = item.frame ? item.frame->format : AV_PIX_FMT_NONE;
    bool ok = camera.copyToSoftware(decoded, sw);
    if (ok) {
        const AVPixelFormat pf = static_cast<AVPixelFormat>(sw->format);
        if (pf == AV_PIX_FMT_NV12) {
            cv::Mat nv12(item.height * 3 / 2, sw->linesize[0], CV_8UC1, sw->data[0]);
            cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
        } else if (pf == AV_PIX_FMT_YUV420P) {
            cv::Mat yuv(item.height * 3 / 2, item.width, CV_8UC1);
            for (int y = 0; y < item.height; ++y)
                std::memcpy(yuv.ptr(y), sw->data[0] + y * sw->linesize[0], item.width);
            uint8_t* chroma = yuv.data + item.width * item.height;
            for (int y = 0; y < item.height / 2; ++y)
                std::memcpy(chroma + y * item.width / 2, sw->data[1] + y * sw->linesize[1], item.width / 2);
            chroma += item.width * item.height / 4;
            for (int y = 0; y < item.height / 2; ++y)
                std::memcpy(chroma + y * item.width / 2, sw->data[2] + y * sw->linesize[2], item.width / 2);
            cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_I420);
        } else {
            ok = false;
        }
    }
    av_frame_free(&sw);
    return ok && !bgr.empty();
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    Args a;
    if (!parse(argc, argv, a)) return argc > 1 ? 2 : 0;
    if (!std::filesystem::exists(a.model)) {
        std::cerr << "Model not found: " << a.model << "\n";
        return 2;
    }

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
    if (!camera.open(a.camera, a.device, a.width, a.height, a.fps,
                     a.buffer_count, a.focus, a.zoom)) {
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

    std::atomic<bool> stop{false};
    std::atomic<bool> pre_done{false};
    std::atomic<bool> infer_done{false};
    std::atomic<bool> display_done{false};
    LatestQueue<PreparedFrame> prepared_queue;
    LatestQueue<InferenceResult> result_queue;
    Stats stats;
    const auto start = Clock::now();

    std::thread preprocess_thread([&] {
        uint64_t id = 0;
        int timeout_count = 0;
        while (!stop.load() && (a.max_frames <= 0 || static_cast<int>(id) < a.max_frames)) {
            DecodedFrame decoded;
            if (!camera.read(decoded, 100)) {
                if (stop.load()) break;
                if (++timeout_count >= 10) {
                    std::cerr << "Camera read timeout/error in preprocess stage\n";
                    break;
                }
                continue;
            }
            timeout_count = 0;
            try {
                const auto t0 = Clock::now();
                auto packet = std::make_shared<PreparedFrame>();
                packet->id = id++;
                packet->width = decoded.width;
                packet->height = decoded.height;
                packet->frame = std::shared_ptr<AVFrame>(decoded.frame, [](AVFrame* f) { av_frame_free(&f); });
                decoded.frame = nullptr;
                packet->prep = pre.preprocess(packet->frame.get());
                stats.add_pre(packet->prep.ms);
                if (!a.dump_input.empty() && packet->id == 0) {
                    std::ofstream dump(a.dump_input, std::ios::binary);
                    if (!dump) throw std::runtime_error("cannot open --dump-input path");
                    dump.write(reinterpret_cast<const char*>(packet->prep.data->data()),
                               static_cast<std::streamsize>(packet->prep.data->size() * sizeof(float)));
                    std::cerr << "Dumped preprocessed tensor: " << a.dump_input << " ("
                              << packet->prep.data->size() << " float32)\n";
                }
                (void)t0;
                prepared_queue.push(std::move(packet));
                stats.prepared.fetch_add(1);
            } catch (const std::exception& e) {
                std::cerr << "Preprocess stage failed: " << e.what() << "\n";
                camera.release(decoded);
                break;
            }
        }
        pre_done.store(true);
        prepared_queue.close();
    });

    std::thread inference_thread([&] {
        uint64_t last_sequence = 0;
        std::shared_ptr<PreparedFrame> packet;
        while (prepared_queue.pop(packet, last_sequence, stop)) {
            if (!packet) continue;
            try {
                const auto t0 = Clock::now();
                auto result = std::make_shared<InferenceResult>();
                result->id = packet->id;
                result->frame = packet->frame;
                result->width = packet->width;
                result->height = packet->height;
                result->detections = detector.infer(
                    packet->prep.data->data(), packet->prep.data->size(), a.conf,
                    packet->prep.scale, packet->prep.pad_x, packet->prep.pad_y,
                    packet->width, packet->height);
                const double infer_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                stats.add_infer(infer_ms);
                stats.inferred.fetch_add(1);
                if (!result->detections.empty()) stats.detected_frames.fetch_add(1);
                stats.detections.fetch_add(result->detections.size());
                result_queue.push(std::move(result));
            } catch (const std::exception& e) {
                std::cerr << "Inference stage failed: " << e.what() << "\n";
                stop.store(true);
                break;
            }
        }
        infer_done.store(true);
        result_queue.close();
    });

    std::thread display_thread([&] {
        uint64_t last_sequence = 0;
        std::shared_ptr<InferenceResult> item;
        while (result_queue.pop(item, last_sequence, stop)) {
            if (!item) continue;
            const auto t0 = Clock::now();
            if (!a.no_display) {
                cv::Mat bgr;
                if (make_bgr(camera, *item, bgr)) {
                    draw_detections(bgr, item->detections);
                    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                    const double infer_fps = elapsed > 0.0
                        ? stats.inferred.load() / elapsed : 0.0;
                    cv::putText(bgr, "INF " + std::to_string(static_cast<int>(infer_fps)) +
                                      " FPS  DET " + std::to_string(item->detections.size()),
                                {10, 28}, cv::FONT_HERSHEY_SIMPLEX, .75,
                                {0, 255, 255}, 2, cv::LINE_AA);
                    cv::imshow("yolo26-k3", bgr);
                    const int key = cv::waitKey(1) & 0xff;
                    if (key == 'q' || key == 27) stop.store(true);
                }
            }
            stats.add_display(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            stats.presented.fetch_add(1);
            if (stop.load()) break;
        }
        display_done.store(true);
    });

    auto last_report = start;
    while (!display_done.load()) {
        if (g_signal_stop) stop.store(true);
        const auto now = Clock::now();
        if (now - last_report >= std::chrono::seconds(2)) {
            const double elapsed = std::chrono::duration<double>(now - start).count();
            double pre_ms = 0.0, infer_ms = 0.0, display_ms = 0.0;
            stats.averages(pre_ms, infer_ms, display_ms);
            std::cout << "pipeline prepared=" << stats.prepared.load()
                      << " infer=" << stats.inferred.load()
                      << " display=" << stats.presented.load()
                      << " fps_pre=" << (stats.prepared.load() / std::max(0.001, elapsed))
                      << " fps_infer=" << (stats.inferred.load() / std::max(0.001, elapsed))
                      << " fps_display=" << (stats.presented.load() / std::max(0.001, elapsed))
                      << " detected_frames=" << stats.detected_frames.load()
                      << " detections=" << stats.detections.load()
                      << " pre_ms=" << pre_ms
                      << " infer_ms=" << infer_ms
                      << " display_ms=" << display_ms << "\n";
            last_report = now;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    stop.store(true);
    prepared_queue.close();
    result_queue.close();
    if (preprocess_thread.joinable()) preprocess_thread.join();
    if (inference_thread.joinable()) inference_thread.join();
    if (display_thread.joinable()) display_thread.join();
    camera.close();
    if (!a.no_display) cv::destroyAllWindows();

    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    double pre_ms = 0.0, infer_ms = 0.0, display_ms = 0.0;
    stats.averages(pre_ms, infer_ms, display_ms);
    std::cout << "Done. prepared=" << stats.prepared.load()
              << " infer=" << stats.inferred.load()
              << " display=" << stats.presented.load()
              << " elapsed_s=" << elapsed
              << " fps_pre=" << (stats.prepared.load() / std::max(0.001, elapsed))
              << " fps_infer=" << (stats.inferred.load() / std::max(0.001, elapsed))
              << " fps_display=" << (stats.presented.load() / std::max(0.001, elapsed))
              << " detected_frames=" << stats.detected_frames.load()
              << " detections=" << stats.detections.load()
              << " pre_ms=" << pre_ms
              << " infer_ms=" << infer_ms
              << " display_ms=" << display_ms << "\n";
    return 0;
}
