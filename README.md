# SpaceMIT K3 YOLO26：OpenCV + GStreamer 硬件 MJPEG 解码

本分支 `opencv-gstreamer-k3` 使用 OpenCV 的 `VideoCapture` 打开 GStreamer pipeline。MJPEG 摄像头输入由 K3 的 `spacemitdec`（MPP/VPU 硬件解码）解码，OpenCV 从 `appsink` 读取 NV12，再交给 OpenCL 做 YOLO26 前处理。

```text
USB 摄像头 V4L2 MJPEG 1280x720@25（C920 在该分辨率通常回退到 24fps）
  -> OpenCV VideoCapture(CAP_GSTREAMER)
  -> v4l2src ! image/jpeg ! spacemitdec code-type=9
  -> video/x-raw,format=NV12 ! appsink drop=true max-buffers=1
  -> NV12 owned host copy
  -> OpenCL：NV12->RGB + resize + letterbox + /255 + HWC->CHW
  -> SpaceMIT ONNX Runtime EP
  -> YOLO26 output0 [1,300,6]
  -> OpenCV NV12->BGR + 多类别彩色检测框
```

模型输出每行是 `x1, y1, x2, y2, confidence, class_id`。这是 YOLO26 end-to-end 输出，程序不再执行普通 YOLO NMS；`class_id 0..5` 显示为骰子面 `1..6`。

## 编译（必须在 K3 板端）

```bash
ssh spacemit@spacemit-k3
cd ~/projects/yolo26
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

工程使用 OpenCV 的 `videoio` GStreamer backend、OpenCL、板端 ONNX Runtime 和 SpaceMIT EP。摄像头 MJPEG 解码由 GStreamer 的 K3 `spacemitdec` 完成，OpenCL 前处理接收 OpenCV 输出的 NV12。

检查板端插件：

```bash
gst-inspect-1.0 spacemitdec
```

K3 上应能看到 `image/jpeg` 输入和 `I420/NV12/NV21` 输出能力。

## 运行

显示窗口：

```bash
export DISPLAY=:0
export XDG_RUNTIME_DIR=/run/user/1000
./build/yolo26_camera \
  --camera 1 --width 1280 --height 720 --fps 25 \
  --intra-threads 4 --ep-affinity "8;9;10;11" \
  --queue-depth 3 --conf 0.25
```

无显示性能测试：

```bash
./build/yolo26_camera \
  --camera 1 --width 1280 --height 720 --fps 25 \
  --intra-threads 4 --queue-depth 3 --no-display --max-frames 250
```

显式指定设备：

```bash
./build/yolo26_camera --device /dev/video1 --width 1280 --height 720 --fps 25
```

当前板上的 USB C920 采集节点是 `/dev/video1`；`/dev/video0` 通常是 VPU mem2mem 节点，不是摄像头。

## 参数

- `--model PATH`：ONNX 模型，默认 `models/best.q.onnx`；
- `--camera N` / `--device PATH`：摄像头节点；
- `--width N --height N --fps N`：输入规格；C920 在 1280x720 下请求 25fps 时直接使用摄像头实际支持的 24fps，避免先创建失败的解码 pipeline；
- `--conf FLOAT`：置信度阈值，默认 `0.25`；
- `--queue-depth N`：推理和显示队列深度，满时丢弃旧帧并取最新帧，范围 1..8；
- `--focus N`：关闭自动对焦后设置固定焦距，默认 `0`；`-1` 不修改；
- `--zoom N`：绝对变焦值，默认 `181`；`-1` 不修改；
- `--intra-threads N`：SpaceMIT EP 的推理线程数；
- `--ep-affinity LIST`：可选的 SpaceMIT EP 线程核绑定列表，例如 `8;9;10;11`；数量必须等于 `--intra-threads`；
- `--no-display`：不做 NV12->BGR 和 HighGUI 显示；
- `--max-frames N`：预处理阶段读取 N 帧后退出；
- `--dump-input PATH`：把第一帧的 640x640 CHW float32 输入写出；
- `--self-test`：不打开摄像头，只初始化 OpenCL/模型并执行一次推理；

## 设计说明

流水线分为三个阶段：

1. OpenCV/GStreamer 读取 NV12并在 OpenCL 完成前处理；
2. 单独的推理线程调用 SpaceMIT EP；
3. 主线程负责最新推理结果、NV12 转 BGR、画框和 HighGUI 事件循环。

`appsink max-buffers=1 leaky-type=downstream` 与应用层有限队列共同限制延迟；读取线程退出并 join 后才释放 VideoCapture，避免与 `read()` 并发销毁 GStreamer/MPP。读取后会立即 `clone()` 成应用自有的 NV12，避免长期持有 appsink/VPU buffer 导致 `spacemitdec` 无法回收输出 buffer。

当前没有使用 `videoconvert ! video/x-raw,format=BGR`：在本板已验证的 GStreamer 环境中，该路径不稳定；因此只在显示阶段使用 OpenCV `cv::cvtColor(..., COLOR_YUV2BGR_NV12)`。

## 模型文件

`models/` 中包含仓库已有的 ONNX 模型：

- `models/best.q.onnx`
- `models/best.int8_bbox_output_fp32_p0_train300.onnx`

## 验证记录（2026-08-19）

已在 K3 板端验证：

- OpenCV 4.10，GStreamer backend 可用；
- `spacemitdec` 可用，MJPEG 硬件解码输出 NV12；
- OpenCV GStreamer pipeline 可以打开 `/dev/video1`；C920 的 1280x720 请求 25fps 会直接采用实际支持的 24fps，不再先创建 25fps 失败 pipeline；
- OpenCL GPU 为 PowerVR B-Series BXM-4-64；
- SpaceMIT EP 模型自测可通过；
- 本分支在板端成功编译；重启后用 30 帧和 3 次 300 帧无显示测试通过。

还需要在最终提交前用最新 `clone()` 修复重新做一次长时间端到端测试；模型检测结果需以实际摄像头画面为准。
