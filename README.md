# SpaceMIT K3 USB MJPEG + FFmpeg VPU + OpenCV-RVV + YOLO26

本目录是 `yolo26` 的 OpenCV-RVV 前处理版本，路径为：

```text
/home/spacemit/projects/yolo26_opencv_rvv
```

目标平台是 **SpaceMIT K3**。摄像头输入仍然使用 FFmpeg 的
`mjpeg_stcodec`，由 K3 VPU 解码；只替换前处理后端，不再创建 OpenCL
上下文，也不再导入 DRM PRIME DMA-BUF 到 GPU。

```text
USB 摄像头 V4L2 MJPEG 1280x720@25
  -> FFmpeg video4linux2
  -> mjpeg_stcodec（K3 VPU 硬件解码）
  -> DRM PRIME -> FFmpeg software frame transfer
  -> OpenCV-RVV：NV12 Y/UV resize + letterbox + RGB + HWC->CHW + FP32/255
  -> SpaceMIT ONNX Runtime EP
  -> YOLO26 output0 [1,300,6]
  -> 骰子框和类别显示
```

模型输出每行是：

```text
x1, y1, x2, y2, confidence, class_id
```

这是 YOLO26 end-to-end 输出，程序不执行普通 YOLO NMS；`class_id 0..5`
显示为骰子面 `1..6`。

## OpenCV-RVV 选择

OpenCV-RVV 不是通过 OpenCL 实现的，而是通过编译时选择的 SpacemiT
OpenCV 包提供 RVV 优化算子。K3 板上当前使用：

```text
/opt/opencv-spacemit/lib/cmake/opencv4
```

程序启动时会打印类似：

```text
OpenCV preprocess: RVV backend (OpenCV 4.14.0-pre) output=640x640
```

## 编译（在 K3 板端）

```bash
ssh spacemit@spacemit-k3
cd /home/spacemit/projects/yolo26_opencv_rvv

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/opt/opencv-spacemit/lib/cmake/opencv4
cmake --build build -j4
```

CMake 会打印实际选择的 OpenCV 版本和路径。如果没有指定
`OpenCV_DIR`，不要假设使用的是 RVV 版本；应检查 CMake 输出。

## 模型/运行时自测

只验证 OpenCV-RVV 初始化、模型和 SpaceMIT EP，不访问摄像头：

```bash
./build/yolo26_camera \
  --model models/best.q.onnx \
  --self-test
```

## 摄像头识别

连接显示屏并在板端图形会话中执行：

```bash
export DISPLAY=:0
export XDG_RUNTIME_DIR=/run/user/1000

./build/yolo26_camera \
  --camera 1 \
  --width 1280 --height 720 --fps 25 \
  --intra-threads 4 \
  --queue-depth 3 \
  --conf 0.05
```

无显示、用于测量解码/前处理/推理吞吐：

```bash
./build/yolo26_camera \
  --camera 1 \
  --width 1280 --height 720 --fps 25 \
  --intra-threads 4 \
  --queue-depth 3 \
  --conf 0.05 \
  --no-display \
  --max-frames 250
```

也可以显式指定设备：

```bash
./build/yolo26_camera --device /dev/video1 \
  --width 1280 --height 720 --fps 25
```

默认摄像头控制与原来的 `detect.py` 保持一致：

```text
focus_auto = 0
focus_absolute = 0
zoom_absolute = 181
```

也可通过参数修改：

```bash
--focus N    固定手动对焦；-1 表示不修改
--zoom N     绝对变焦；-1 表示不修改
```

## 流水线和队列

程序保持当前三阶段结构：

1. FFmpeg + K3 VPU 解码，然后 OpenCV-RVV 前处理；
2. 单独的 SpaceMIT EP YOLO26 推理线程；
3. 主线程负责 OpenCV HighGUI 显示和检测框绘制。

两个队列都是有界队列，`--queue-depth N` 默认是 `3`。队列满时丢弃
旧帧，消费者取最新帧，避免推理速度低于摄像头时延迟无限累积。

注意：`fps_pre`、`fps_infer` 和 `fps_display` 是各阶段累计处理速率，
不等于摄像头协商出来的名义帧率。当前摄像头可能实际只产生约 15--21 FPS，
因此 OpenCV-RVV 前处理加速后，端到端帧率仍可能受摄像头曝光/驱动输入限制。

## 参数

```text
--model PATH       ONNX 模型，默认 models/best.q.onnx
--camera N         V4L2 摄像头编号，默认 1
--device PATH      显式 V4L2 节点，覆盖 --camera
--width N          摄像头宽度，默认 1280
--height N         摄像头高度，默认 720
--fps N            请求帧率，默认 25
--conf FLOAT       置信度阈值，默认 0.25
--buffers N        FFmpeg 输入队列提示，默认 1
--queue-depth N    每个流水线队列的深度，默认 3
--focus N          固定对焦，默认 0；-1 不修改
--zoom N           绝对变焦，默认 181；-1 不修改
--intra-threads N  SpaceMIT EP 推理线程数，默认 1
--no-display       关闭显示窗口
--max-frames N     处理 N 帧后退出，0 表示不限
--dump-input PATH  保存第一帧 [1,3,640,640] FP32 输入
--self-test        初始化 OpenCV-RVV 和模型并执行一次推理
```

## 摄像头权限和设备检查

```bash
id
v4l2-ctl --device=/dev/video1 --all
```

如果没有权限，需要在板上执行：

```bash
sudo usermod -aG video spacemit
```

然后完全退出 SSH 并重新登录，使用户组生效。

## 当前验证（2026-08-19）

已在 `spacemit-spacemitk3picoitx` 上验证：

- CMake 使用 `/opt/opencv-spacemit`，OpenCV 版本 `4.14.0-pre`；
- OpenCV-RVV 版本 Release 编译通过；
- `--self-test` 通过；
- `/dev/video1` 以 1280x720 MJPEG 打开；
- FFmpeg 使用 `mjpeg_stcodec`，输出 `drm_prime`，K3 VPU 解码正常；
- `--no-display` 端到端运行正常，OpenCV-RVV 前处理稳定运行；
- 带 `DISPLAY=:0` 的显示路径也能正常退出并统计帧率。
