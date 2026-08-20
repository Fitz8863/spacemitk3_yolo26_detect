# SpaceMIT K3 USB MJPEG + GStreamer VPU + OpenCV-RVV + YOLO26

本目录是 `yolo26` 的 **GStreamer + K3 VPU + OpenCV-RVV** 版本，工作目录为：

```text
/home/spacemit/projects/yolo26_opencv_rvv
```

摄像头输入通过 GStreamer 的 `v4l2src` 采集 USB MJPEG，使用 K3 的
`spacemitdec code-type=9` 硬件解码，输出 NV12；前处理改为 OpenCV-RVV，
模型使用 SpaceMIT ONNX Runtime EP。

```text
USB 摄像头 V4L2 MJPEG 1280x720@25
  -> GStreamer v4l2src
  -> spacemitdec code-type=9（K3 VPU 硬件解码）
  -> appsink NV12（最新帧策略）
  -> OpenCV-RVV：Y/UV resize + letterbox + NV12->RGB + HWC->CHW + FP32/255
  -> SpaceMIT ONNX Runtime EP
  -> YOLO26 output0 [1,300,6]
  -> 骰子框和类别显示
```

模型输出每行是 `x1, y1, x2, y2, confidence, class_id`。这是 YOLO26
end-to-end 输出，程序不执行普通 YOLO NMS；`class_id 0..5` 显示为骰子面
`1..6`。

## OpenCV-RVV

OpenCV-RVV 通过构建时选择的 SpacemiT OpenCV 包提供 RVV 优化算子，而不是
OpenCL。推荐在 K3 板端显式指定 OpenCV CMake 配置路径：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/opt/opencv-spacemit/lib/cmake/opencv4
cmake --build build -j4
```

如果该路径不存在，CMake 会使用系统 OpenCV；请以 CMake 输出的版本和 include
路径为准。程序启动时会打印：

```text
OpenCV preprocess: RVV backend (OpenCV ...) output=640x640
```

## 模型自测

只验证 OpenCV 初始化、模型和 SpaceMIT EP，不访问摄像头：

```bash
./build/yolo26_camera --model models/best.q.onnx --self-test --no-display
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
  --ep-affinity "8;9;10;11" \
  --queue-depth 3 \
  --conf 0.05
```

无显示测量：

```bash
./build/yolo26_camera \
  --camera 1 \
  --width 1280 --height 720 --fps 25 \
  --intra-threads 4 \
  --queue-depth 3 \
  --conf 0.05 \
  --no-display --max-frames 250
```

也可以显式指定设备：

```bash
./build/yolo26_camera --device /dev/video1 \
  --width 1280 --height 720 --fps 25
```

默认摄像头控制保持原 `detect.py` 配置：

```text
focus_auto = 0
focus_absolute = 0
zoom_absolute = 181
```

可用参数覆盖：`--focus N` 固定手动对焦，`--zoom N` 设置绝对变焦；传入
`-1` 表示不修改对应控制项。

`--intra-threads N` 设置 SpaceMIT EP 推理线程数；可选的
`--ep-affinity LIST` 将这些线程绑定到指定 CPU 核，例如 `8;9;10;11`。
核 ID 数量必须等于 `--intra-threads`。

## 流水线和队列

程序保持三阶段流水线：

1. GStreamer + K3 VPU 解码和 OpenCV-RVV 前处理线程；
2. 单独的 SpaceMIT EP YOLO26 推理线程；
3. 主线程负责 NV12 转 BGR、绘制检测框和 OpenCV HighGUI 显示。

两个队列都是有界队列，`--queue-depth N` 默认是 3。采集线程退出并 join 后才释放 VideoCapture，避免 `read()` 与 `release()` 并发。队列满时丢弃旧帧，
消费者取最新帧，避免推理速度低于摄像头时延迟无限累积。摄像头驱动可能把
25 fps 协商为 24 fps；`GStreamer camera opened` 日志中的值是实际协商结果。

## 权限和设备检查

```bash
id
v4l2-ctl --device=/dev/video1 --all
```

若无权限：

```bash
sudo usermod -aG video spacemit
```

然后完全退出 SSH 并重新登录。

## 当前验证（2026-08-20）

已在 `spacemit-spacemitk3picoitx` 板端完成：

- GStreamer pipeline 配置和编译通过；
- `--self-test --no-display` 通过；
- `/dev/video1` 成功使用 `spacemitdec code-type=9` 解码 1280x720 MJPEG，
  实际协商为 24 fps；
- `--no-display --max-frames 30` 端到端运行通过，OpenCV NV12 前处理和
  SpaceMIT EP 推理均执行；
- 该次短测统计：`prepared=30`、`infer=28`、`display=26`，前处理平均约
  `5.82 ms`，推理平均约 `36.21 ms`；
- C920 在 1280x720 下请求 25 fps 时直接使用 24 fps，不再先创建失败的
  `spacemitdec` pipeline；这样可以减少 K3 MPP decoder 重建风险。

当前未在本次任务中完成带显示器的长时间稳定性测试；短测末尾仍出现一次
`spacemitdec queueBuffer ... Invalid argument`，需要在板端长时间运行时继续观察
VPU buffer 生命周期和 OpenCV/GStreamer backend 行为。
