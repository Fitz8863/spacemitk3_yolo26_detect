# SpaceMIT K3 USB MJPEG + FFmpeg VPU + OpenCL + YOLO26

本目录是开发板目录 `/home/spacemit/projects/yolo26` 的本地挂载。当前实现针对 **SpaceMIT K3**，不再使用 K1 的 `VI/VDEC/JPU` API。当前板上的 USB C920 为 `/dev/video1`，而 `/dev/video0` 是 Linlon VPU 的 mem2mem 节点，不是摄像头采集节点。

```text
USB 摄像头 V4L2 MJPEG 1280x720@25
  -> FFmpeg video4linux2 输入
  -> mjpeg_stcodec（K3 FFmpeg stcodec/VPU 硬件解码）
  -> AV_PIX_FMT_DRM_PRIME（DMA-BUF；K3 当前返回 YUV420 三平面）
  -> OpenCL DMA-BUF 导入 + YUV420->RGB + letterbox + /255 + HWC->CHW
  -> SpaceMIT ONNX Runtime EP
  -> YOLO26 output0 [1,300,6]
  -> 骰子框和类别显示
```

模型输出每行是：

```text
x1, y1, x2, y2, confidence, class_id
```

这是 YOLO26 end-to-end 输出，程序不再执行普通 YOLO NMS。`class_id 0..5` 显示为骰子面 `1..6`。

## 编译（必须在 K3 板端）

```bash
ssh spacemit@spacemit-k3
cd /home/spacemit/projects/yolo26
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

程序依赖板端 FFmpeg 开发头文件和库，以及 FFmpeg 中的 `mjpeg_stcodec`：

```bash
ffmpeg -hide_banner -decoders | grep mjpeg_stcodec
```

如果找不到 `mjpeg_stcodec`，程序会直接失败，不会偷偷回退到 CPU `mjpeg` 解码。

## 模型/OpenCL 自测

```bash
./build/yolo26_camera --self-test --no-display
```

该命令只验证 OpenCL GPU、模型和 SpaceMIT EP，不访问摄像头，也不验证 FFmpeg VPU 解码。

## 摄像头识别

```bash
./build/yolo26_camera \
  --camera 1 \
  --width 1280 --height 720 --fps 25 \
  --conf 0.25
```

无显示、用于测量完整采集/解码/前处理/推理吞吐：

```bash
./build/yolo26_camera \
  --camera 1 --width 1280 --height 720 --fps 25 \
  --no-display --max-frames 250
```

指定设备节点：

```bash
./build/yolo26_camera --device /dev/video1 --width 1280 --height 720 --fps 25
```

参数：

- `--camera N`：V4L2 节点编号，默认 `1`；当前 USB C920 为 `/dev/video1`；
- `--device PATH`：显式指定 V4L2 节点，覆盖 `--camera`；
- `--buffers N`：FFmpeg/v4l2 的队列提示，默认 `4`；
- `--focus N`：手动对焦，先用 `v4l2-ctl --list-ctrls` 查询；`-1` 不修改；
- `--zoom N`：变焦，`-1` 不修改；
- `--no-display`：不执行软件回传和 OpenCV 显示，保留高性能主路径；
- `--max-frames N`：处理 N 帧后退出。

## 摄像头权限

`spacemit` 用户需要访问 `/dev/video*`。检查：

```bash
id
v4l2-ctl -d /dev/video0 --all
```

如果提示 `Permission denied`，需要用户确认后在板上执行：

```bash
sudo usermod -aG video spacemit
```

然后完全退出 SSH 并重新登录。不要把 `newgrp` 后的临时 shell 当成所有服务会话都已更新。

## 显示路径和性能

`--no-display` 时，解码出来的 DRM PRIME DMA-BUF 直接被 OpenCL 读取。当前 K3 `mjpeg_stcodec` 实际返回的是三平面 `DRM_FORMAT_YUV420`（Y/U/V），不是 NV12；OpenCL 根据 `AVDRMFrameDescriptor` 的真实 object fd、plane offset、pitch 创建 Y/U/V image，不假设 UV 一定紧跟在 `stride * height` 后面。

开启显示时，程序使用 `av_hwframe_transfer_data` 将硬件帧回传到软件帧，再用 OpenCV 绘制。这条路径包含额外拷贝，只用于调试显示，不用于最高帧率测试。

当前设计是单帧处理并及时释放解码帧，避免摄像头队列无限堆积。OpenCL 对 VPU 轮换的有限 DMA-BUF fd 做缓存导入，避免每帧重复执行 clImportMemoryARM。

## 当前验证状态（2026-08-19）

已验证：

- K3 板端 FFmpeg 为 `8.0.1`，编译配置启用了 `stcodec`；
- 板端存在 `mjpeg_stcodec`；
- K3 FFmpeg 头文件和 `libavcodec/libavformat/libavutil` 开发链接库可用；
- 工程已移除 K1 MPP 源码和 `spacemit_mpp` 链接；
- K3 板端 Release 编译通过；
- OpenCL GPU 为 `PowerVR B-Series BXM-4-64`；
- SpaceMIT EP 模型自测通过。

已完成真实摄像头端到端验证：新的 SSH 会话中 `spacemit` 已属于 `video` 组；`/dev/video0` 是 VPU mem2mem 节点，USB C920 采集使用 `/dev/video1`；FFmpeg `mjpeg_stcodec` 已输出 DRM PRIME YUV420，OpenCL 导入和 YOLO26 推理链路可连续运行。
