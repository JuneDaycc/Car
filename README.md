# 智慧交通视觉分析 Demo

围绕道路场景的计算机视觉练习项目，包含三条独立链路：传统 CV 车道线检测、YOLOv8 车辆检测演示、SORT / DeepSORT 车辆跟踪与计数。

## 模块说明

### `laneDection/` — 车道线检测（传统 CV）

- 棋盘格相机标定与图像去畸变；
- HLS 颜色空间 + Sobel 边缘阈值完成车道线二值化；
- 透视变换得到俯视图，滑动窗口定位左右车道线并做二次多项式拟合；
- 计算车道曲率与车辆偏离距离，支持视频帧批量处理。

### `yolov8/` — 检测 / 分割演示（Streamlit）

- 基于 YOLOv8，支持目标检测与图像分割两种任务；
- 图片 / 视频 / 摄像头三种输入来源，侧边栏可调置信度；
- 可选 ByteTrack / BoT-SORT 跟踪器；
- 附带训练、验证脚本与交通车辆类别配置（bicycle、car、motorcycle、bus、truck 等）。

### `yolov8-tracking-count/` — 车辆跟踪与计数

- YOLOv8 检测 `car / truck / motorbike` 三类车辆；
- 两套跟踪实现：SORT（`sort.py` + `trackingwithSort.py`）与 DeepSORT（`trackingwithdeepsort.py`）；
- 上下两条计数线，按类别统计驶入 / 驶出车辆数量；
- 附卡尔曼滤波演示（`kalmanfilter.py`）、ROI 坐标选取（`getXY.py`）与速度估计、配色等工具函数。

### `ultralytics-main/`

YOLOv8 官方源码，作为依赖与参考实现保留。

## 效果展示

| 车道线检测结果 | 车辆计数线 |
| --- | --- |
| ![车道线检测](images/lane.jpg) | ![计数线](images/counter.png) |

演示视频见 `yolov8-tracking-count/Videos/` 与 `laneDection/` 目录下的 `mp4` 文件。

## 运行

依赖：Python 3.8+，`ultralytics`、`opencv-python`、`streamlit`、`cvzone`、`deep-sort-realtime`、`filterpy`、`moviepy`、`matplotlib`。

```bash
# 车道线检测
python laneDection/main.py

# Streamlit 检测 / 分割演示
streamlit run yolov8/app.py

# SORT 跟踪计数
python yolov8-tracking-count/trackingwithSort.py

# DeepSORT 跟踪计数
python yolov8-tracking-count/trackingwithdeepsort.py
```

模型权重与演示视频分别存放在各模块的 `weights/`、`Videos/` 目录下。

## 说明

YOLOv8 依据 Ultralytics 开源实现，SORT / DeepSORT 跟踪器参考对应开源项目，原始协议见各目录下的 LICENSE 文件。
