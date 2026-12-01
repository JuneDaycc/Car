# 智慧交通视觉分析
包含三条独立链路：传统 CV 车道线检测、YOLOv8 车辆检测演示、SORT / DeepSORT 车辆跟踪与计数。

## 模块说明

### `laneDection/` — 车道线检测（传统 CV）

- 棋盘格相机标定与图像去畸变；
- HLS 颜色空间 + Sobel 边缘阈值完成车道线二值化；
- 透视变换得到俯视图，滑动窗口定位左右车道线并做二次多项式拟合；
- 计算车道曲率与车辆偏离距离，支持视频帧批量处理。

### `yolov8/` — 检测 / 分割演示（Streamlit）

- 基于 YOLOv8，支持目标检测与图像分割两种任务；
- 图片 / 视频 / 摄像头三种输入来源，侧边栏可调置信度；；
- 附带训练、验证脚本与交通车辆类别配置（bicycle、car、motorcycle、bus、truck 等）。

### `yolov8-tracking-count/` — 车辆跟踪与计数

- YOLOv8 检测 `car / truck / motorbike` 三类车辆；
- 两套跟踪实现：SORT（`sort.py` + `trackingwithSort.py`）与 DeepSORT（`trackingwithdeepsort.py`）；
- 上下两条计数线，按类别统计驶入 / 驶出车辆数量；
- 附卡尔曼滤波演示（`kalmanfilter.py`）、ROI 坐标选取（`getXY.py`）与速度估计、配色等工具函数。


## 效果展示

| 车道线检测结果 | 车辆计数线 |
| --- | --- |
| ![车道线检测](images/lane.jpg) |


## 运行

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

