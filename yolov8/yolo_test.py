# 从平台库导入YOLO类
from ultralytics import YOLO
# 从模型文件构建model
model = YOLO("weights/yolov8n.pt")
# 对某张图片进行预测
results = model("images/cat.jpg",save=True)
# 打印识别结果
print(results)