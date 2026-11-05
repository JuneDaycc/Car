from ultralytics import YOLO
# 加载训练好的模型
model = YOLO("/Users/mac/Desktop/智慧交通/yolov8/runs/detect/train4/weights/best.pt")
# 进行模型验证
results = model.val(data="config.yaml")