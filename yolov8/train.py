from ultralytics import YOLO

# 加载模型
model = YOLO("yolov8n.yaml").load('/Users/mac/Desktop/AI17智慧交通/02-代码/yolov8/weights/yolov8n.pt')

# 模型训练
results = model.train(data="coco8.yaml", epochs=1)
