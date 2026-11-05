from pathlib import Path
import sys

# 获取当前脚本文件的路径
file_path = Path(__file__).resolve()

# 获取脚本文件的父目录
root_path = file_path.parent

# 将父目录添加到系统路径中，以便能够导入该目录下的模块
if root_path not in sys.path:
    sys.path.append(str(root_path))

# 定义项目的根路径
ROOT = root_path.relative_to(Path.cwd())

# 定义常量字符串，表示图像、视频和摄像头
IMAGE = '图像'
VIDEO = '视频'
WEBCAM = '摄像头'

# 将图像、视频和摄像头添加到源列表中
SOURCES_LIST = [IMAGE, VIDEO, WEBCAM]

# 定义图像目录及默认图像路径
IMAGES_DIR = ROOT / 'images'
DEFAULT_IMAGE = IMAGES_DIR / 'cat.jpg'
DEFAULT_DETECT_IMAGE = IMAGES_DIR / 'cat_detected.jpg'

# 定义视频目录及三个默认视频路径，并将其存储在字典中
VIDEO_DIR = ROOT / 'videos'
VIDEO_1_PATH = VIDEO_DIR / 'video_1.mp4'
VIDEO_2_PATH = VIDEO_DIR / 'video_2.mp4'
VIDEO_3_PATH = VIDEO_DIR / 'video_3.mp4'
VIDEOS_DICT = {
    'video_1': VIDEO_1_PATH,
    'video_2': VIDEO_2_PATH,
    'video_3': VIDEO_3_PATH,
}

# 定义模型目录及检测和分割模型的路径
MODEL_DIR = ROOT / 'weights'
DETECTION_MODEL = MODEL_DIR / 'yolov8n.pt'
SEGMENTATION_MODEL = MODEL_DIR / 'yolov8n-seg.pt'

# 定义摄像头路径为0（通常表示默认摄像头）
WEBCAM_PATH = 0
