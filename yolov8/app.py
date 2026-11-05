# 导入必要的库
from pathlib import Path
import PIL
import streamlit as st
import settings
import helper

# 设置 Streamlit 页面配置
st.set_page_config(
    page_title="YOLOv8目标检测",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 设置页面标题和侧边栏标题
st.title("YOLOv8目标检测")
st.sidebar.header("模型配置")

# 选择任务类型（目标检测或图像分割）
model_type = st.sidebar.radio(
    "任务选择", ['目标检测', '图像分割'])

# 通过滑块选择模型置信度
confidence = float(st.sidebar.slider(
    "模型置信度", 25, 100, 40)) / 100

# 根据任务类型选择相应的模型路径
if model_type == '目标检测':
    model_path = Path(settings.DETECTION_MODEL)
elif model_type == '图像分割':
    model_path = Path(settings.SEGMENTATION_MODEL)

# 尝试加载模型，如果失败则显示错误消息
try:
    model = helper.load_model(model_path)
except Exception as ex:
    st.error(f"无法下载模型,请检查路径: {model_path}")
    st.error(ex)

# 配置图像/视频部分的侧边栏
st.sidebar.header("图像/视频 配置")
source_radio = st.sidebar.radio(
    "选择数据源", settings.SOURCES_LIST)

source_img = None

# 处理不同数据源类型的逻辑
if source_radio == settings.IMAGE:
    # 如果选择图像，允许用户上传图像文件
    source_img = st.sidebar.file_uploader(
        "选择一张图片...", type=("jpg", "jpeg", "png", 'bmp', 'webp'))

    # 设置图像显示的列
    col1, col2 = st.columns(2)

    with col1:
        try:
            # 显示默认图像或上传的图像
            if source_img is None:
                default_image_path = str(settings.DEFAULT_IMAGE)
                default_image = PIL.Image.open(default_image_path)
                st.image(default_image_path, caption="默认图像",
                         use_column_width=True)
            else:
                uploaded_image = PIL.Image.open(source_img)
                st.image(source_img, caption="上传图像",
                         use_column_width=True)
        except Exception as ex:
            st.error("打开图像时发生错误。")
            st.error(ex)

    with col2:
        # 显示默认检测图像或处理后的图像
        if source_img is None:
            default_detected_image_path = str(settings.DEFAULT_DETECT_IMAGE)
            default_detected_image = PIL.Image.open(
                default_detected_image_path)
            st.image(default_detected_image_path, caption='图像检测',
                     use_column_width=True)
        else:
            # 如果用户点击“开始处理”按钮，则进行图像检测
            if st.sidebar.button('开始处理'):
                res = model.predict(uploaded_image,
                                    conf=confidence
                                    )
                boxes = res[0].boxes
                res_plotted = res[0].plot()[:, :, ::-1]
                st.image(res_plotted, caption='要处理的图像',
                         use_column_width=True)
                try:
                    with st.expander("检测结果"):
                        for box in boxes:
                            st.write(box.data)
                except Exception as ex:
                    st.write("尚未上传图像！")

# 如果选择视频，调用帮助函数播放存储的视频
elif source_radio == settings.VIDEO:
    helper.play_stored_video(confidence, model)

# 如果选择摄像头，调用帮助函数播放摄像头视频
elif source_radio == settings.WEBCAM:
    helper.play_webcam(confidence, model)

# 如果选择无效的数据源类型，则显示错误消息
else:
    st.error("请选择有效的数据源类型！")
