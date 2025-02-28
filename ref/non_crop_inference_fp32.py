import onnxruntime as ort
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 配置模型路径和输入大小
MODEL_PATH = "hrnetv2_256x256.onnx"  # 替换为实际的模型路径
INPUT_SIZE = (256, 256)  # 模型输入大小

# 加载 ONNX 模型
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# 关键点连接顺序（FreiHand 21 关键点）
BONE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),  # 食指
    (0, 9), (9, 10), (10, 11), (11, 12),  # 中指
    (0, 13), (13, 14), (14, 15), (15, 16),  # 无名指
    (0, 17), (17, 18), (18, 19), (19, 20)  # 小指
]

# 关键点颜色
KEYPOINT_COLORS = [
    (255, 0, 0), (255, 165, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255),
    (0, 165, 255), (0, 0, 255), (128, 0, 128), (255, 20, 147), (75, 0, 130),
    (123, 104, 238), (0, 191, 255), (64, 224, 208), (127, 255, 0), (173, 216, 230),
    (238, 130, 238), (255, 182, 193), (210, 105, 30), (70, 130, 180), (192, 192, 192), (220, 20, 60)
]

def preprocess_frame(frame):
    """
    预处理视频帧：调整大小、归一化，并转换为模型输入格式。
    """
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, INPUT_SIZE)
    image = image / 255.0  # 归一化到 [0, 1]
    image = np.transpose(image, (2, 0, 1))  # 转换为 (C, H, W)
    image = np.expand_dims(image, axis=0).astype(np.float32)  # 形状 (1, C, H, W)
    return image

def postprocess_output(output, frame):
    """
    解析模型输出，并将关键点绘制到视频帧上。
    """
    output = output[0]  # 移除 batch 维度，形状 [21, 64, 64]
    height, width, _ = frame.shape
    keypoints = []

    for i in range(output.shape[0]):  # 遍历每个关键点
        heatmap = output[i]
        max_val = np.max(heatmap)  # 获取最大响应值
        if max_val > 0.3:  # 检查置信度阈值
            y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)  # 找到最大响应位置
            x = int(x * width / 64)  # 映射回原图尺寸
            y = int(y * height / 64)
        else:
            x, y = -1, -1  # 置信度低于阈值时使用无效坐标
        keypoints.append((x, y))

    # 绘制手掌骨架连接线（浅白色）
    for connection in BONE_CONNECTIONS:
        pt1 = keypoints[connection[0]]
        pt2 = keypoints[connection[1]]
        cv2.line(frame, pt1, pt2, (255, 255, 255), 1)  # 画线 (BGR)

    # 绘制关键点到帧上
    for idx, (x, y) in enumerate(keypoints):
        color = KEYPOINT_COLORS[idx % len(KEYPOINT_COLORS)]  # 取不同颜色
        cv2.circle(frame, (x, y), 5, color, -1)  # 画点
        cv2.putText(frame, str(idx), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return frame

def infer_from_camera():
    """
    通过 USB 摄像头进行实时推理。
    """
    cap = cv2.VideoCapture(1)  # 打开摄像头
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取视频帧")
            break

        input_data = preprocess_frame(frame)
        output = session.run([output_name], {input_name: input_data})[0]
        frame = postprocess_output(output, frame)

        cv2.imshow("Hand Landmark Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# 运行摄像头推理
infer_from_camera()
