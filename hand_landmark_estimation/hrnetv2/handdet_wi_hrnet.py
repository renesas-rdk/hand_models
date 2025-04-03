import os
import onnxruntime as ort
import numpy as np
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp

# Change directory to the current file directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Configure model path and input size
#MODEL_PATH = "hrnetv2_onehand10k.onnx"
MODEL_PATH = "hrnetv2_onehand10k_simplified.onnx"
#MODEL_PATH = "hrnetv2_onehand10k_int.onnx"

# Load ONNX model
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Get model input shape from model metadata
model_input_shape = session.get_inputs()[0].shape
INPUT_HEIGHT = model_input_shape[2] if model_input_shape[2] != -1 else 256
INPUT_WIDTH = model_input_shape[3] if model_input_shape[3] != -1 else 256
INPUT_SIZE = (INPUT_WIDTH, INPUT_HEIGHT)

# Add after loading the model and getting input shape
output_shape = session.get_outputs()[0].shape
HEATMAP_SIZE = output_shape[2]  # Assuming output shape is [1, num_keypoints, H, W]
HEATMAP_SCALE = INPUT_WIDTH / HEATMAP_SIZE  # Calculate scale factor

# Keypoint connections order (FreiHand 21 keypoints)
BONE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20)  # Little finger
]

KEYPOINT_COLORS = [
    (255, 0, 0), (255, 165, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255),
    (0, 165, 255), (0, 0, 255), (128, 0, 128), (255, 20, 147), (75, 0, 130),
    (123, 104, 238), (0, 191, 255), (64, 224, 208), (127, 255, 0), (173, 216, 230),
    (238, 130, 238), (255, 182, 193), (210, 105, 30), (70, 130, 180), (192, 192, 192), (220, 20, 60)
]

def detect_hand(frame):
    """
    Detect hand position using MediaPipe
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        # Get hand bounding box
        h, w, _ = frame.shape
        landmarks = results.multi_hand_landmarks[0].landmark
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]

        # Calculate bounding box and slightly expand the area
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))

        # Expand bounding box to include the entire hand
        padding = 30
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)

        return (x_min, y_min, x_max, y_max)
    return None

def preprocess_roi(frame, bbox):
    """
    Preprocess the detected hand region
    """
    x_min, y_min, x_max, y_max = bbox
    hand_roi = frame[y_min:y_max, x_min:x_max]

    # Resize while maintaining aspect ratio
    h, w = hand_roi.shape[:2]
    scale = INPUT_HEIGHT / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    # Resize image
    resized = cv2.resize(hand_roi, (new_w, new_h))

    # Create square canvas with INPUT_SIZE dimensions
    square_img = np.zeros((INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=np.uint8)

    # Place the resized image in the center
    y_offset = (INPUT_HEIGHT - new_h) // 2
    x_offset = (INPUT_WIDTH - new_w) // 2
    square_img[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    # Convert to model input format
    image = cv2.cvtColor(square_img, cv2.COLOR_BGR2RGB)
    image = image / 255.0

    # Apply ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406]).reshape((1, 1, 3))
    std = np.array([0.229, 0.224, 0.225]).reshape((1, 1, 3))
    image = (image - mean) / std

    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0).astype(np.float32)

    return image, square_img, (scale, x_offset, y_offset)

def map_keypoints_to_original(keypoints, bbox, transform_params):
    """
    Map keypoint coordinates back to original image
    """
    scale, x_offset, y_offset = transform_params
    x_min, y_min = bbox[0], bbox[1]
    mapped_keypoints = []

    for x, y in keypoints:
        if x == -1 or y == -1:
            mapped_keypoints.append((-1, -1))
            continue

        # Subtract offset, divide by scale, add ROI original position
        orig_x = int((x - x_offset) / scale + x_min)
        orig_y = int((y - y_offset) / scale + y_min)
        mapped_keypoints.append((orig_x, orig_y))

    return mapped_keypoints

def draw_landmarks(frame, keypoints, bbox=None):
    """
    Draw keypoints and skeleton on the image
    """
    # Draw bounding box
    if bbox is not None:
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

    # Draw skeleton connections
    for connection in BONE_CONNECTIONS:
        pt1 = keypoints[connection[0]]
        pt2 = keypoints[connection[1]]
        if pt1[0] != -1 and pt1[1] != -1 and pt2[0] != -1 and pt2[1] != -1:
            cv2.line(frame, pt1, pt2, (255, 255, 255), 1)

    # Draw keypoints
    for idx, (x, y) in enumerate(keypoints):
        if x != -1 and y != -1:
            color = KEYPOINT_COLORS[idx % len(KEYPOINT_COLORS)]
            cv2.circle(frame, (x, y), 3, color, -1)

def infer_from_camera():
    """
    Perform real-time inference using camera
    """
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect hand
        bbox = detect_hand(frame)
        if bbox is None:
            cv2.imshow("Hand Landmark Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Preprocess the detected hand region
        input_data, square_img, transform_params = preprocess_roi(frame, bbox)

        # HRNet inference
        output = session.run([output_name], {input_name: input_data})[0]

        # Process output
        output = output[0]
        keypoints = []
        for i in range(output.shape[0]):
            heatmap = output[i]
            max_val = np.max(heatmap)
            if max_val > 0.1:  # Threshold
                y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
                x = int(x * HEATMAP_SCALE)
                y = int(y * HEATMAP_SCALE)
            else:
                x, y = -1, -1
            keypoints.append((x, y))

        # Map keypoints back to original image coordinates
        mapped_keypoints = map_keypoints_to_original(keypoints, bbox, transform_params)

        # Draw results
        draw_landmarks(frame, mapped_keypoints, bbox)

        cv2.imshow("Hand Landmark Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    infer_from_camera()
