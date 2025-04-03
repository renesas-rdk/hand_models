import os
import onnxruntime as ort
import numpy as np
import cv2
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

# Model configuration
MODEL_PATH = "rtmpose.onnx"  # Your SimCC model path
INPUT_SIZE = (256, 256)
NUM_KEYPOINTS = 21  # Number of hand keypoints

# Load ONNX model
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name
output_names = [output.name for output in session.get_outputs()]  # Expect x and y outputs

# Hand keypoint connections (FreiHand 21 keypoints)
BONE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # index
    (0, 9), (9, 10), (10, 11), (11, 12),  # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20)  # pinky
]

KEYPOINT_COLORS = [
    (255, 0, 0), (255, 165, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255),
    (0, 165, 255), (0, 0, 255), (128, 0, 128), (255, 20, 147), (75, 0, 130),
    (123, 104, 238), (0, 191, 255), (64, 224, 208), (127, 255, 0), (173, 216, 230),
    (238, 130, 238), (255, 182, 193), (210, 105, 30), (70, 130, 180), (192, 192, 192), (220, 20, 60)
]

def detect_hand(frame):
    """Hand detection using MediaPipe"""
    # Same as original script
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        h, w, _ = frame.shape
        landmarks = results.multi_hand_landmarks[0].landmark
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]

        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))

        padding = 30
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)

        return (x_min, y_min, x_max, y_max)
    return None

def preprocess_roi(frame, bbox):
    """Preprocess the detected hand region"""
    # Same as original script
    x_min, y_min, x_max, y_max = bbox
    hand_roi = frame[y_min:y_max, x_min:x_max]

    h, w = hand_roi.shape[:2]
    scale = 256 / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized = cv2.resize(hand_roi, (new_w, new_h))
    square_img = np.zeros((256, 256, 3), dtype=np.uint8)

    y_offset = (256 - new_h) // 2
    x_offset = (256 - new_w) // 2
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

def process_simcc_output(x_coords, y_coords):
    """Process SimCC model output to get keypoint coordinates"""
    keypoints = []

    # Process each keypoint
    for i in range(NUM_KEYPOINTS):
        # Get 1D distribution for current keypoint
        x_dist = x_coords[i]  # Shape: [512]
        y_dist = y_coords[i]  # Shape: [512]

        # Find maximum response location
        x_max_idx = np.argmax(x_dist)
        y_max_idx = np.argmax(y_dist)

        # Get confidence from response strength
        x_conf = float(x_dist[x_max_idx])
        y_conf = float(y_dist[y_max_idx])
        avg_conf = (x_conf + y_conf) / 2

        # Scale coordinates from 512 to 256 resolution
        x = int(x_max_idx * 256 / 512)
        y = int(y_max_idx * 256 / 512)

        # Filter weak detections
        if avg_conf > -0.5:
            keypoints.append((x, y))
        else:
            keypoints.append((-1, -1))

    return keypoints

def map_keypoints_to_original(keypoints, bbox, transform_params):
    """
    Maps keypoints from the normalized square image back to original image coordinates

    Args:
        keypoints: List of (x,y) keypoint coordinates in square image space
        bbox: Original detection bounding box (x_min, y_min, x_max, y_max)
        transform_params: Tuple of (scale, x_offset, y_offset) used during preprocessing

    Returns:
        List of mapped (x,y) coordinates in original image space
    """
    scale, x_offset, y_offset = transform_params
    x_min, y_min = bbox[0], bbox[1]
    mapped_keypoints = []

    for x, y in keypoints:
        if x == -1 or y == -1:
            mapped_keypoints.append((-1, -1))
            continue

        # Reverse the preprocessing transformations
        orig_x = int((x - x_offset) / scale + x_min)
        orig_y = int((y - y_offset) / scale + y_min)
        mapped_keypoints.append((orig_x, orig_y))

    return mapped_keypoints

def draw_landmarks(frame, keypoints, bbox=None):
    """
    Draws the detected hand landmarks and connections on the frame

    Args:
        frame: Input image to draw on
        keypoints: List of (x,y) keypoint coordinates
        bbox: Optional bounding box to draw
    """
    # Draw bounding box if provided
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
    """Real-time inference from camera"""
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        bbox = detect_hand(frame)
        if bbox is None:
            cv2.imshow("Hand Landmark Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        input_data, square_img, transform_params = preprocess_roi(frame, bbox)
        outputs = session.run(output_names, {input_name: input_data})
        x_coords, y_coords = outputs[0][0], outputs[1][0]
        keypoints = process_simcc_output(x_coords, y_coords)
        mapped_keypoints = map_keypoints_to_original(keypoints, bbox, transform_params)
        draw_landmarks(frame, mapped_keypoints, bbox)

        cv2.imshow("Hand ROI", square_img)
        cv2.imshow("Hand Landmark Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    infer_from_camera()