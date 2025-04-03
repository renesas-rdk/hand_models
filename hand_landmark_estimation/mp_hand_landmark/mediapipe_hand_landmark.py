import os
import cv2
import numpy as np
import onnxruntime as ort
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

# Keypoint connections and colors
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

# Load ONNX model
onnx_model_path = "hand_landmark_full.onnx"
#onnx_model_path = "hand_landmark_lite.onnx"
session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])

# Get model input and output names
input_name = session.get_inputs()[0].name
output_names = [output.name for output in session.get_outputs()]

def detect_hand(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        h, w, _ = frame.shape
        landmarks = results.multi_hand_landmarks[0].landmark
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]

        padding = 30
        x_min = max(0, int(min(x_coords)) - padding)
        y_min = max(0, int(min(y_coords)) - padding)
        x_max = min(w, int(max(x_coords)) + padding)
        y_max = min(h, int(max(y_coords)) + padding)

        return (x_min, y_min, x_max, y_max)
    return None

# Preserve aspect ratio by adding padding
def resize_preserve_aspect_ratio(image, target_size):
    height, width = image.shape[:2]
    ratio = min(target_size[0] / width, target_size[1] / height)

    # Calculate new dimensions
    new_width = int(width * ratio)
    new_height = int(height * ratio)

    # Resize while preserving aspect ratio
    resized = cv2.resize(image, (new_width, new_height))

    # Create blank canvas of target size
    new_image = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)

    # Calculate offset to center the image
    x_offset = (target_size[0] - new_width) // 2
    y_offset = (target_size[1] - new_height) // 2

    # Place the resized image on the canvas
    new_image[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized

    return new_image

def preprocess(frame, bbox):
    x_min, y_min, x_max, y_max = bbox
    hand_roi = frame[y_min:y_max, x_min:x_max]

    cropped_image = resize_preserve_aspect_ratio(hand_roi, (224, 224))
    frame_rgb = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)

    input_data = frame_rgb.astype(np.float32) / 255.0
    input_data = np.transpose(input_data, (2, 0, 1))
    input_data = np.expand_dims(input_data, axis=0)
    return input_data

def draw_landmarks(frame, landmarks, bbox, confidence=None, handedness=None):
    # Draw bounding box
    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

    # Convert landmarks to coordinate pairs
    keypoints = []
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]

    # Calculate the scaling factors based on aspect ratio preservation
    # Same calculation as in resize_preserve_aspect_ratio
    roi_ratio = min(224 / bbox_width, 224 / bbox_height)
    scaled_width = int(bbox_width * roi_ratio)
    scaled_height = int(bbox_height * roi_ratio)

    # Calculate offsets from centering the image on the 224x224 canvas
    x_offset = (224 - scaled_width) // 2
    y_offset = (224 - scaled_height) // 2

    for i in range(21):
        x, y = landmarks[i * 3], landmarks[i * 3 + 1]

        # Handle both normalized and pixel coordinate models
        if x > 1 or y > 1:
            # If coordinates are in pixel space (0-224)
            # First adjust for the padding offsets
            x = max(0, x - x_offset)
            y = max(0, y - y_offset)

            # Then scale back to the original ROI dimensions
            x = x / scaled_width if scaled_width > 0 else 0
            y = y / scaled_height if scaled_height > 0 else 0

        # Map normalized coordinates back to original frame
        x = int(x * bbox_width + bbox[0])
        y = int(y * bbox_height + bbox[1])
        keypoints.append((x, y))

    # Draw skeleton connections
    for connection in BONE_CONNECTIONS:
        pt1 = keypoints[connection[0]]
        pt2 = keypoints[connection[1]]
        cv2.line(frame, pt1, pt2, (255, 255, 255), 1)

    # Draw keypoints
    for idx, (x, y) in enumerate(keypoints):
        color = KEYPOINT_COLORS[idx % len(KEYPOINT_COLORS)]
        cv2.circle(frame, (x, y), 3, color, -1)

    # Display confidence and handedness information if available
    if confidence is not None:
        conf_text = f"Confidence: {confidence:.2f}"
        cv2.putText(frame, conf_text, (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    if handedness is not None:
        hand_text = f"Hand: {'Right' if handedness > 0.5 else 'Left'}"
        cv2.putText(frame, hand_text, (bbox[0], bbox[1] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

def main():
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        bbox = detect_hand(frame)
        if bbox is not None:
            input_data = preprocess(frame, bbox)
            # Run inference with all outputs
            outputs = session.run(output_names, {input_name: input_data})

            # Extract the outputs
            landmarks = outputs[0].flatten()  # Main hand landmarks [1, 63]
            confidence = outputs[1].item()    # Confidence score [1, 1]
            handedness = outputs[2].item()    # Handedness score [1, 1]
            # world_landmarks = outputs[3].flatten()  # World landmarks or additional data [1, 63]

            if np.any(landmarks) and confidence > 0.3:  # Only process if confidence is above threshold
                draw_landmarks(frame, landmarks, bbox, confidence, handedness)

        cv2.imshow("Hand Landmark Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
