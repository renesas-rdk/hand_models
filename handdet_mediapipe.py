import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Define landmark connections for visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky
]

# Custom colors for landmarks
KEYPOINT_COLORS = [
    (255, 0, 0), (255, 165, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255),
    (0, 165, 255), (0, 0, 255), (128, 0, 128), (255, 20, 147), (75, 0, 130),
    (123, 104, 238), (0, 191, 255), (64, 224, 208), (127, 255, 0), (173, 216, 230),
    (238, 130, 238), (255, 182, 193), (210, 105, 30), (70, 130, 180), (192, 192, 192), (220, 20, 60)
]

def draw_landmarks(frame, hand_landmarks):
    """
    Draw hand landmarks and connections with custom styling
    """
    h, w, _ = frame.shape
    landmarks = []

    # Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        start_point = hand_landmarks.landmark[start_idx]
        end_point = hand_landmarks.landmark[end_idx]

        start_pos = (int(start_point.x * w), int(start_point.y * h))
        end_pos = (int(end_point.x * w), int(end_point.y * h))

        cv2.line(frame, start_pos, end_pos, (255, 255, 255), 1)

    # Draw landmarks with custom colors
    for idx, landmark in enumerate(hand_landmarks.landmark):
        x, y = int(landmark.x * w), int(landmark.y * h)
        color = KEYPOINT_COLORS[idx % len(KEYPOINT_COLORS)]
        cv2.circle(frame, (x, y), 3, color, -1)
        landmarks.append((x, y))

    # Draw bounding box
    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
    y_coords = [lm.y * h for lm in hand_landmarks.landmark]

    x_min, x_max = int(min(x_coords)), int(max(x_coords))
    y_min, y_max = int(min(y_coords)), int(max(y_coords))

    # Add padding to bounding box
    padding = 30
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)

    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

def main():
    """
    Main function for real-time hand landmark detection
    """
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = hands.process(frame_rgb)

        # Draw landmarks if hands are detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                draw_landmarks(frame, hand_landmarks)

        # Display the frame
        cv2.imshow('MediaPipe Hand Landmark Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
