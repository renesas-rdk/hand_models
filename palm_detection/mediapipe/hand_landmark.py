"""MediaPipe hand landmark estimation: palm_detection → hand_landmark_full.onnx.

Pipeline:
    1. Palm detection  (palm_detection_full.onnx, reused from palm_detection.py)
    2. For each detected palm:
       a. Compute oriented hand ROI (rotated rect from wrist→middle-finger vector)
       b. Extract a rotated 224x224 crop via affine warp  (pre-processing)
       c. Run hand_landmark_full.onnx                      (inference)
       d. Decode 21 landmarks from [1,63] → [21,3]         (post-processing)
       e. Project landmarks back to original frame via inverse affine
       f. Draw skeleton and keypoints

Model I/O (hand_landmark_full.onnx — official MediaPipe, converted via tf2onnx):
    Input:     [1, 3, 224, 224]  NCHW, RGB, float32, [0.0, 1.0]
    Output[0]: [1, 63]  21 landmarks x 3 (x, y, z)  — x,y in 224x224 pixel coords
    Output[1]: [1, 1]   hand presence / confidence score
    Output[2]: [1, 1]   handedness  (>0.5 → Right, ≤0.5 → Left)
    Output[3]: [1, 63]  world landmarks in meters (not used here)

Usage:
    python hand_landmark.py
"""

import os
import math
import cv2
import numpy as np
import onnxruntime

import palm_detection as pd

# ── Constants ─────────────────────────────────────────────────────────────────
LANDMARK_INPUT_SIZE = 224
NUM_HAND_LANDMARKS = 21
HAND_PRESENCE_THRESH = 0.5

# 21 landmark names (MediaPipe convention)
LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

# Skeleton connections (official MediaPipe hand_connections.py)
HAND_CONNECTIONS = [
    # Palm
    (0, 1), (0, 5), (0, 17),
    (5, 9), (9, 13), (13, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index
    (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
]

# Per-finger colors (BGR)
FINGER_COLORS = {
    "wrist":  (255, 255, 255),  # white
    "thumb":  (0, 255, 255),    # yellow
    "index":  (0, 255, 0),      # green
    "middle": (255, 255, 0),    # cyan
    "ring":   (0, 165, 255),    # orange
    "pinky":  (255, 0, 255),    # magenta
}


def _landmark_color(idx):
    """BGR color for a given landmark index."""
    if idx == 0:
        return FINGER_COLORS["wrist"]
    elif 1 <= idx <= 4:
        return FINGER_COLORS["thumb"]
    elif 5 <= idx <= 8:
        return FINGER_COLORS["index"]
    elif 9 <= idx <= 12:
        return FINGER_COLORS["middle"]
    elif 13 <= idx <= 16:
        return FINGER_COLORS["ring"]
    return FINGER_COLORS["pinky"]


def _connection_color(i, j):
    """BGR color for a skeleton connection."""
    return _landmark_color(max(i, j))


# ── Pre-processing ────────────────────────────────────────────────────────────
# The official MediaPipe pipeline uses ImageToTensorCalculator to extract a
# ROTATED crop from the hand ROI.  We replicate this with cv2.warpAffine.
# The affine matrix M maps: frame pixels → 224x224 crop pixels.
#
#   M = Translate(112,112) @ Scale(224/size) @ Rotate(-θ) @ Translate(-cx,-cy)
#
# Keeping M lets us invert it later to project landmarks back to frame coords.

def roi_to_frame_pixels(roi_cx, roi_cy, roi_size, pad_x, pad_y, scale):
    """Convert ROI params from palm detection's normalized 192x192 letterbox
    space to original camera frame pixel coordinates.

    Args:
        roi_cx, roi_cy: ROI center (normalized, 0-1 within 192x192 letterbox)
        roi_size:        ROI side length (normalized)
        pad_x, pad_y:   letterbox padding in 192-pixel space
        scale:           letterbox scale factor
    Returns:
        cx_px, cy_px: ROI center in frame pixels
        size_px:      ROI side length in frame pixels
    """
    cx_px = (roi_cx * pd.INPUT_SIZE - pad_x) / scale
    cy_px = (roi_cy * pd.INPUT_SIZE - pad_y) / scale
    size_px = roi_size * pd.INPUT_SIZE / scale
    return cx_px, cy_px, size_px


def extract_hand_roi(frame, cx_px, cy_px, size_px, rotation):
    """Extract a rotated 224x224 crop from the frame using an affine warp.

    The affine matrix M implements the composition:
        x_crop = s·(cos θ·(x-cx) + sin θ·(y-cy)) + 112
        y_crop = s·(-sin θ·(x-cx) + cos θ·(y-cy)) + 112
    where s = 224 / size_px and θ = rotation.

    Args:
        frame:    original camera frame (BGR)
        cx_px:    ROI center x in frame pixels
        cy_px:    ROI center y in frame pixels
        size_px:  ROI side length in frame pixels
        rotation: rotation angle in radians
    Returns:
        crop: (224, 224, 3) BGR image
        M:    2x3 forward affine matrix (frame → crop)
    """
    cos_r = math.cos(rotation)
    sin_r = math.sin(rotation)
    s = LANDMARK_INPUT_SIZE / size_px if size_px > 0 else 1.0
    half = LANDMARK_INPUT_SIZE / 2.0

    M = np.array([
        [ s * cos_r,   s * sin_r,
          -s * (cos_r * cx_px + sin_r * cy_px) + half],
        [-s * sin_r,   s * cos_r,
           s * (sin_r * cx_px - cos_r * cy_px) + half],
    ], dtype=np.float64)

    crop = cv2.warpAffine(frame, M,
                          (LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))
    return crop, M


def preprocess_landmark(crop):
    """Convert a 224x224 BGR crop into model input tensor.

    Steps: BGR→RGB → /255.0 → HWC→CHW → add batch dim
    Returns: [1, 3, 224, 224] float32 in [0.0, 1.0]
    """
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return tensor


# ── Post-processing ───────────────────────────────────────────────────────────
# The model outputs 21 landmarks as a flat [1, 63] tensor.
# Each landmark has 3 values: (x, y, z) where x, y are in 224x224 pixel coords
# and z is a relative depth.
#
# Official MediaPipe then:
#   1. Normalizes x,y by /224 to get [0,1] coords within the crop
#   2. Removes letterbox padding (LandmarkLetterboxRemovalCalculator)
#   3. Projects from crop space to full image (LandmarkProjectionCalculator)
#
# Since our affine crop has no internal letterboxing (the rotation handles it),
# we simply invert the affine matrix to project (x,y) from 224-pixel crop space
# back to original frame pixel space in one step.

def decode_landmarks(raw_landmarks):
    """Reshape raw model output [1, 63] → [21, 3].

    Returns (21, 3) where:
        col 0: x in [0, 224] pixel coords within the crop
        col 1: y in [0, 224] pixel coords within the crop
        col 2: z relative depth
    """
    return raw_landmarks.flatten().reshape(NUM_HAND_LANDMARKS, 3).astype(np.float64)


def project_landmarks_to_frame(landmarks_224, affine_M):
    """Project landmarks from 224x224 crop space to original frame pixels.

    Inverts the forward affine M (frame → crop) to get the backward
    mapping (crop → frame), then applies it to the landmark (x, y) coords.

    Args:
        landmarks_224: (21, 3) with x,y in crop pixel coords
        affine_M:      2x3 forward affine matrix from extract_hand_roi()
    Returns:
        (21, 2) landmark positions in original frame pixel coords
    """
    # Extend 2x3 → 3x3 and invert
    M_full = np.vstack([affine_M, [0, 0, 1]])
    M_inv = np.linalg.inv(M_full)

    # Apply inverse to homogeneous coordinates
    xy = landmarks_224[:, :2]                          # (21, 2)
    ones = np.ones((NUM_HAND_LANDMARKS, 1))            # (21, 1)
    xy_h = np.hstack([xy, ones])                       # (21, 3)
    xy_frame = (M_inv[:2, :] @ xy_h.T).T              # (21, 2)
    return xy_frame


# ── Visualization ─────────────────────────────────────────────────────────────

def draw_hand_landmarks(frame, landmarks_px, confidence, handedness):
    """Draw the 21-point hand skeleton on the frame.

    Args:
        frame:        BGR image (modified in-place)
        landmarks_px: (21, 2) landmark coords in frame pixels
        confidence:   hand presence score [0, 1]
        handedness:   handedness score (>0.5 → Right)
    """
    pts = landmarks_px.astype(np.int32)

    # Skeleton connections
    for (i, j) in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[i]), tuple(pts[j]),
                 _connection_color(i, j), 2, cv2.LINE_AA)

    # Keypoints (wrist + fingertips are larger)
    for idx in range(NUM_HAND_LANDMARKS):
        color = _landmark_color(idx)
        r = 5 if idx in (0, 4, 8, 12, 16, 20) else 3
        cv2.circle(frame, tuple(pts[idx]), r, color, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(pts[idx]), r, (0, 0, 0), 1, cv2.LINE_AA)

    # Handedness + confidence label near wrist
    hand_str = "Right" if handedness > 0.5 else "Left"
    label = f"{hand_str} ({confidence:.2f})"
    wx, wy = pts[0]
    cv2.putText(frame, label, (wx + 10, wy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # ── Load models ──
    palm_session = onnxruntime.InferenceSession(
        "palm_detection_full.onnx", providers=['CPUExecutionProvider'])
    palm_input = palm_session.get_inputs()[0].name

    lm_session = onnxruntime.InferenceSession(
        "hand_landmark_full.onnx", providers=['CPUExecutionProvider'])
    lm_input = lm_session.get_inputs()[0].name
    lm_output_names = [o.name for o in lm_session.get_outputs()]

    print(f"Palm detection: input={palm_input}  "
          f"shape={palm_session.get_inputs()[0].shape}")
    print(f"Hand landmark:  input={lm_input}  "
          f"shape={lm_session.get_inputs()[0].shape}")
    for i, o in enumerate(lm_session.get_outputs()):
        print(f"  output[{i}]: {o.name}  shape={o.shape}")

    # Palm detection anchors
    anchors = pd.generate_anchors()

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Stage 1: Palm detection ──
        palm_tensor, scale, pad_x, pad_y = pd.preprocess(frame)
        p_out = palm_session.run(None, {palm_input: palm_tensor})
        regression = p_out[0][0]       # (2016, 18)
        raw_scores = p_out[1][0]       # (2016, 1)

        scores = pd.compute_scores(raw_scores.squeeze())
        valid = scores > pd.SCORE_THRESH

        if np.any(valid):
            all_boxes, all_kps = pd.decode_detections(regression, anchors)
            nms_boxes, nms_kps, nms_scores = pd.weighted_nms(
                all_boxes[valid], all_kps[valid], scores[valid])

            for box, kps, det_score in zip(nms_boxes, nms_kps, nms_scores):
                # ── Stage 2: Hand landmark estimation ──

                # 2a. Compute oriented hand ROI from palm detection
                roi_cx, roi_cy, roi_size, rotation = pd.compute_hand_roi(
                    box, kps)

                # Convert ROI from normalized letterbox space to frame pixels
                cx_px, cy_px, size_px = roi_to_frame_pixels(
                    roi_cx, roi_cy, roi_size, pad_x, pad_y, scale)
                if size_px < 10:
                    continue

                # 2b. Pre-processing: extract rotated 224x224 crop
                crop, affine_M = extract_hand_roi(
                    frame, cx_px, cy_px, size_px, rotation)
                lm_tensor = preprocess_landmark(crop)

                # 2c. Inference
                results = lm_session.run(lm_output_names,
                                         {lm_input: lm_tensor})
                raw_landmarks = results[0]        # [1, 63]
                presence = results[1].item()      # hand presence score
                handedness = results[2].item()    # >0.5 → Right

                if presence < HAND_PRESENCE_THRESH:
                    continue

                # 2d. Post-processing: decode + project to frame
                landmarks_224 = decode_landmarks(raw_landmarks)
                landmarks_frame = project_landmarks_to_frame(
                    landmarks_224, affine_M)

                # 2e. Visualize
                draw_hand_landmarks(frame, landmarks_frame,
                                    presence, handedness)

                # Also draw the raw palm detection box for reference
                orig_h, orig_w = frame.shape[:2]
                x1, y1 = pd.letterbox_to_original(
                    box[0], box[1], pad_x, pad_y, scale, orig_w, orig_h)
                x2, y2 = pd.letterbox_to_original(
                    box[2], box[3], pad_x, pad_y, scale, orig_w, orig_h)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                              (0, 255, 0), 1)

        cv2.imshow("Hand Landmarks", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
