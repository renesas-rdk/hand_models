"""MediaPipe palm detection: palm_detection_full.onnx with onnxruntime.

Pipeline:
    1. Letterbox-resize camera frame to 192x192
    2. Run palm_detection_full.onnx  (SSD-style single-shot detector)
    3. Decode 2016 anchor-based detections: bounding boxes + 7 keypoints
    4. Score filtering (sigmoid, threshold 0.5)
    5. Weighted non-max suppression (IoU 0.3, score-weighted merge)
    6. Compute oriented hand ROI (rotated rect from wrist→middle-finger vector)
    7. Draw results

Model I/O (palm_detection_full.onnx — official MediaPipe, raw without post-processing):
    Input:     [1, 3, 192, 192]  NCHW, RGB, float32, [0.0, 1.0]
    Output[0]: [1, 2016, 18]  regression — per-anchor [x, y, w, h, kp0..kp6]
    Output[1]: [1, 2016, 1]   classification — raw logits (sigmoid → score)

    reverse_output_order: true  →  raw layout is [x, y, w, h, ...]
    apply_exponential_on_box_size: false
    fixed_anchor_size: true  (w=h=1.0, point-anchors)
    2016 anchors: strides [8,16,16,16], same-stride merging

7 Palm Keypoints:
    KP0=Wrist, KP1=Index MCP, KP2=Middle MCP, KP3=Ring MCP,
    KP4=Pinky MCP, KP5=Thumb CMC, KP6=Thumb Tip

Usage:
    python palm_detection.py
"""

import os
import math
import cv2
import numpy as np
import onnxruntime

# ── Model constants (from official MediaPipe palm_detection_cpu.pbtxt) ────────
INPUT_SIZE = 192
NUM_KEYPOINTS = 7
SCORE_CLIPPING_THRESH = 100.0
SCORE_THRESH = 0.5
NMS_IOU_THRESH = 0.3

# Keypoint names for visualization
KP_NAMES = ["Wrist", "Index MCP", "Middle MCP", "Ring MCP",
            "Pinky MCP", "Thumb CMC", "Thumb Tip"]
KP_COLORS = [
    (255, 0, 0),    # KP0 Wrist - blue
    (0, 255, 0),    # KP1 Index MCP - green
    (0, 255, 255),  # KP2 Middle MCP - yellow
    (0, 165, 255),  # KP3 Ring MCP - orange
    (255, 0, 255),  # KP4 Pinky MCP - magenta
    (255, 255, 0),  # KP5 Thumb CMC - cyan
    (0, 0, 255),    # KP6 Thumb Tip - red
]

# ── Pre-processing ────────────────────────────────────────────────────────────

def letterbox(image, target_size):
    """Resize image with unchanged aspect ratio using zero-padding.
    Returns: padded image, scale factor, left padding, top padding.
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, scale, left, top


def preprocess(image):
    """Convert a BGR camera frame into the model input tensor.
    Returns: input_tensor (1,3,192,192) float32 [0,1], scale, pad_x, pad_y.
    """
    padded, scale, pad_x, pad_y = letterbox(image, (INPUT_SIZE, INPUT_SIZE))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0          # [0, 1] normalization
    tensor = np.transpose(tensor, (2, 0, 1))          # HWC -> CHW
    tensor = np.expand_dims(tensor, axis=0)            # add batch dim -> NCHW
    return tensor, scale, pad_x, pad_y

# ── Anchor generation ─────────────────────────────────────────────────────────
# Matches MediaPipe SsdAnchorsCalculator with the palm_detection_cpu.pbtxt config:
#   num_layers: 4,  strides: [8, 16, 16, 16],  aspect_ratios: [1.0]
#   min_scale: 0.1484375,  max_scale: 0.75
#   input_size: 192x192,  anchor_offset: 0.5
#   fixed_anchor_size: true  (all anchors have w=h=1.0)
#   interpolated_scale_aspect_ratio: 1.0  (default, adds one extra anchor per layer)
#
# Same-stride layers are merged: layer 0 (stride 8) gets 2 anchors/cell,
# layers 1-3 (all stride 16, merged) get 6 anchors/cell.
# Total: 24*24*2 + 12*12*6 = 1152 + 864 = 2016 anchors.

def generate_anchors(input_size=INPUT_SIZE, strides=[8, 16, 16, 16],
                     anchor_offset_x=0.5, anchor_offset_y=0.5):
    """Generate SSD anchors matching MediaPipe's palm detection config.
    Returns: ndarray of shape (2016, 2) with (x_center, y_center) in [0,1].
    Since fixed_anchor_size=true, w=h=1.0 for all anchors (not stored).
    """
    anchors = []
    layer_id = 0
    num_strides = len(strides)
    while layer_id < num_strides:
        # Merge consecutive layers with the same stride.
        # Each layer contributes 2 anchors (1 base + 1 interpolated).
        last_same = layer_id
        while last_same < num_strides and strides[last_same] == strides[layer_id]:
            last_same += 1
        anchors_per_cell = 2 * (last_same - layer_id)  # 2 per sub-layer

        stride = strides[layer_id]
        feat_size = math.ceil(input_size / stride)
        for y in range(feat_size):
            for x in range(feat_size):
                cx = (x + anchor_offset_x) / feat_size
                cy = (y + anchor_offset_y) / feat_size
                for _ in range(anchors_per_cell):
                    anchors.append((cx, cy))
        layer_id = last_same
    return np.array(anchors, dtype=np.float32)

# ── Decoding ──────────────────────────────────────────────────────────────────
# Official config: reverse_output_order=true, apply_exponential_on_box_size=false
# Raw regression layout per anchor (18 values):
#   [x_center, y_center, w, h, kp0_x, kp0_y, ..., kp6_x, kp6_y]
# All values are pixel offsets relative to 192x192 input.
# Decoding: cx = raw_x / 192 + anchor_cx,  w = raw_w / 192  (no exp, anchor w=1)

def decode_detections(regression, anchors):
    """Decode raw regression tensor into boxes and keypoints.
    Args:
        regression: (N, 18) raw regression output
        anchors:    (N, 2)  anchor centers (x_center, y_center) normalized
    Returns:
        boxes:      (N, 4)  [xmin, ymin, xmax, ymax] normalized
        keypoints:  (N, 7, 2) [x, y] per keypoint, normalized
    """
    # Box center and size
    cx = regression[:, 0] / INPUT_SIZE + anchors[:, 0]
    cy = regression[:, 1] / INPUT_SIZE + anchors[:, 1]
    w  = regression[:, 2] / INPUT_SIZE
    h  = regression[:, 3] / INPUT_SIZE

    xmin = cx - w / 2.0
    ymin = cy - h / 2.0
    xmax = cx + w / 2.0
    ymax = cy + h / 2.0
    boxes = np.stack([xmin, ymin, xmax, ymax], axis=1)

    # Keypoints (7 keypoints, 2 values each at indices 4..17)
    keypoints = np.zeros((regression.shape[0], NUM_KEYPOINTS, 2), dtype=np.float32)
    for k in range(NUM_KEYPOINTS):
        keypoints[:, k, 0] = regression[:, 4 + 2 * k] / INPUT_SIZE + anchors[:, 0]
        keypoints[:, k, 1] = regression[:, 5 + 2 * k] / INPUT_SIZE + anchors[:, 1]

    return boxes, keypoints

# ── Score processing ──────────────────────────────────────────────────────────

def compute_scores(raw_scores):
    """Clip raw logits and apply sigmoid (matches MediaPipe score_clipping_thresh=100)."""
    clipped = np.clip(raw_scores, -SCORE_CLIPPING_THRESH, SCORE_CLIPPING_THRESH)
    return 1.0 / (1.0 + np.exp(-clipped))

# ── Weighted Non-Max Suppression ──────────────────────────────────────────────
# Matches MediaPipe's WeightedNonMaxSuppression in non_max_suppression_calculator.cc:
#   overlap_type: INTERSECTION_OVER_UNION
#   algorithm: WEIGHTED
#   min_suppression_threshold: 0.3
# For the top-scoring remaining detection, find all detections with IoU > threshold,
# compute score-weighted average of their box corners + keypoints, output the merged
# detection, then remove those candidates and repeat.

def _iou(box_a, boxes_b):
    """Compute IoU between one box and an array of boxes.
    box_a: (4,) [xmin, ymin, xmax, ymax]
    boxes_b: (M, 4)
    """
    xi1 = np.maximum(box_a[0], boxes_b[:, 0])
    yi1 = np.maximum(box_a[1], boxes_b[:, 1])
    xi2 = np.minimum(box_a[2], boxes_b[:, 2])
    yi2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.maximum(xi2 - xi1, 0) * np.maximum(yi2 - yi1, 0)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def weighted_nms(boxes, keypoints, scores, iou_thresh=NMS_IOU_THRESH):
    """MediaPipe-style weighted non-max suppression.
    Args:
        boxes:     (N, 4)    [xmin, ymin, xmax, ymax] normalized
        keypoints: (N, 7, 2) keypoints normalized
        scores:    (N,)      detection scores
    Returns:
        out_boxes:     list of (4,) arrays
        out_keypoints: list of (7, 2) arrays
        out_scores:    list of floats
    """
    order = np.argsort(-scores)  # descending
    remaining = list(order)

    out_boxes = []
    out_keypoints = []
    out_scores = []

    while remaining:
        # The top-scoring detection is the "seed"
        top_idx = remaining[0]
        top_box = boxes[top_idx]
        top_score = scores[top_idx]

        if top_score < SCORE_THRESH:
            break

        # Find all detections overlapping with the seed
        rem_arr = np.array(remaining)
        ious = _iou(top_box, boxes[rem_arr])
        overlap_mask = ious > iou_thresh
        candidate_indices = rem_arr[overlap_mask]
        non_overlap_indices = rem_arr[~overlap_mask]

        # Weighted average of box corners and keypoints
        cand_scores = scores[candidate_indices]
        total_score = cand_scores.sum()

        w_box = np.zeros(4, dtype=np.float64)
        w_kps = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float64)
        for idx, s in zip(candidate_indices, cand_scores):
            w_box += boxes[idx] * s
            w_kps += keypoints[idx] * s
        w_box /= total_score
        w_kps /= total_score

        out_boxes.append(w_box.astype(np.float32))
        out_keypoints.append(w_kps.astype(np.float32))
        out_scores.append(float(top_score))

        # Remove candidates, keep non-overlapping
        remaining = list(non_overlap_indices)

    return out_boxes, out_keypoints, out_scores

# ── Coordinate mapping ────────────────────────────────────────────────────────

def letterbox_to_original(x_norm, y_norm, pad_x, pad_y, scale, orig_w, orig_h):
    """Map normalized coordinates from letterboxed 192x192 to original image pixels."""
    x_px = x_norm * INPUT_SIZE
    y_px = y_norm * INPUT_SIZE
    x_orig = (x_px - pad_x) / scale
    y_orig = (y_px - pad_y) / scale
    x_orig = np.clip(x_orig, 0, orig_w)
    y_orig = np.clip(y_orig, 0, orig_h)
    return x_orig, y_orig

# ── Oriented hand ROI ─────────────────────────────────────────────────────────
# MediaPipe computes a rotated rectangle from the palm detection to feed
# the hand landmark model.  The rotation is derived from the wrist (KP0)
# to middle-finger-MCP (KP2) vector, targeting π/2 (pointing up).
# The rect is then scaled up (2.6x) and shifted (-0.5 along rotation axis)
# so that it covers the full hand including fingers.
#
# Reference: DetectionsToRectsCalculator + RectTransformationCalculator
# in the official MediaPipe hand_landmark pipeline.

HAND_ROI_SCALE = 2.6    # scale factor applied to the palm box size
HAND_ROI_SHIFT = 0.5    # shift along rotation axis as fraction of box_size


def _normalize_radians(angle):
    """Normalize angle to [-π, π]."""
    return angle - 2 * math.pi * math.floor((angle + math.pi) / (2 * math.pi))


def compute_hand_roi(box, kps):
    """Compute an oriented hand ROI from a palm detection.
    Args:
        box: (4,) [xmin, ymin, xmax, ymax] normalized
        kps: (7, 2) keypoints normalized [x, y]
    Returns:
        center_x, center_y: ROI center (normalized)
        size: ROI side length (normalized, square)
        rotation: rotation angle in radians
    """
    # Palm box center and size
    box_cx = (box[0] + box[2]) / 2.0
    box_cy = (box[1] + box[3]) / 2.0
    box_w = box[2] - box[0]
    box_h = box[3] - box[1]
    box_size = max(box_w, box_h)

    # Rotation from KP0 (wrist) → KP2 (middle finger MCP)
    # Target angle is π/2 (fingers pointing up in normalized coords)
    kp0_x, kp0_y = kps[0]  # wrist
    kp2_x, kp2_y = kps[2]  # middle finger MCP
    rotation = 0.5 * math.pi - math.atan2(-(kp2_y - kp0_y), kp2_x - kp0_x)
    rotation = _normalize_radians(rotation)

    # Scale up to cover the full hand
    roi_size = box_size * HAND_ROI_SCALE

    # Shift center toward the fingers (along rotation axis, based on box_size)
    shift = HAND_ROI_SHIFT * box_size
    roi_cx = box_cx + shift * math.sin(rotation)
    roi_cy = box_cy - shift * math.cos(rotation)

    return roi_cx, roi_cy, roi_size, rotation


def _rotated_rect_corners(cx, cy, size, rotation):
    """Return 4 corners of a rotated square in normalized coords."""
    half = size / 2.0
    # Corners before rotation (relative to center)
    corners = np.array([
        [-half, -half],
        [ half, -half],
        [ half,  half],
        [-half,  half],
    ], dtype=np.float64)
    cos_r = math.cos(rotation)
    sin_r = math.sin(rotation)
    rot = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    rotated = corners @ rot.T
    rotated[:, 0] += cx
    rotated[:, 1] += cy
    return rotated  # (4, 2) [x, y]

# ── Visualization ─────────────────────────────────────────────────────────────

def draw_detections(frame, boxes, keypoints_list, scores,
                    pad_x, pad_y, scale):
    """Draw raw palm boxes, oriented hand ROIs, and 7 keypoints on the frame."""
    orig_h, orig_w = frame.shape[:2]

    for box, kps, score in zip(boxes, keypoints_list, scores):
        # ── Raw palm bounding box (thin, dimmer) ──
        x1, y1 = letterbox_to_original(box[0], box[1], pad_x, pad_y, scale, orig_w, orig_h)
        x2, y2 = letterbox_to_original(box[2], box[3], pad_x, pad_y, scale, orig_w, orig_h)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                      (0, 255, 0), 1)

        # ── Oriented hand ROI (thick, bright) ──
        roi_cx, roi_cy, roi_size, rotation = compute_hand_roi(box, kps)
        corners_norm = _rotated_rect_corners(roi_cx, roi_cy, roi_size, rotation)
        corners_px = np.zeros_like(corners_norm)
        for i in range(4):
            corners_px[i, 0], corners_px[i, 1] = letterbox_to_original(
                corners_norm[i, 0], corners_norm[i, 1],
                pad_x, pad_y, scale, orig_w, orig_h)
        pts = corners_px.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

        # Score label at top of the ROI
        label_x = int(corners_px[:, 0].min())
        label_y = int(corners_px[:, 1].min()) - 8
        cv2.putText(frame, f"{score:.2f}", (label_x, max(label_y, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # ── 7 keypoints ──
        for k in range(NUM_KEYPOINTS):
            kx, ky = letterbox_to_original(kps[k, 0], kps[k, 1],
                                           pad_x, pad_y, scale, orig_w, orig_h)
            kx, ky = int(kx), int(ky)
            radius = 6 if k in (0, 2) else 4
            cv2.circle(frame, (kx, ky), radius, KP_COLORS[k], -1)
            if k in (0, 2):
                cv2.putText(frame, KP_NAMES[k], (kx + 5, ky - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, KP_COLORS[k], 1)
    return frame

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Load model
    session = onnxruntime.InferenceSession("palm_detection_full.onnx",
                                           providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print(f"Model input:  {session.get_inputs()[0].name}  shape={session.get_inputs()[0].shape}")
    for i, out in enumerate(session.get_outputs()):
        print(f"Model output[{i}]: {out.name}  shape={out.shape}")

    # Generate anchors (2016 point-anchors matching MediaPipe config)
    anchors = generate_anchors()
    print(f"Anchors generated: {anchors.shape}")

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera 1")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # ── Pre-processing ──
        input_tensor, scale, pad_x, pad_y = preprocess(frame)

        # ── Inference ──
        # outputs[0]: regression [1, 2016, 18]
        # outputs[1]: classification [1, 2016, 1]
        outputs = session.run(None, {input_name: input_tensor})
        regression = outputs[0][0]       # (2016, 18)
        raw_scores = outputs[1][0]       # (2016, 1)

        # ── Post-processing ──
        # 1. Score: clip + sigmoid + threshold
        scores = compute_scores(raw_scores.squeeze())
        valid = scores > SCORE_THRESH

        if np.any(valid):
            # 2. Decode boxes + keypoints for all anchors, then filter
            all_boxes, all_kps = decode_detections(regression, anchors)
            filt_boxes = all_boxes[valid]
            filt_kps = all_kps[valid]
            filt_scores = scores[valid]

            # 3. Weighted NMS
            nms_boxes, nms_kps, nms_scores = weighted_nms(filt_boxes, filt_kps, filt_scores)

            # 4. Draw results
            draw_detections(frame, nms_boxes, nms_kps, nms_scores,
                            pad_x, pad_y, scale)

        cv2.imshow("Palm Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
