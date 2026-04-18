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
    Output[0]: [1, 63]  21 landmarks x 3 (x, y, z)  — x,y in 224x224 pixel coords,
                         z is relative depth (no defined scale)
    Output[1]: [1, 1]   hand presence / confidence score
    Output[2]: [1, 1]   handedness  (>0.5 → Right, ≤0.5 → Left)
    Output[3]: [1, 63]  21 world landmarks x 3 (x, y, z) in meters,
                         origin at hand center, camera-independent hand shape.
                         x = right, y = down, z = toward camera.
                         Visualized as depth-colored 3D inset (blue=near, red=far).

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


# ── World landmark inset ──────────────────────────────────────────────────────
# Orthographic projection (X, Y) of the metric 3D hand skeleton with depth
# (Z) encoded as point color:  blue = near camera, red = far from camera.

WORLD_INSET_SIZE = 200   # inset square side in pixels
WORLD_INSET_MARGIN = 10  # margin from frame corner


def _depth_color(z_norm):
    """Map normalized depth [0, 1] to BGR color (blue=near, red=far)."""
    # z_norm 0 = nearest (blue), 1 = farthest (red)
    r = int(255 * z_norm)
    b = int(255 * (1.0 - z_norm))
    g = int(128 * (1.0 - abs(2 * z_norm - 1)))  # green peaks in the middle
    return (b, g, r)


def draw_world_landmarks(frame, raw_world, handedness):
    """Draw a 3D world-landmark inset in the top-right corner of the frame.

    Orthographic projection onto XY plane with Z color-coded.
    Connections behind other parts appear in muted color, giving a
    simple depth cue.

    Args:
        frame:       BGR image (modified in-place)
        raw_world:   [1, 63] raw world landmarks from model output[3]
        handedness:  handedness score (>0.5 = Right)
    """
    wl = raw_world.flatten().reshape(NUM_HAND_LANDMARKS, 3).astype(np.float64)
    x, y, z = wl[:, 0], wl[:, 1], wl[:, 2]

    # Normalize XY to fit inset with padding
    pad = 20
    draw_size = WORLD_INSET_SIZE - 2 * pad
    xy_min = min(x.min(), y.min())
    xy_max = max(x.max(), y.max())
    span = xy_max - xy_min if xy_max > xy_min else 1e-6
    px = ((x - xy_min) / span * draw_size + pad).astype(np.int32)
    py = ((y - xy_min) / span * draw_size + pad).astype(np.int32)

    # Normalize Z for color mapping (min = near = 0, max = far = 1)
    z_min, z_max = z.min(), z.max()
    z_span = z_max - z_min if z_max > z_min else 1e-6
    z_norm = (z - z_min) / z_span

    # Create inset image (dark background)
    inset = np.full((WORLD_INSET_SIZE, WORLD_INSET_SIZE, 3), 30, dtype=np.uint8)

    # Draw skeleton connections (draw back-to-front for proper layering)
    conn_depths = []
    for (i, j) in HAND_CONNECTIONS:
        avg_z = (z_norm[i] + z_norm[j]) / 2.0
        conn_depths.append((avg_z, i, j))
    conn_depths.sort(reverse=True)  # farthest first

    for avg_z, i, j in conn_depths:
        color = _depth_color(avg_z)
        cv2.line(inset, (px[i], py[i]), (px[j], py[j]), color, 1, cv2.LINE_AA)

    # Draw keypoints back-to-front
    draw_order = np.argsort(-z_norm)  # farthest first
    for idx in draw_order:
        color = _depth_color(z_norm[idx])
        r = 4 if idx in (0, 4, 8, 12, 16, 20) else 3
        cv2.circle(inset, (px[idx], py[idx]), r, color, -1, cv2.LINE_AA)
        cv2.circle(inset, (px[idx], py[idx]), r, (0, 0, 0), 1, cv2.LINE_AA)

    # Color bar legend: blue (near) ... red (far)
    bar_y = WORLD_INSET_SIZE - 12
    for bx in range(pad, pad + draw_size):
        t = (bx - pad) / draw_size
        cv2.line(inset, (bx, bar_y), (bx, bar_y + 6), _depth_color(t), 1)
    cv2.putText(inset, "near", (pad, bar_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 200, 100), 1)
    cv2.putText(inset, "far", (pad + draw_size - 18, bar_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 255), 1)

    # Title
    hand_str = "R" if handedness > 0.5 else "L"
    cv2.putText(inset, f"3D ({hand_str})", (pad, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # Place inset in top-right corner of frame
    fh, fw = frame.shape[:2]
    x0 = fw - WORLD_INSET_SIZE - WORLD_INSET_MARGIN
    y0 = WORLD_INSET_MARGIN
    if x0 >= 0 and y0 + WORLD_INSET_SIZE <= fh:
        frame[y0:y0 + WORLD_INSET_SIZE, x0:x0 + WORLD_INSET_SIZE] = inset


# ── Robot hand retargeting (6 DoF) ───────────────────────────────────────────
# Computes 6 joint angles from the 21 world landmarks (Output[3]):
#   1. Thumb yaw    — abduction / adduction at CMC (in the palm plane)
#   2. Thumb pitch  — flexion / opposition at CMC (out of the palm plane)
#   3-6. Index / Middle / Ring / Pinky — MCP flexion (out of the palm plane)
#
# Algorithm (analytic, vector-based; inspired by AnyTeleop / dex-retargeting,
# DexPilot https://arxiv.org/abs/1910.03135, and the MANO hand convention):
#
#  1. Build a robust palm coordinate frame using SVD on the 5 palm landmarks
#     {wrist, index-MCP, middle-MCP, ring-MCP, pinky-MCP}.  The palm normal is
#     the smallest singular vector of the mean-centered palm points (best-fit
#     plane), making it less noisy than a single cross-product.
#  2. Orient the frame consistently:
#        palm_z = palm normal, flipped so it points AWAY from the palm side
#                 (toward the back of the hand)
#        palm_x = wrist → middle-MCP, projected onto the palm plane
#        palm_y = palm_z × palm_x   (toward the thumb for a right hand)
#     For a left hand palm_y is flipped (MANO convention) so that the yaw
#     sign is consistent across hands.
#  3. For each retargeted DoF, express the relevant bone as a unit vector in
#     the palm frame and extract:
#        yaw   = atan2(py, px)    angle in the palm plane (abduction)
#        pitch = -asin(pz)        angle out of the palm plane toward the
#                                  palm side (flexion: positive = closing)
#     - Thumb uses CMC → TIP (full thumb chain) for larger range
#     - Fingers use MCP → PIP (proximal phalanx, the joint the robot drives)
#  4. An exponential moving-average filter smooths the output for display.
#
# This is a lightweight analytic alternative to the optimization-based
# VectorOptimizer / DexPilotOptimizer approaches in dex-retargeting; it is
# well suited for low-DoF robot hands whose joints map 1:1 to human hand
# abduction / flexion angles (e.g. Ability Hand, Inspire Hand, simple grippers).

ROBOT_DOF_NAMES = ["Thumb Yaw", "Thumb Pitch",
                   "Index", "Middle", "Ring", "Pinky"]
ROBOT_BAR_COLORS = [
    (0, 255, 255),   # thumb yaw   — yellow
    (0, 200, 200),   # thumb pitch — dark yellow
    (0, 255, 0),     # index  — green
    (255, 255, 0),   # middle — cyan
    (0, 165, 255),   # ring   — orange
    (255, 0, 255),   # pinky  — magenta
]

# EMA smoothing factor for joint-angle display (0 = no smoothing, 1 = frozen)
# alpha is the weight of the PREVIOUS value; lower = more responsive.
ROBOT_EMA_ALPHA = 0.3
_prev_joint_angles = {}


def _palm_frame_from_world_landmarks(wl, handedness):
    """Build a robust palm coordinate frame via SVD on the 5 palm landmarks.

    Reference: dex-retargeting `estimate_frame_from_hand_points` and the
    MANO convention (x: palm-forward, z: palm-normal).

    Returns (palm_x, palm_y, palm_z) as unit row vectors, or None on
    degenerate input.
    """
    palm_pts = wl[[0, 5, 9, 13, 17]]                     # wrist + 4 MCPs
    centered = palm_pts - palm_pts.mean(axis=0, keepdims=True)
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    palm_z = vh[2]                                        # smallest singular vec

    # Ensure palm_z points toward the back of the hand (away from the palm).
    # Heuristic hint: cross(wrist→index_MCP, wrist→pinky_MCP) points to the
    # back of the hand for a right hand (reversed for a left hand).
    hint = np.cross(wl[5] - wl[0], wl[17] - wl[0])
    if handedness <= 0.5:
        hint = -hint                                      # flip for left hand
    if np.dot(palm_z, hint) < 0:
        palm_z = -palm_z

    # palm_x: wrist → middle-MCP, projected onto the palm plane and normalized
    x_raw = wl[9] - wl[0]
    palm_x = x_raw - np.dot(x_raw, palm_z) * palm_z
    nx = np.linalg.norm(palm_x)
    if nx < 1e-8:
        return None
    palm_x /= nx

    palm_y = np.cross(palm_z, palm_x)                     # right-hand rule
    # MANO convention: mirror palm_y for the left hand so yaw signs match
    if handedness <= 0.5:
        palm_y = -palm_y
    return palm_x, palm_y, palm_z


def _bone_yaw_pitch(bone_vec, palm_x, palm_y, palm_z):
    """Express a bone in the palm frame and return (yaw_deg, pitch_deg).

    yaw   — angle in the palm plane, measured from palm_x toward palm_y
    pitch — angle out of the palm plane, positive when the bone bends
            toward the palm side (i.e. the -palm_z direction)
    """
    n = np.linalg.norm(bone_vec)
    if n < 1e-8:
        return 0.0, 0.0
    u = bone_vec / n
    px = float(np.dot(u, palm_x))
    py = float(np.dot(u, palm_y))
    pz = float(np.dot(u, palm_z))
    yaw = math.degrees(math.atan2(py, px))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -pz))))
    return yaw, pitch


def _joint_flex_angle(v_parent, v_child):
    """Unsigned flexion angle at a joint (0° = extended, 90° = fully flexed).

    Computes the angle between the parent bone's outward direction and the
    child bone's outward direction.  Sign-independent, does NOT require a
    palm frame, so it is robust to any palm-normal orientation error.

        extended:  v_parent ∥ v_child            -> 0°
        90° flex:  v_parent ⟂ v_child            -> 90°
    """
    n1 = np.linalg.norm(v_parent)
    n2 = np.linalg.norm(v_child)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_a = np.clip(np.dot(v_parent, v_child) / (n1 * n2), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_a)))


def retarget_to_robot(raw_world, handedness):
    """Compute 6-DoF robot-hand joint angles from world landmarks.

    All angles in degrees.  Interpretation:
        Thumb Yaw   : +  abducted toward palm_y (thumb side),  - adducted
        Thumb Pitch : +  opposed / flexed toward the palm,     - extended
        Finger MCP  : +  flexed toward the palm (grip),         0 extended

    Args:
        raw_world:   [1, 63] world landmarks from model output[3] (meters)
        handedness:  handedness score (>0.5 = Right)
    Returns:
        dict with keys matching ROBOT_DOF_NAMES, values in degrees.
    """
    global _prev_joint_angles

    wl = raw_world.flatten().reshape(NUM_HAND_LANDMARKS, 3).astype(np.float64)

    frame = _palm_frame_from_world_landmarks(wl, handedness)
    if frame is None:
        return {n: 0.0 for n in ROBOT_DOF_NAMES}
    palm_x, palm_y, palm_z = frame

    # ── Thumb CMC yaw: bone = CMC (1) → TIP (4) ──
    # Full thumb direction in the palm plane gives a stable abduction axis.
    thumb_yaw, _ = _bone_yaw_pitch(
        wl[4] - wl[1], palm_x, palm_y, palm_z)

    # ── Thumb pitch (opposition): bone = MCP (2) → TIP (4) ──
    # The DISTAL thumb segments rotate much further out of the palm plane
    # during opposition than the full CMC→TIP vector, so using MCP→TIP
    # yields a far wider pitch signal for the bar gauge.
    _, thumb_pitch = _bone_yaw_pitch(
        wl[4] - wl[2], palm_x, palm_y, palm_z)

    # ── Finger MCP flexion ──
    # Use the sign-independent angle between the metacarpal (wrist→MCP) and
    # the proximal phalanx (MCP→PIP).  0° = extended (bones collinear),
    # ~90° = fist.  This avoids any dependence on the palm_z sign and gives
    # the full anatomical range without clamping.
    index_flex  = _joint_flex_angle(wl[5]  - wl[0], wl[6]  - wl[5])
    middle_flex = _joint_flex_angle(wl[9]  - wl[0], wl[10] - wl[9])
    ring_flex   = _joint_flex_angle(wl[13] - wl[0], wl[14] - wl[13])
    pinky_flex  = _joint_flex_angle(wl[17] - wl[0], wl[18] - wl[17])

    raw = {
        "Thumb Yaw":   thumb_yaw,
        "Thumb Pitch": thumb_pitch,
        "Index":       index_flex,
        "Middle":      middle_flex,
        "Ring":        ring_flex,
        "Pinky":       pinky_flex,
    }

    # Exponential moving-average filter for stable display
    # (dex-retargeting uses a similar LPFilter with alpha=0.1 by default).
    if not _prev_joint_angles:
        _prev_joint_angles = dict(raw)
    smoothed = {}
    for k, v in raw.items():
        prev = _prev_joint_angles.get(k, v)
        smoothed[k] = ROBOT_EMA_ALPHA * prev + (1.0 - ROBOT_EMA_ALPHA) * v
    _prev_joint_angles = smoothed
    return smoothed


ROBOT_PANEL_W = 180
ROBOT_PANEL_H = 130


def draw_robot_joint_angles(frame, joint_angles, handedness):
    """Draw a compact panel in the bottom-right showing 6 DoF bar gauges.

    Each bar spans 0-90 for flexion (index/middle/ring/pinky)
    and -90..+90 for thumb yaw/pitch.

    Args:
        frame:        BGR image (modified in-place)
        joint_angles: dict from retarget_to_robot()
        handedness:   handedness score
    """
    fh, fw = frame.shape[:2]
    x0 = fw - ROBOT_PANEL_W - WORLD_INSET_MARGIN
    y0 = fh - ROBOT_PANEL_H - WORLD_INSET_MARGIN
    if x0 < 0 or y0 < 0:
        return

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + ROBOT_PANEL_W, y0 + ROBOT_PANEL_H),
                  (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    hand_str = "R" if handedness > 0.5 else "L"
    cv2.putText(frame, f"6-DoF ({hand_str})", (x0 + 5, y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    bar_x = x0 + 75      # bar start x
    bar_w = 90            # max bar width in pixels
    row_h = 17            # row height

    for i, name in enumerate(ROBOT_DOF_NAMES):
        ry = y0 + 24 + i * row_h
        angle = joint_angles.get(name, 0.0)
        color = ROBOT_BAR_COLORS[i]

        # Label
        cv2.putText(frame, name, (x0 + 4, ry + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

        if i < 2:
            # Thumb yaw/pitch: -90..+90, draw centered bar
            mid_x = bar_x + bar_w // 2
            # bar background
            cv2.rectangle(frame, (bar_x, ry + 2), (bar_x + bar_w, ry + 12),
                          (60, 60, 60), -1)
            # center line
            cv2.line(frame, (mid_x, ry + 2), (mid_x, ry + 12), (120, 120, 120), 1)
            # filled portion
            fill_w = int(angle / 90.0 * (bar_w // 2))
            fill_w = max(-bar_w // 2, min(fill_w, bar_w // 2))
            if fill_w >= 0:
                cv2.rectangle(frame, (mid_x, ry + 3),
                              (mid_x + fill_w, ry + 11), color, -1)
            else:
                cv2.rectangle(frame, (mid_x + fill_w, ry + 3),
                              (mid_x, ry + 11), color, -1)
            # value
            cv2.putText(frame, f"{angle:+.0f}", (bar_x + bar_w + 2, ry + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)
        else:
            # Flexion: 0..90, draw left-aligned bar
            cv2.rectangle(frame, (bar_x, ry + 2), (bar_x + bar_w, ry + 12),
                          (60, 60, 60), -1)
            fill_w = int(angle / 90.0 * bar_w)
            fill_w = max(0, min(fill_w, bar_w))
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, ry + 3),
                              (bar_x + fill_w, ry + 11), color, -1)
            cv2.putText(frame, f"{angle:.0f}", (bar_x + bar_w + 2, ry + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)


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

                # 2f. World landmark 3D inset (depth-colored)
                raw_world = results[3]            # [1, 63] meters
                draw_world_landmarks(frame, raw_world, handedness)

                # 2g. Retarget to 6-DoF robot hand
                joint_angles = retarget_to_robot(raw_world, handedness)
                draw_robot_joint_angles(frame, joint_angles, handedness)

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
