import os
import cv2
import numpy as np
import onnxruntime
import math

def letterbox(image, target_size):
    """
    Resize image with unchanged aspect ratio using padding.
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

def generate_anchors(input_size=192, min_scale=0.1484375, max_scale=0.75,
                     num_layers=4, aspect_ratios=[1.0], strides=[8, 16, 16, 16],
                     anchor_offset_x=0.5, anchor_offset_y=0.5):
    """
    Generate SSD-style anchors in normalized coordinates (0 to 1).
    Each cell in the feature map produces one square anchor.
    """
    anchors = []
    for layer in range(num_layers):
        if num_layers > 1:
            scale = min_scale + (max_scale - min_scale) * layer / (num_layers - 1)
        else:
            scale = max_scale
        stride = strides[layer]
        feat_w = math.ceil(input_size / stride)
        feat_h = math.ceil(input_size / stride)
        for y in range(feat_h):
            for x in range(feat_w):
                center_x = (x + anchor_offset_x) * stride / input_size
                center_y = (y + anchor_offset_y) * stride / input_size
                # The anchor's size is given by the scale (a normalized value).
                anchors.append((center_x, center_y, scale, scale))
    return np.array(anchors, dtype=np.float32)

def load_anchors_from_csv(filepath):
    """
    Load anchors from a CSV file.
    Each row should contain: x_center, y_center, width, height.
    For Blaze Hand models, the width/height values need to be scaled appropriately.
    """
    anchors = []
    with open(filepath, 'r') as f:
        for line in f:
            x_center, y_center, width, height = map(float, line.strip().split(','))
            # Scale the width and height - BlazePalm uses smaller anchor scales
            # Typically around 0.15-0.25 of the normalized size
            # We'll use a constant scale factor based on the model's expected anchor sizes
            scale_factor = 0.25  # Adjust this value based on model requirements
            width *= scale_factor
            height *= scale_factor
            anchors.append([x_center, y_center, width, height])
    return np.array(anchors, dtype=np.float32)

def decode_boxes(regression, anchors, x_scale=192.0, y_scale=192.0,
                 w_scale=192.0, h_scale=192.0):
    """
    Decode regression outputs into bounding boxes.
    Each row in `regression` (shape: [num_anchors, 18]) is interpreted as:
      - indices 0-3: [dx, dy, d_log_w, d_log_h]
      - indices 4-17: keypoints (ignored here)
    Decoding (following MediaPipe's logic):
      decoded_cx = anchor_x + (dx / x_scale) * anchor_w
      decoded_cy = anchor_y + (dy / y_scale) * anchor_h
      decoded_w = anchor_w * exp(d_log_w / w_scale)
      decoded_h = anchor_h * exp(d_log_h / h_scale)
    Returns bounding boxes as [y_min, x_min, y_max, x_max] in normalized coordinates.
    """
    num_anchors = anchors.shape[0]
    decoded_boxes = np.zeros((num_anchors, 4), dtype=np.float32)
    for i in range(num_anchors):
        dx = regression[i, 0]
        dy = regression[i, 1]
        d_log_w = regression[i, 2]
        d_log_h = regression[i, 3]
        anchor_cx, anchor_cy, anchor_w, anchor_h = anchors[i]

        # Standard BlazeFace/BlazePalm decoding
        # Note: the w_scale and h_scale values may need tuning
        decoded_cx = anchor_cx + (dx / x_scale) * anchor_w
        decoded_cy = anchor_cy + (dy / y_scale) * anchor_h
        decoded_w = anchor_w * math.exp(d_log_w / w_scale)
        decoded_h = anchor_h * math.exp(d_log_h / h_scale)

        # Convert center and size to box coordinates.
        x_min = max(0.0, decoded_cx - decoded_w / 2.0)
        y_min = max(0.0, decoded_cy - decoded_h / 2.0)
        x_max = min(1.0, decoded_cx + decoded_w / 2.0)
        y_max = min(1.0, decoded_cy + decoded_h / 2.0)

        decoded_boxes[i] = [y_min, x_min, y_max, x_max]
    return decoded_boxes

def main():
    # Change directory to the current file directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Load the ONNX model.
    session = onnxruntime.InferenceSession("palm_detection_full.onnx",
                                            providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    # Assume the model input size is 192x192.
    input_size = (192, 192)

    # Load anchors from CSV instead of generating them
    anchors = load_anchors_from_csv("./anchors.csv")

    # Use camera with index 1.
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera 1")
        return

    score_threshold = 0.5  # detection threshold

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        original_frame = frame.copy()
        orig_h, orig_w = frame.shape[:2]
        # Preprocess: letterbox resize to (192,192).
        resized_img, scale, pad_x, pad_y = letterbox(frame, input_size)
        # Convert BGR to RGB and normalize.
        rgb_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)
        input_img = rgb_img.astype(np.float32) / 255.0

        # The model expects NCHW; add batch dimension and transpose.
        input_tensor = np.expand_dims(input_img, axis=0)      # shape: (1, H, W, C)
        input_tensor = np.transpose(input_tensor, (0, 3, 1, 2))  # shape: (1, C, H, W)

        # Run inference; assume model outputs:
        # 0: regression tensor [1, num_anchors, 18]
        # 1: classification scores [1, num_anchors, 1]
        outputs = session.run(None, {input_name: input_tensor})
        regression = outputs[0][0]       # shape: (num_anchors, 18)
        classification = outputs[1][0]   # shape: (num_anchors, 1)

        # Apply sigmoid to classification scores.
        scores = 1 / (1 + np.exp(-classification.squeeze()))

        # Find detections above the threshold.
        valid_indices = np.where(scores > score_threshold)[0]
        if valid_indices.size > 0:
            best_idx = valid_indices[np.argmax(scores[valid_indices])]
            decoded_boxes = decode_boxes(regression, anchors)
            best_box = decoded_boxes[best_idx]  # normalized coordinates relative to 192x192

            # Convert normalized box (relative to letterboxed image) to pixel coordinates.
            y_min = best_box[0] * input_size[1]
            x_min = best_box[1] * input_size[0]
            y_max = best_box[2] * input_size[1]
            x_max = best_box[3] * input_size[0]

            # Invert the letterbox transform to map back to original image.
            # Adjust the mapping to account for padding properly
            box_x_min = max(0, (x_min - pad_x) / scale)
            box_y_min = max(0, (y_min - pad_y) / scale)
            box_x_max = min(orig_w, (x_max - pad_x) / scale)
            box_y_max = min(orig_h, (y_max - pad_y) / scale)

            # Draw bounding box.
            cv2.rectangle(original_frame,
                          (int(box_x_min), int(box_y_min)),
                          (int(box_x_max), int(box_y_max)),
                          (0, 255, 0), 2)
            cv2.putText(original_frame, f"Score: {scores[best_idx]:.2f}",
                        (int(box_x_min), int(box_y_min)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Hand Detection", original_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
