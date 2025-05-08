import os
import cv2
import numpy as np
import onnxruntime

class HandDetector:
    """
    Hand detection using Gold-YOLO model with ONNX Runtime.

    This detector processes images to locate hand positions and returns
    bounding boxes with confidence scores.
    """

    def __init__(self, model_path="gold_yolo_n_hand_0303_0.4172_1x3x480x640.onnx"):
        """
        Initialize the hand detector with the specified model.

        Args:
            model_path (str): Path to the ONNX model file
        """
        self.input_size = (640, 480)  # width, height

        # Load ONNX model (medium, small, or nano)
        model_path = "gold_yolo_m_hand_0383_0.4756_1x3x480x640.onnx"
        #model_path = "gold_yolo_s_hand_0280_0.4246_1x3x480x640.onnx"
        #model_path = "gold_yolo_n_hand_0303_0.4172_1x3x480x640.onnx"
        self.session = onnxruntime.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

        # Extract model input/output information
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Detection parameters
        self.conf_threshold = 0.35  # Confidence threshold for detection
        self.iou_threshold = 0.45   # IOU threshold for NMS
        self.class_idx = 0          # Index for hand class

    def detect(self, img):
        """
        Detect hands in the input image.

        Args:
            img (numpy.ndarray): Input image in BGR format

        Returns:
            list: List of tuples containing (box, confidence_score)
                 where box is [x1, y1, x2, y2]
        """
        # Check input
        if img is None or img.size == 0:
            return []

        # Preprocess image
        input_tensor, ratio, dwdh = self.preprocess(img)

        # Print input tensor shape
        #print(f"Input tensor shape: {input_tensor.shape}")

        # Check ratio and dwdh
        #print(f"Ratio: {ratio}, dwdh: {dwdh}")

        # Print first 256 of input tensor
        #print(f"Input tensor data:\n{input_tensor.flatten()[:256]}")

        # Run inference
        try:
            outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        except Exception as e:
            print(f"Inference error: {e}")
            return []

        # Postprocess results
        results = self.postprocess(outputs, img.shape, ratio, dwdh)
        return results

    def preprocess(self, img):
        """
        Preprocess the input image for the model.

        Args:
            img (numpy.ndarray): Input image in BGR format

        Returns:
            tuple: (preprocessed_image, scale_ratio, (padding_dx, padding_dy))
        """
        # Make a copy to avoid modifying the original
        img_copy = img.copy()

        # Letterbox resize to maintain aspect ratio
        img_resized, ratio, (dw, dh) = self.letterbox(img_copy)

        # BGR to RGB and normalize
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0

        # Transpose from HWC to CHW format (height, width, channels -> channels, height, width)
        img_transposed = img_norm.transpose((2, 0, 1))

        # Add batch dimension
        img_batch = np.expand_dims(img_transposed, axis=0)

        return img_batch, ratio, (dw, dh)

    def letterbox(self, im, new_shape=(640, 480), color=(114, 114, 114)):
        """
        Resize and pad image while maintaining aspect ratio.

        Args:
            im (numpy.ndarray): Input image
            new_shape (tuple): Target size (width, height)
            color (tuple): Padding color

        Returns:
            tuple: (resized_padded_image, scale_ratio, (padding_dx, padding_dy))
        """
        shape = im.shape[:2]  # Current shape [height, width]

        # Calculate scale ratio (new / old)
        r = min(new_shape[0] / shape[1], new_shape[1] / shape[0])

        # Calculate new size while preserving aspect ratio
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))

        # Calculate padding
        dw, dh = new_shape[0] - new_unpad[0], new_shape[1] - new_unpad[1]
        dw /= 2
        dh /= 2

        # Resize image to new dimensions
        if shape[::-1] != new_unpad:
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

        # Add padding
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

        return im, r, (dw, dh)

    def postprocess(self, outputs, original_shape, ratio, dwdh):
        """
        Process model outputs to get hand detection results.

        Args:
            outputs (list): Model output tensors
            original_shape (tuple): Original image shape
            ratio (float): Scale ratio from preprocessing
            dwdh (tuple): Padding values (dx, dy)

        Returns:
            list: List of tuples containing (box, confidence_score)
        """
        # Print raw value of outputs and keep the first 128 values
        #print(np.array2string(outputs[0].squeeze(0).flatten()[:128], precision=5, suppress_small=True))

        # Get predictions from model output
        preds = outputs[0].squeeze(0)

        # First filter by objectness confidence
        conf_mask = preds[:, 4] > self.conf_threshold
        preds = preds[conf_mask]

        if len(preds) == 0:
            return []

        # Then filter by class confidence (hand class)
        class_scores = preds[:, 5 + self.class_idx]
        class_mask = class_scores > self.conf_threshold
        preds = preds[class_mask]

        if len(preds) == 0:
            return []

        # Combine confidences: obj_conf * class_conf
        scores = preds[:, 4] * preds[:, 5 + self.class_idx]

        # Get bounding boxes (center_x, center_y, width, height)
        boxes = preds[:, :4].copy()

        # Convert from [cx, cy, w, h] to [x1, y1, x2, y2] format
        boxes[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1 = cx - w/2
        boxes[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1 = cy - h/2
        boxes[:, 2] = boxes[:, 0] + boxes[:, 2]      # x2 = x1 + w
        boxes[:, 3] = boxes[:, 1] + boxes[:, 3]      # y2 = y1 + h

        # Remove letterboxing effects
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dwdh[0]) / ratio  # x coordinates
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dwdh[1]) / ratio  # y coordinates

        # Clip boxes to image bounds
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, original_shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, original_shape[0])

        # Filter out small boxes
        box_w = boxes[:, 2] - boxes[:, 0]
        box_h = boxes[:, 3] - boxes[:, 1]
        valid_mask = (box_w > 5) & (box_h > 5)
        boxes = boxes[valid_mask]
        scores = scores[valid_mask]

        if len(boxes) == 0:
            return []

        # Prepare boxes for NMS
        boxes_list = boxes.tolist()
        scores_list = scores.tolist()

        # Apply custom Non-Maximum Suppression instead of OpenCV's NMSBoxes
        # No.1
        #indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, self.conf_threshold, self.iou_threshold)

        # No.2
        # indices = self.non_max_suppression(boxes_list, scores_list, self.iou_threshold)

        # No.3
        # Convert boxes from [x1, y1, x2, y2] to [x, y, width, height] format for NMS
        boxes_rect_format = []
        for box in boxes_list:
            x1, y1, x2, y2 = box
            boxes_rect_format.append([x1, y1, x2-x1, y2-y1])  # [x, y, width, height]

        # Apply custom Non-Maximum Suppression using the C++ style implementation
        indices = self.non_maximum_suppression_cpp(boxes_rect_format, scores_list,
                                                  self.iou_threshold, self.conf_threshold)

        # Prepare final results
        results = []
        if len(indices) > 0:
            for i in indices:
                if isinstance(i, list):  # Handle different OpenCV versions
                    i = i[0]
                box = boxes[i]
                score = scores[i]
                results.append((box.astype(int), score))

        return results

    def non_max_suppression(self, boxes, scores, iou_threshold):
        """
        Custom implementation of Non-Maximum Suppression

        Args:
            boxes (list): List of bounding boxes in [x1, y1, x2, y2] format
            scores (list): List of confidence scores for each box
            iou_threshold (float): IoU threshold for suppressing overlapping boxes

        Returns:
            list: Indices of boxes to keep after NMS
        """
        # If no boxes, return empty list
        if not boxes:
            return []

        # Convert lists to numpy arrays if they aren't already
        if isinstance(boxes, list):
            boxes = np.array(boxes)
        if isinstance(scores, list):
            scores = np.array(scores)

        # Get indices of boxes sorted by score (highest first)
        sorted_indices = np.argsort(-scores)

        # Calculate areas of all boxes
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        # Initialize list of picked indices
        keep_indices = []

        # Process boxes in order of confidence
        while len(sorted_indices) > 0:
            # Pick the box with highest score
            current_index = sorted_indices[0]
            keep_indices.append(current_index)

            # If only one box left, we're done
            if len(sorted_indices) == 1:
                break

            # Get coordinates of current box
            x1 = max(boxes[current_index, 0], 0)
            y1 = max(boxes[current_index, 1], 0)
            x2 = min(boxes[current_index, 2], float('inf'))
            y2 = min(boxes[current_index, 3], float('inf'))

            # Remove the current index from sorted_indices
            sorted_indices = sorted_indices[1:]

            # Get coordinates of remaining boxes
            remaining_x1 = np.maximum(boxes[sorted_indices, 0], x1)
            remaining_y1 = np.maximum(boxes[sorted_indices, 1], y1)
            remaining_x2 = np.minimum(boxes[sorted_indices, 2], x2)
            remaining_y2 = np.minimum(boxes[sorted_indices, 3], y2)

            # Calculate width and height of intersection
            intersection_w = np.maximum(0, remaining_x2 - remaining_x1)
            intersection_h = np.maximum(0, remaining_y2 - remaining_y1)

            # Calculate intersection area
            intersection_area = intersection_w * intersection_h

            # Calculate IoU: intersection area / (area1 + area2 - intersection area)
            remaining_areas = areas[sorted_indices]
            current_area = areas[current_index]
            iou = intersection_area / (remaining_areas + current_area - intersection_area)

            # Keep boxes with IoU below threshold
            keep_mask = iou <= iou_threshold
            sorted_indices = sorted_indices[keep_mask]

        return keep_indices

    def non_maximum_suppression_cpp(self, boxes, scores, iou_threshold, score_threshold=0.0):
        """
        Non-Maximum Suppression implementation based on the C++ approach.
        This version works with boxes in (x, y, width, height) format similar to OpenCV's Rect.

        Args:
            boxes (list): List of bounding boxes in [x, y, width, height] format
            scores (list): List of confidence scores for each box
            iou_threshold (float): IoU threshold for suppressing overlapping boxes
            score_threshold (float): Minimum score threshold for considering a box

        Returns:
            list: Indices of boxes to keep after NMS
        """
        # Return empty result if no boxes
        if not boxes:
            return []

        # Convert to numpy arrays if needed
        if isinstance(boxes, list):
            boxes = np.array(boxes)
        if isinstance(scores, list):
            scores = np.array(scores)

        # Filter by score threshold and collect score-index pairs
        score_index_pairs = []
        for i in range(len(scores)):
            if scores[i] >= score_threshold:
                score_index_pairs.append((scores[i], i))

        # Early return if no boxes pass the score threshold
        if not score_index_pairs:
            return []

        # Early return if only one box passes the score threshold
        if len(score_index_pairs) == 1:
            return [score_index_pairs[0][1]]

        # Sort by score in descending order
        score_index_pairs.sort(key=lambda x: x[0], reverse=True)

        # Pre-allocate memory for results
        indices = []
        indices_capacity = len(score_index_pairs) // 2
        if indices_capacity > 0:
            indices = [0] * 0  # Pre-allocate with capacity using list

        # Apply NMS - only use is_suppressed for filtered boxes
        is_suppressed = [False] * len(score_index_pairs)

        for i in range(len(score_index_pairs)):
            idx_i = score_index_pairs[i][1]

            # Skip if already suppressed
            if is_suppressed[i]:
                continue

            # Keep this box
            indices.append(idx_i)

            # Get box coordinates in (x, y, width, height) format
            x_i = boxes[idx_i][0]
            y_i = boxes[idx_i][1]
            width_i = boxes[idx_i][2]
            height_i = boxes[idx_i][3]

            # Suppress boxes with lower scores that have high IoU with this box
            for j in range(i + 1, len(score_index_pairs)):
                # Skip if already suppressed
                if is_suppressed[j]:
                    continue

                idx_j = score_index_pairs[j][1]

                # Get box coordinates
                x_j = boxes[idx_j][0]
                y_j = boxes[idx_j][1]
                width_j = boxes[idx_j][2]
                height_j = boxes[idx_j][3]

                # Quick rejection test - check if boxes are far apart
                if (x_i > x_j + width_j or
                    x_j > x_i + width_i or
                    y_i > y_j + height_j or
                    y_j > y_i + height_i):
                    continue  # No overlap, skip IoU calculation

                # Calculate intersection coordinates
                x_left = max(x_i, x_j)
                y_top = max(y_i, y_j)
                x_right = min(x_i + width_i, x_j + width_j)
                y_bottom = min(y_i + height_i, y_j + height_j)

                # Calculate areas and intersection
                intersection_area = max(0, x_right - x_left) * max(0, y_bottom - y_top)
                area_i = width_i * height_i
                area_j = width_j * height_j

                # Calculate IoU: intersection area / (area1 + area2 - intersection area)
                iou = intersection_area / float(area_i + area_j - intersection_area)

                # Suppress if IoU is higher than threshold
                if iou > iou_threshold:
                    is_suppressed[j] = True

        return indices


def main():
    """
    Main function for demonstration of hand detection.
    """
    # Change to the directory containing this file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # Initialize the hand detector
    detector = HandDetector()

    import sys
    # Check for mode argument
    if len(sys.argv) > 1 and sys.argv[1] == 'image':
        # Image mode - use default hand.jpg
        image_path = 'pure_hand.jpg'
        if len(sys.argv) > 2:
            image_path = sys.argv[2]

        if not os.path.exists(image_path):
            print(f"Error: Image file '{image_path}' not found.")
            return

        # Read image file
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image file '{image_path}'.")
            return

        print(f"Processing image: {image_path}, shape: {frame.shape}")

        # Detect hands in the image
        detections = detector.detect(frame)
        print(f"Detections found: {len(detections)}")

        if len(detections) == 0:
            # If no detections, try lowering the confidence threshold temporarily
            original_conf = detector.conf_threshold
            detector.conf_threshold = 0.1
            print(f"No hands detected with threshold {original_conf}, trying with lower threshold {detector.conf_threshold}")
            detections = detector.detect(frame)
            print(f"Detections with lower threshold: {len(detections)}")
            # Restore original threshold
            detector.conf_threshold = original_conf

        # Draw detection results
        for i, (box, score) in enumerate(detections):
            x1, y1, x2, y2 = box
            print(f"Detection #{i+1}: Box {box}, Score: {score:.4f}")

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label with confidence score
            label = f'Hand: {score:.2f}'
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

            # Label background
            cv2.rectangle(
                frame,
                (x1, y1 - label_height - 10),
                (x1 + label_width, y1),
                (0, 255, 0),
                -1
            )

            # Text label
            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )

        # If no detections were found at all, add a text message to the image
        if not detections:
            cv2.putText(
                frame,
                "No hands detected",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # Save the result image for inspection
        output_path = f"{os.path.splitext(image_path)[0]}_result.jpg"
        cv2.imwrite(output_path, frame)
        print(f"Result image saved to: {output_path}")

        # Show result
        #cv2.imshow('Hand Detection', frame)
        #print("Press any key to exit")
        #cv2.waitKey(0)
        #cv2.destroyAllWindows()

    else:
        # Camera mode (default)
        # Open camera (device ID 1)
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Error: Could not open camera. Trying device 0...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Error: Could not open any camera.")
                return

        print("Press 'q' to quit")

        while True:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break

            # Detect hands in the frame
            detections = detector.detect(frame)

            # Draw detection results
            for box, score in detections:
                x1, y1, x2, y2 = box

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Draw label with confidence score
                label = f'Hand: {score:.2f}'
                (label_width, label_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

                # Label background
                cv2.rectangle(
                    frame,
                    (x1, y1 - label_height - 10),
                    (x1 + label_width, y1),
                    (0, 255, 0),
                    -1
                )

                # Text label
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    2
                )

            # Show result
            cv2.imshow('Hand Detection', frame)

            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Clean up
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
