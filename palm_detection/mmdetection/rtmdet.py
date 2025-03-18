import numpy as np
import cv2
import onnxruntime as ort
import os
from typing import List, Tuple, Dict, Optional, Union

class RTMDetNano:
    def __init__(self,
                 model_path: str = "rtmdet_nano.onnx",
                 confidence_threshold: float = 0.25,  # Lowered default threshold
                 nms_threshold: float = 0.45):
        """
        Initialize RTMDet Nano hand detector

        Args:
            model_path: Path to the ONNX model
            confidence_threshold: Confidence threshold for filtering detections
            nms_threshold: Non-maximum suppression threshold
        """
        self.conf_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        # Load ONNX model
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.session = ort.InferenceSession(model_path)

        # Get model info
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_height = input_shape[2]
        self.input_width = input_shape[3]

        # Class names for hand detection
        self.classes = ["hand"]

    def preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for model input
        """
        # Get original image shape
        original_shape = img.shape[:2]

        # Calculate scale factor and resize image
        scale_factor = min(self.input_width / img.shape[1], self.input_height / img.shape[0])
        resized_img = cv2.resize(
            img,
            (int(img.shape[1] * scale_factor), int(img.shape[0] * scale_factor))
        )

        # Calculate padding
        pad_h = self.input_height - resized_img.shape[0]
        pad_w = self.input_width - resized_img.shape[1]

        # Add padding
        padded_img = cv2.copyMakeBorder(
            resized_img,
            0, pad_h, 0, pad_w,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)  # Border color
        )

        # Normalize and convert to float32
        padded_img = padded_img.astype(np.float32) / 255.0

        # HWC to CHW format
        padded_img = padded_img.transpose(2, 0, 1)

        # Add batch dimension
        padded_img = np.expand_dims(padded_img, axis=0)

        return padded_img, scale_factor, original_shape

    def postprocess(self, outputs: List[np.ndarray], scale_factor: float, original_shape: Tuple[int, int]) -> List[Dict]:
        """
        Post-process model outputs and process detection boxes

        Args:
            outputs: Raw model outputs
            scale_factor: Scale factor from preprocessing
            original_shape: Original image shape

        Returns:
            List of processed detections
        """
        results = []
        if len(outputs) > 0 and len(outputs[0].shape) == 3:
            detections = outputs[0][0]  # Take first batch

            # Filter by confidence score
            mask = detections[:, 4] > self.conf_threshold
            filtered_detections = detections[mask]

            if len(filtered_detections) > 0:
                # Get boxes and scores
                boxes = filtered_detections[:, :4]
                scores = filtered_detections[:, 4]

                # Apply NMS
                try:
                    indices = cv2.dnn.NMSBoxes(
                        boxes.tolist(),
                        scores.tolist(),
                        self.conf_threshold,
                        self.nms_threshold
                    )

                    for idx in indices:
                        if isinstance(idx, list) or isinstance(idx, np.ndarray):
                            idx = idx[0]

                        x1, y1, x2, y2 = boxes[idx]

                        # Scale back to original image dimensions
                        x1 = x1 / scale_factor
                        y1 = y1 / scale_factor
                        x2 = x2 / scale_factor
                        y2 = y2 / scale_factor

                        # Ensure coordinates are within image bounds
                        x1 = max(0, int(x1))
                        y1 = max(0, int(y1))
                        x2 = min(int(x2), original_shape[1])
                        y2 = min(int(y2), original_shape[0])

                        width = x2 - x1
                        height = y2 - y1

                        if width <= 0 or height <= 0:
                            continue

                        results.append({
                            "class_id": 0,
                            "class_name": self.classes[0],
                            "confidence": float(scores[idx]),
                            "box": [x1, y1, width, height]
                        })
                except Exception as e:
                    pass

        return results

    def detect(self, img: np.ndarray) -> List[Dict]:
        """
        Detect hands in the image
        """
        # Preprocess image
        preprocessed_img, scale_factor, original_shape = self.preprocess(img)

        # Run inference
        outputs = self.session.run(None, {self.input_name: preprocessed_img})

        # Post-process outputs and get detections
        return self.postprocess(outputs, scale_factor, original_shape)

    def draw_detections(self, img: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw detection results on the image
        """
        result = img.copy()
        for det in detections:
            box = det["box"]
            x, y, w, h = [int(v) for v in box]

            # Draw bounding box
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Draw label
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(result, (x, y - label_h - 5), (x + label_w, y), (0, 255, 0), -1)
            cv2.putText(result, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return result

def main():
    """Demo for hand detection"""
    import argparse

    parser = argparse.ArgumentParser(description="RTMDet Nano Hand Detector Demo")
    parser.add_argument("--model", type=str, default="rtmdet_nano_simplified.onnx", help="Path to RTMDet nano ONNX model")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--camera-id", type=int, default=1, help="Camera device ID (default: 0)")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--output", type=str, default="", help="Path to output image (for image mode only)")
    args = parser.parse_args()

    # Change directory to the current file directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Initialize detector
    detector = RTMDetNano(args.model, args.conf, args.nms)

    if args.image:
        # Image mode
        img = cv2.imread(args.image)
        if img is None:
            print(f"Error: Could not read image {args.image}")
            return

        detections = detector.detect(img)
        result = detector.draw_detections(img, detections)

        if args.output:
            cv2.imwrite(args.output, result)
        else:
            cv2.imshow("Hand Detection", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        # Camera mode (default)
        cap = cv2.VideoCapture(args.camera_id)
        if not cap.isOpened():
            print(f"Error: Could not open camera {args.camera_id}")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = detector.detect(frame)
            result = detector.draw_detections(frame, detections)
            cv2.imshow("Hand Detection", result)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
