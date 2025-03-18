import cv2
import numpy as np
import os
import sys
import math
import argparse
import copy
from typing import Tuple, Optional, List
from math import sin, cos, atan2, pi, floor
import onnxruntime


# Utility functions from utils.py
def normalize_radians(angle: float) -> float:
    """Normalize angle to [-pi, pi]"""
    return angle - 2 * pi * floor((angle + pi) / (2 * pi))


def keep_aspect_resize_and_pad(
    image: np.ndarray,
    resize_width: int,
    resize_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize the image based on the long side to fit inside
    the specified bounding rectangle while maintaining the aspect ratio,
    and padding the short side to the specified size."""
    image_height = image.shape[0]
    image_width = image.shape[1]
    padded_image = np.zeros(
        (resize_height, resize_width, 3),
        np.uint8
    )
    ash = resize_height / image_height
    asw = resize_width / image_width
    if asw < ash:
        sizeas = (int(image_width * asw), int(image_height * asw))
    else:
        sizeas = (int(image_width * ash), int(image_height * ash))
    resized_image = cv2.resize(image, dsize=sizeas)
    start_h = int(resize_height / 2 - sizeas[1] / 2)
    end_h = int(resize_height / 2 + sizeas[1] / 2)
    start_w = int(resize_width / 2 - sizeas[0] / 2)
    end_w = int(resize_width / 2 + sizeas[0] / 2)
    padded_image[start_h:end_h, start_w:end_w, :] = resized_image.copy()

    return padded_image, resized_image


# CvFpsCalc class from cvfpscalc.py
class CvFpsCalc(object):
    def __init__(self, buffer_len=1):
        self._start_tick = cv2.getTickCount()
        self._freq = 1000.0 / cv2.getTickFrequency()
        self._difftimes = []
        self._buffer_len = buffer_len

    def get(self):
        current_tick = cv2.getTickCount()
        different_time = (current_tick - self._start_tick) * self._freq
        self._start_tick = current_tick

        self._difftimes.append(different_time)
        if len(self._difftimes) > self._buffer_len:
            self._difftimes.pop(0)

        fps = 1000.0 / (sum(self._difftimes) / len(self._difftimes))
        fps_rounded = round(fps, 2)

        return fps_rounded


# Palm Detection implementation from palm_detection.py
class PalmDetection(object):
    def __init__(
        self,
        model_path: Optional[str] = 'ref/palm_detection/palm_detection_full_inf_post_192x192.onnx',
        score_threshold: Optional[float] = 0.60,
        providers: Optional[List] = [
            'CUDAExecutionProvider',
            'CPUExecutionProvider',
        ],
    ):
        """PalmDetection"""
        # Threshold
        self.score_threshold = score_threshold

        # Model loading
        session_option = onnxruntime.SessionOptions()
        session_option.log_severity_level = 3
        self.onnx_session = onnxruntime.InferenceSession(
            model_path,
            sess_options=session_option,
            providers=providers,
        )
        self.providers = self.onnx_session.get_providers()

        self.input_shapes = [
            input.shape for input in self.onnx_session.get_inputs()
        ]
        self.input_names = [
            input.name for input in self.onnx_session.get_inputs()
        ]
        self.output_names = [
            output.name for output in self.onnx_session.get_outputs()
        ]
        self.square_standard_size = 0

    def __call__(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """PalmDetection"""
        temp_image = copy.deepcopy(image)

        # PreProcess
        inference_image = self.__preprocess(
            temp_image,
        )

        # Inference
        inferece_image = np.asarray([inference_image], dtype=np.float32)
        boxes = self.onnx_session.run(
            self.output_names,
            {input_name: inferece_image for input_name in self.input_names},
        )

        # PostProcess
        hands = self.__postprocess(
            image=temp_image,
            boxes=boxes[0],
        )

        return hands

    def __preprocess(
        self,
        image: np.ndarray,
        swap: Optional[Tuple[int,int,int]] = (2, 0, 1),
    ) -> np.ndarray:
        """__preprocess"""
        # Resize + Padding + Normalization + BGR->RGB
        input_h = self.input_shapes[0][2]
        input_w = self.input_shapes[0][3]
        image_height, image_width = image.shape[:2]

        self.square_standard_size = max(image_height, image_width)
        self.square_padding_half_size = abs(image_height - image_width) // 2

        padded_image, resized_image = keep_aspect_resize_and_pad(
            image=image,
            resize_width=input_w,
            resize_height=input_h,
        )

        pad_size_half_h = max(0, (input_h - resized_image.shape[0]) // 2)
        pad_size_half_w = max(0, (input_w - resized_image.shape[1]) // 2)

        self.pad_size_scale_h = pad_size_half_h / input_h
        self.pad_size_scale_w = pad_size_half_w / input_w

        padded_image = np.divide(padded_image, 255.0)
        padded_image = padded_image[..., ::-1]
        padded_image = padded_image.transpose(swap)
        padded_image = np.ascontiguousarray(
            padded_image,
            dtype=np.float32,
        )
        return padded_image

    def __postprocess(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
    ) -> np.ndarray:
        """__postprocess"""
        image_height = image.shape[0]
        image_width = image.shape[1]

        hands = []
        keep = boxes[:, 0] > self.score_threshold # pd_score > self.score_threshold
        boxes = boxes[keep, :]

        for box in boxes:
            pd_score, box_x, box_y, box_size, kp0_x, kp0_y, kp2_x, kp2_y = box
            if box_size > 0:
                kp02_x = kp2_x - kp0_x
                kp02_y = kp2_y - kp0_y
                sqn_rr_size = 2.9 * box_size
                rotation = 0.5 * pi - atan2(-kp02_y, kp02_x)
                rotation = normalize_radians(rotation)
                sqn_rr_center_x = box_x + 0.5*box_size*sin(rotation)
                sqn_rr_center_y = box_y - 0.5*box_size*cos(rotation)
                sqn_rr_center_y = (sqn_rr_center_y * self.square_standard_size - self.square_padding_half_size) / image_height
                hands.append(
                    [
                        sqn_rr_size,
                        rotation,
                        sqn_rr_center_x,
                        sqn_rr_center_y,
                        kp0_x,  # Include keypoints in output
                        kp0_y,
                        kp2_x,
                        kp2_y,
                    ]
                )

        return np.asarray(hands)


def draw_rotated_bbox(image, size, rotation, center_x, center_y, kp0_x=None, kp0_y=None, kp2_x=None, kp2_y=None, color=(0, 255, 0), thickness=2):
    """
    Draw rotated bounding box for palm detection
    """
    h, w = image.shape[:2]
    min_dim = min(h, w)

    # Convert normalized coordinates to absolute
    center_x = int(center_x * w)
    center_y = int(center_y * h)

    # Calculate box size in pixels
    box_size = int(size * min_dim)

    # Calculate the four corners of the rotated box
    half_size = box_size / 2

    # Generate the four corners
    corners = [
        [-half_size, -half_size],
        [half_size, -half_size],
        [half_size, half_size],
        [-half_size, half_size]
    ]

    # Rotate the corners
    rot_corners = []
    for corner in corners:
        x, y = corner
        rx = x * math.cos(rotation) - y * math.sin(rotation)
        ry = x * math.sin(rotation) + y * math.cos(rotation)
        rx += center_x
        ry += center_y
        rot_corners.append([int(rx), int(ry)])

    # Draw the rotated box
    for i in range(4):
        cv2.line(image, tuple(rot_corners[i]), tuple(rot_corners[(i+1)%4]), color, thickness)

    # Draw the original (non-rotated) bounding box
    original_box_color = (0, 0, 255)  # Red color for the original box
    x1 = center_x - int(half_size)
    y1 = center_y - int(half_size)
    x2 = center_x + int(half_size)
    y2 = center_y + int(half_size)
    cv2.rectangle(image, (x1, y1), (x2, y2), original_box_color, thickness)

    # Draw the center point
    cv2.circle(image, (center_x, center_y), 5, color, -1)

    # Draw the keypoints if provided
    if kp0_x is not None and kp0_y is not None:
        # Convert normalized coordinates to absolute
        kp0_x_abs = int(kp0_x * w)
        kp0_y_abs = int(kp0_y * h)
        # Draw keypoint 0 (wrist) in blue
        cv2.circle(image, (kp0_x_abs, kp0_y_abs), 7, (255, 0, 0), -1)
        cv2.putText(image, "KP0", (kp0_x_abs+5, kp0_y_abs-5),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    if kp2_x is not None and kp2_y is not None:
        # Convert normalized coordinates to absolute
        kp2_x_abs = int(kp2_x * w)
        kp2_y_abs = int(kp2_y * h)
        # Draw keypoint 2 (middle finger) in yellow
        cv2.circle(image, (kp2_x_abs, kp2_y_abs), 7, (0, 255, 255), -1)
        cv2.putText(image, "KP2", (kp2_x_abs+5, kp2_y_abs-5),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return image


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Palm detection demo')
    parser.add_argument('--image', type=str, help='Path to input image file')
    parser.add_argument('--camera', action='store_true', help='Use camera input')
    parser.add_argument('--output', type=str, default='palm_detection_result.jpg',
                        help='Path to output image file')
    args = parser.parse_args()

    # Change directory to the current file directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Path to the model
    model_path = 'palm_detection_full_inf_post_192x192.onnx'

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        return

    # Initialize Palm Detection model
    palm_detector = PalmDetection(model_path=model_path)

    # Initialize FPS calculator
    fps_calculator = CvFpsCalc(buffer_len=10)

    # Determine input source
    use_camera = args.camera or (args.image is None)

    if use_camera:
        # Use camera
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture image.")
                break

            # Calculate FPS
            fps = fps_calculator.get()

            # Detect palms
            hands = palm_detector(frame)

            # Draw bounding boxes for each detected palm
            for hand in hands:
                if len(hand) >= 8:  # Check if keypoints are available
                    sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y, kp0_x, kp0_y, kp2_x, kp2_y = hand
                    frame = draw_rotated_bbox(frame, sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y,
                                             kp0_x, kp0_y, kp2_x, kp2_y)
                else:
                    sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y = hand
                    frame = draw_rotated_bbox(frame, sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y)

            # Add info text
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Detected hands: {len(hands)}", (10, 70),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Display the image
            cv2.imshow("Palm Detection", frame)

            # Break the loop when 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Release the capture
        cap.release()
        cv2.destroyAllWindows()
    else:
        # Use static image
        image_path = args.image
        if not os.path.exists(image_path):
            print(f"Error: Image file '{image_path}' not found.")
            return

        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image from '{image_path}'.")
            return

        # Detect palms
        hands = palm_detector(frame)

        # Draw bounding boxes for each detected palm
        for hand in hands:
            if len(hand) >= 8:  # Check if keypoints are available
                sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y, kp0_x, kp0_y, kp2_x, kp2_y = hand
                frame = draw_rotated_bbox(frame, sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y,
                                         kp0_x, kp0_y, kp2_x, kp2_y)
            else:
                sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y = hand
                frame = draw_rotated_bbox(frame, sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y)

        # Add info text
        cv2.putText(frame, f"Detected hands: {len(hands)}", (10, 30),
                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display the image
        cv2.imshow("Palm Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Save the output
        cv2.imwrite(args.output, frame)
        print(f"Result saved to {args.output}")

if __name__ == "__main__":
    main()
