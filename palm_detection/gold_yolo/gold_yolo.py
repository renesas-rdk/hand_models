import os
import cv2
import numpy as np
import onnxruntime

class HandDetector:
    def __init__(self, model_path="gold_yolo_n_hand_0303_0.4172_1x3x480x640.onnx"):
        self.input_size = (640, 480)  # width, height
        self.session = onnxruntime.InferenceSession(model_path,
                                                   providers=['CUDAExecutionProvider',
                                                            'CPUExecutionProvider'])
        self.conf_threshold = 0.5
        self.iou_threshold = 0.5

    def preprocess(self, img):
        # Resize and normalize image
        img = cv2.resize(img, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def postprocess(self, outputs, original_shape):
        # Get predictions
        predictions = outputs[0]

        # Filter by confidence
        mask = predictions[..., 4] > self.conf_threshold
        predictions = predictions[mask]

        if len(predictions) == 0:
            return []

        # Get boxes and scores
        boxes = predictions[:, :4]
        scores = predictions[:, 4]

        # Convert to corner format and scale to original image
        boxes[:, 0] = boxes[:, 0] * original_shape[1]  # x1
        boxes[:, 1] = boxes[:, 1] * original_shape[0]  # y1
        boxes[:, 2] = boxes[:, 2] * original_shape[1]  # x2
        boxes[:, 3] = boxes[:, 3] * original_shape[0]  # y2

        # Apply NMS
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)

        results = []
        for i in indices:
            box = boxes[i]
            score = scores[i]
            results.append((box.astype(int), score))

        return results

    def detect(self, img):
        # Preprocess image
        input_tensor = self.preprocess(img)

        # Run inference
        outputs = self.session.run(None, {'images': input_tensor})

        # Postprocess results
        results = self.postprocess(outputs, img.shape)
        return results

def main():
    # Change directory to the current file directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Initialize detector
    detector = HandDetector()

    # Open camera
    cap = cv2.VideoCapture(1)  # Use camera device 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect hands
        detections = detector.detect(frame)

        # Draw results
        for box, score in detections:
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'Hand: {score:.2f}', (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Show result
        cv2.imshow('Hand Detection', frame)

        # Exit on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
