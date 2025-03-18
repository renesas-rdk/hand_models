# Converting MediaPipe Hand Models to ONNX Format

This guide documents the process for converting MediaPipe hand landmark detection models from TFLite to ONNX format for compatibility with DRP-AI.

## 1. Download Models
* Refernence: [MediaPipe Models List](https://github.com/google-ai-edge/mediapipe/blob/master/setup.py)

* [MediaPipe Hand Landmarker Models Documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)
* [Hand Landmark Full Model](https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite)
* [Hand Landmark Lite Model](https://storage.googleapis.com/mediapipe-assets/hand_landmark_lite.tflite)
* [Palm Detection Full Model](https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite)
* [Palm Detection Lite Model](https://storage.googleapis.com/mediapipe-assets/palm_detection_lite.tflite)

## 2. Set Up Conversion Environment

* Reference: [tensorflow-onnx GitHub Repository](https://github.com/onnx/tensorflow-onnx) - Convert TensorFlow, Keras, Tensorflow.js and TFLite models to ONNX
* Create a dedicated conda environment with Python 3.10:

```bash
conda create --name tf2onnx python=3.10
conda activate tf2onnx
```

## 3. Conversion Process

* **Important**: The supported ONNX opset for DRP-AI translator is v12

* Install dependencies (downgrade NumPy to resolve compatibility issues):

```bash
pip install tensorflow-onnx
pip install numpy==1.26.4
```

* Convert the model to ONNX format (using NCHW layout):

```bash
python -m tf2onnx.convert --tflite hand_landmark_full.tflite --opset 12 --output hand_landmark_full.onnx --inputs-as-nchw input_1
python -m tf2onnx.convert --tflite palm_detection_full.tflite --opset 12 --output palm_detection_full.onnx --inputs-as-nchw input_1
```

* For the lite version, use:

```bash
python -m tf2onnx.convert --tflite hand_landmark_lite.tflite --opset 12 --output hand_landmark_lite.onnx --inputs-as-nchw input_1
python -m tf2onnx.convert --tflite palm_detection_lite.tflite --opset 12 --output palm_detection_lite.onnx --inputs-as-nchw input_1
```