# YOLOv8 Rock-Paper-Scissors Gesture Detection AI Model

This documentation provides instructions for training the YOLOv8 detection model and converting it to a DRP-AI compatible format for Rock-Paper-Scissor detection.

## Installation Requirements
- Python package for ultralytics
- [RUHMI MPU DRP-AI3 environment](https://github.com/renesas/ruhmi-mpu-drp-ai3/blob/main/setup/README.md)
  (in the RZ/V2H RDK Docker container: `ruhmi-translator-setup`, then `source ruhmi-env`)

For dataset preparation, refer to the below and download as **YOLOv8 format**:

- [rock-paper-scissors Computer Vision Model](https://universe.roboflow.com/roboflow-58fyf/rock-paper-scissors-sxsw/dataset/14)

## Training Process

Please download the dataset above with the YOLOv8 format and locate the `data.yaml` file, replace the path in the below Python script and save as `train_model_yolov8.py`

```python
from ultralytics import YOLO

# Loading pre-trained model
# Can select between: yolov8n.pt yolov8s.pt yolov8m.pt yolov8l.pt yolov8x.pt
model = YOLO('yolov8n.pt')

# Display model information
model.info()

# Train the model with 80 epochs and set the input image size is 640x640
# The number of epochs can be changed to adapt to your requirements
results = model.train(data="<path-to-the-dataset-folder>/rock-paper-scissors-14/data.yaml", epochs=80, imgsz=640)
```

Run the training process:
```python
python3 train_model_yolov8.py
```

For faster training time, the GPU with appropriate driver should be installed.

Result will be located at: `<workspace-directory>/runs/detect/trainX/weights/best.pt` where X will increase each time you run the training process.

## Export and cut the model
Since some parts of the post-processing phase of YOLOv8 model cannot be handled by the DRP-AI hardware, we need to remove certain steps to ensure it can run on the DRP-AI hardware.

Please follow this documentation to learn how to export the model to ONNX format and cut the model:
- [How to convert yolov8 onnx models](https://github.com/renesas/ruhmi-mpu-drp-ai3/blob/main/docs/model_list/how_to_convert/How_to_convert_yolov8_onnx_models.md)

## Compile the model
After completing the `Export and cut the model` above, you should receive the `yolov8n_cut.onnx` file in your workspace.

Rename it to `yolov8n_rps_cut.onnx` and compile it as described in
[Rock Paper Scissors Detection](../compilation/tutorial_model_compilation.md#rock-paper-scissors-detection).
