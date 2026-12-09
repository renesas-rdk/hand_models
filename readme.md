# Hand Detection and Pose Estimation Models

This repository contains tools and instructions for converting hand detection and pose estimation models from MMPose to ONNX format for use in hand tracking applications.

## Overview
- Hand detection models for bounding box detection
- Hand pose estimation models for keypoint detection
- ONNX conversion for optimized inference
- Support for various model architectures

## Compiling the Models for the RZ/V2H DRP-AI
The models are compiled for the DRP-AI with RUHMI MPU DRP-AI3. See:
- [compilation/tutorial_model_compilation.md](compilation/tutorial_model_compilation.md): compilation commands and supported models
- [docs/train_and_convert_yolov8_model.md](docs/train_and_convert_yolov8_model.md): train and convert the YOLOv8 rock paper scissors model
- [docs/convert_mediapipe_model.md](docs/convert_mediapipe_model.md): convert the MediaPipe models to ONNX

## Installation Requirements
- MMPose
- MMDeploy
- ONNX Runtime
- OpenCV

For dataset preparation, refer to:
- [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody/tree/master)
- [FreiHand](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)
- [OneHand10K](https://www.yangangwang.com/papers/WANG-MCC-2018-10.html)

## Model Overview

### Hand Detection Models

1. **RTMDet-Nano**
   - Lightweight and fast
   - Lower accuracy but good for real-time applications
   - Input size: 320x320
   - Model size: ~2MB

2. **Cascade R-CNN**
   - High accuracy
   - Larger model size
   - Better for high-precision requirements
   - Model size: >200MB

### Hand Pose Estimation Models

1. **RTMPose SimCC**
   - Latest architecture
   - Good balance of speed and accuracy
   - Recommended for most use cases

2. **ResNet Models**
   - Fast inference
   - Lower accuracy
   - Good for resource-constrained environments

3. **HRNet Models**
   - High accuracy
   - More computational resources required
   - Best for accuracy-critical applications

4. **Hourglass Model**
   - Balanced performance
   - Good feature extraction
   - Moderate resource requirements

## Model Conversion

### Converting Hand Detection Models

#### 1. Cascade R-CNN (High Accuracy)
**Note**: This model is quite large in size but provides high accuracy.

```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py \
    ../mmpose/demo/mmdetection_cfg/cascade_rcnn_x101_64x4d_fpn_1class.py \
    https://download.openmmlab.com/mmpose/mmdet_pretrained/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/cascade_rcnn_x101_64x4d_fpn_1class \
    --device cpu \
    --dump-info
```

#### 2. RTMDet-Nano (Fast but Lower Accuracy)
**Note**: This model is lightweight and fast, but has lower accuracy.

```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py \
    ../mmpose/demo/mmdetection_cfg/rtmdet_nano_320-8xb32_hand.py \
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmdet_nano_8xb32-300e_hand-267f9c8f.pth \
    ../mmpose/tests/data/onehand10k/33.jpg \
    --work-dir onnx_models/rtmdet_nano \
    --device cpu \
    --dump-info
```

### Converting Pose Estimation Models

#### 1. RTMPose SimCC Model

```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py \
    ../mmpose/configs/hand_2d_keypoint/rtmpose/hand5/rtmpose-m_8xb256-210e_hand5-256x256.py \
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/rtmpose_simcc \
    --device cpu \
    --dump-info
```

#### 2. ResNet Models (Fast but Less Accurate)

##### OneHand10K Dataset
```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_onnxruntime_static.py \
    ../mmpose/configs/hand_2d_keypoint/topdown_heatmap/onehand10k/td-hm_res50_8xb32-210e_onehand10k-256x256.py \
    https://download.openmmlab.com/mmpose/hand/resnet/res50_onehand10k_256x256-739c8639_20210330.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/resnet_onehand10k \
    --device cpu \
    --dump-info
```

##### FreiHand2D Dataset
```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_onnxruntime_static.py \
    ../mmpose/configs/hand_2d_keypoint/topdown_heatmap/freihand2d/td-hm_res50_8xb64-100e_freihand2d-224x224.py \
    https://download.openmmlab.com/mmpose/hand/resnet/res50_freihand_224x224-ff0799bc_20200914.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/resnet_freihand2d \
    --device cpu \
    --dump-info
```

#### 3. HRNet Models (Higher Accuracy but More Computation)

##### OneHand10K Dataset
```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_onnxruntime_static.py \
    ../mmpose/configs/hand_2d_keypoint/topdown_heatmap/onehand10k/td-hm_hrnetv2-w18_8xb64-210e_onehand10k-256x256.py \
    https://download.openmmlab.com/mmpose/hand/hrnetv2/hrnetv2_w18_onehand10k_256x256-30bc9c6b_20210330.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/hrnetv2_onehand10k \
    --device cpu \
    --dump-info
```

##### RHD2D Dataset
```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_onnxruntime_static.py \
    ../mmpose/configs/hand_2d_keypoint/topdown_heatmap/rhd2d/td-hm_hrnetv2-w18_8xb64-210e_rhd2d-256x256.py \
    https://download.openmmlab.com/mmpose/hand/hrnetv2/hrnetv2_w18_rhd2d_256x256-95b20dd8_20210330.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/hrnetv2_rhd2d \
    --device cpu \
    --dump-info
```

#### 4. Hourglass Model (Good Balance Between Speed and Accuracy)

```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_onnxruntime_static.py \
    ../mmpose/configs/hand_2d_keypoint/topdown_heatmap/coco_wholebody_hand/td-hm_hourglass52_8xb32-210e_coco-wholebody-hand-256x256.py \
    https://download.openmmlab.com/mmpose/hand/hourglass/hourglass52_coco_wholebody_hand_256x256-7b05c6db_20210909.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/hourglass \
    --device cpu \
    --dump-info
```

## Usage

After conversion, the ONNX models will be saved in the `onnx_models` directory. Each model includes:
- `.onnx` file: The converted model
- `.json`: Model metadata and configuration
- `end2end.onnx`: Optional end-to-end model (if supported)

## References
- [MMDeploy Documentation](https://mmdeploy.readthedocs.io/en/latest/02-how-to-run/convert_model.html)
- [MMPose Model Zoo](https://github.com/open-mmlab/mmpose/blob/dev-1.x/demo/docs/en/mmdet_modelzoo.md)