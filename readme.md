# Hand Detection and Pose Estimation Models

This repository contains the hand detection and hand landmark models that the
RZ/V2H RDK hand applications use, as ONNX files, together with the scripts to
compile them for the DRP-AI with
[RUHMI MPU DRP-AI3](https://github.com/renesas/ruhmi-mpu-drp-ai3) and the
calibration images.

> **Note:** The models were compiled with DRP-AI TVM in earlier versions of
> this repository. RUHMI MPU DRP-AI3 replaces it.

## Repository Contents

| Directory | Contents |
|---|---|
| `palm_detection/` | Hand detection ONNX models (YOLOX, YOLOv8n rock paper scissors, MediaPipe palm detection, Gold-YOLO, RTMDet nano) |
| `hand_landmark_estimation/` | Hand landmark ONNX models (MediaPipe hand landmark, HRNetV2, RTMPose) |
| `compilation/` | RUHMI MPU DRP-AI3 compile scripts and the compilation tutorial |
| `dataset/` | Dataset sources ([dataset/readme.md](dataset/readme.md)), calibration images, and image selection scripts |
| `docs/` | Model training, conversion, and optimization notes |

## Compiling the Models for the RZ/V2H DRP-AI

Follow [compilation/tutorial_model_compilation.md](compilation/tutorial_model_compilation.md).
It lists the models that RUHMI MPU DRP-AI3 can compile, and covers the setup,
the calibration images, the commands for each model, and how to use the
compiled models in the ROS 2 packages. Not every ONNX model in this repository
can be compiled: Gold-YOLO, RTMPose, MediaPipe palm detection, and RTMDet nano
are kept as ONNX references only.

Other documents:

- [docs/train_and_convert_yolov8_model.md](docs/train_and_convert_yolov8_model.md): train the YOLOv8n rock paper scissors model and cut it for the DRP-AI
- [docs/convert_mediapipe_model.md](docs/convert_mediapipe_model.md): convert the MediaPipe models from TFLite to ONNX
- [docs/model_optimization_guide.md](docs/model_optimization_guide.md): simplify the ONNX models

## Converting MMPose Models to ONNX (Reference)

The following commands convert MMPose and MMDetection models to ONNX with
MMDeploy. They are kept for reference: of these models, only RTMDet nano and
RTMPose are in this repository, and RUHMI MPU DRP-AI3 cannot compile them. The
other models (Cascade R-CNN, ResNet, HRNet, Hourglass) are not tested with
RUHMI MPU DRP-AI3. The HRNetV2 model in this repository is
`hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx`.

Requirements: MMPose, MMDeploy, ONNX Runtime, and OpenCV. For the datasets,
see [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody/tree/master),
[FreiHand](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html),
and [OneHand10K](https://www.yangangwang.com/papers/WANG-MCC-2018-10.html).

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

### Output

After conversion, the ONNX models will be saved in the `onnx_models` directory. Each model includes:
- `.onnx` file: The converted model
- `.json`: Model metadata and configuration
- `end2end.onnx`: Optional end-to-end model (if supported)

## References
- [MMDeploy Documentation](https://mmdeploy.readthedocs.io/en/latest/02-how-to-run/convert_model.html)
- [MMPose Model Zoo](https://github.com/open-mmlab/mmpose/blob/dev-1.x/demo/docs/en/mmdet_modelzoo.md)
