# Converting MMPose Models to ONNX Format for DexHand PoC

This guide demonstrates how to convert various MMPose models to ONNX format.

Reference: [MMDeploy Documentation](https://mmdeploy.readthedocs.io/en/latest/02-how-to-run/convert_model.html)

For dataset, refer to:
[COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody/tree/master)
[Freihand](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)

## Converting Models

### 1. RTMPose SimCC Model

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

### 2. ResNet Models (Fast but Less Accurate)

#### OneHand10K Dataset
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

#### FreiHand2D Dataset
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

### 3. HRNet Models (Higher Accuracy but More Computation)

#### OneHand10K Dataset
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

#### RHD2D Dataset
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

### 4. Hourglass Model (Good Balance Between Speed and Accuracy)

```bash
python ../mmdeploy/tools/deploy.py \
    ../mmdeploy/configs/mmpose/pose-detection_onnxruntime_static.py \
    ../mmpose/configs/hand_2d_keypoint/topdown_heatmap/coco_wholebody_hand/td-hm_hourglass52_8xb32-210e_coco-wholebody-hand-256x256.py \
    https://download.openmmlab.com/mmpose/hand/hourglass/hourglass52_coco_wholebody_hand_256x256-7b05c6db_20210909.pth \
    ../mmpose/tests/data/onehand10k/9.jpg \
    --work-dir onnx_models/hourglass \
    --device cpu \
    --dump-info