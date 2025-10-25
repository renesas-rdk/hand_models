# DexHand Model Compilation Tutorial

This tutorial demonstrates how to compile various models for the DexHand project using TVM.

## Prerequisites

First, set the hand models directory environment variable:
```bash
export HAND_MODELS_DIR=/path/to/hand_models
```

Next, change to the TVM tutorials directory and copy the compilation script:
```bash
cd $TVM_ROOT/tutorials
cp ${HAND_MODELS_DIR}/compilation/compile_onnx_model_quant_<model>.py .
```

## DexHand Demo Models (FHD Crop with DRP-AI Preprocessing)

### Palm Detection Models

#### YoloX Hand
```bash
python3 compile_onnx_model_quant_yolox_hand_fhd_crop.py \
    $HAND_MODELS_DIR/palm_detection/yolox/yolox_hand.onnx \
    -o ../data/yolox_hand_fhd_crop \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,640,640 \
    -v 100 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/
```

#### Gold YOLO Hand Models

Gold YOLO Nano:
```bash
python3 compile_onnx_model_quant_gold_yolo_fhd_crop.py \
    $HAND_MODELS_DIR/palm_detection/gold_yolo/gold_yolo_n_hand_0303_0.4172_1x3x480x640.onnx \
    -o ../data/gold_yolo_n_fhd_crop \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,480,640 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/ \
    -v 100
```

### Rock Paper Scissor Model

Yolov8 Rock Paper Scissor Dection model
```bash
python3 compile_onnx_model_quant_yolov8_fhd_crop.py \
    $HAND_MODELS_DIR/palm_detection/yolov8/yolov8n_rps_cut.onnx \
    -o yolov8_rps \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,640,640 \
    -v 100 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_rps_hands
```

### Hand Landmark Models

#### MediaPipe Hand Landmark (Recommended)
Best performance and accuracy:
```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mp_handlandmark_fhd_crop.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/mp_hand_landmark/hand_landmark_full.onnx \
    -o ../data/mp_handlandmark_fhd_crop \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,224,224 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy"
```

#### RTMPose Hand Landmark
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_rtmpose_fhd_crop.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/rtmpose/rtmpose.onnx \
    -o ../data/rtmpose_fhd_crop \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy --node_to_exclude /Shape,/Slice,/Concat,/Reshape,/mlp/mlp.0/ReduceL2,/mlp/mlp.0/Mul,/mlp/mlp.0/Clip,/mlp/mlp.0/Div,/mlp/mlp.0/Mul_1,/mlp/mlp.1/MatMul,/gau/ln/ReduceL2,/gau/ln/Mul,/gau/ln/Clip,/gau/ln/Div,/gau/ln/Mul_1,/gau/uv/MatMul,/gau/act_fn/Sigmoid,/gau/act_fn/Mul,/gau/Split,/gau/Unsqueeze,/gau/Mul,/gau/Add,/gau/Split_1,/gau/Squeeze_1,/gau/Transpose,/gau/Squeeze,/gau/MatMul,/gau/Div,/gau/Relu,/gau/Mul_1,/gau/MatMul_1,/gau/Mul_2,/gau/o/MatMul,/gau/res_scale/Mul,/gau/Add_1,/cls_x/MatMul,/cls_y/MatMul"
```

#### HRNetv2 Hand Landmark
```bash
python3 compile_onnx_model_quant_hrnetv2_fhd_crop.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o ../data/hrnetv2_hands_fhd_crop \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/ \
    -v 100
```

## Evaluation Models

### HRNetv2 Evaluation

With Selected Hands Dataset:
```bash
python3 compile_onnx_model_quant_hrnetv2.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o ../data/hrnetv2_selected_hands \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/ \
    -v 100
```

With FreiHand Dataset:
```bash
python3 compile_onnx_model_quant_hrnetv2.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o ../data/hrnetv2_freihand \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/freihand_rois/ \
    -v 100
```

With Entropy Calibration:
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_hrnetv2.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o ../data/hrnetv2_selected_hands_entropy \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/ \
    -v 100 \
    -p "--calibrate_method Entropy"
```

### RTMPose Evaluation

Basic Compilation:
```bash
python3 compile_onnx_model_quant_rtmpose.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/rtmpose/rtmpose.onnx \
    -o ../data/rtmpose_freihand \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100
```

Optimized Compilation (Recommended):
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_rtmpose.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/rtmpose/rtmpose.onnx \
    -o ../data/rtmpose_optimized \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy --node_to_exclude /Shape,/Slice,/Concat,/Reshape,/mlp/mlp.0/ReduceL2,/mlp/mlp.0/Mul,/mlp/mlp.0/Clip,/mlp/mlp.0/Div,/mlp/mlp.0/Mul_1,/mlp/mlp.1/MatMul,/gau/ln/ReduceL2,/gau/ln/Mul,/gau/ln/Clip,/gau/ln/Div,/gau/ln/Mul_1,/gau/uv/MatMul,/gau/act_fn/Sigmoid,/gau/act_fn/Mul,/gau/Split,/gau/Unsqueeze,/gau/Mul,/gau/Add,/gau/Split_1,/gau/Squeeze_1,/gau/Transpose,/gau/Squeeze,/gau/MatMul,/gau/Div,/gau/Relu,/gau/Mul_1,/gau/MatMul_1,/gau/Mul_2,/gau/o/MatMul,/gau/res_scale/Mul,/gau/Add_1,/cls_x/MatMul,/cls_y/MatMul"
```

### MediaPipe Evaluation

Full Model:
```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mediapipe.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/mp_hand_landmark/hand_landmark_full.onnx \
    -o ../data/mediapipe_entropy \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,224,224 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy"
```

Lite Model:
```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mediapipe.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/mp_hand_landmark/hand_landmark_lite.onnx \
    -o ../data/mediapipe_lite_entropy \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,224,224 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy"
```

## Additional Models

### MediaPipe Palm Detection
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_mp_palm_det.py \
    $HAND_MODELS_DIR/palm_detection/mediapipe/palm_detection_full.onnx \
    -o ../data/mp_palm_det \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,192,192 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100
```

### RTMDet Nano
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_rtmdet.py \
    $HAND_MODELS_DIR/palm_detection/mmdetection/rtmdet_nano_simplified.onnx \
    -o ../data/rtmdet_nano \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,320,320 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand/ \
    -v 100
```

### Reserved FHD Preprocess with Crop for YoloX
```bash
python3 compile_onnx_model_quant_yolox_fhd_crop.py \
    $TVM_ROOT/how-to/sample_app_v2h/app_yolox_cam/yolox-S_VOC.onnx \
    -o ../data/yolox_fhd_crop \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,640,640 \
    -v 100 \
    --images $TRANSLATOR/../GettingStarted/tutorials/calibrate_sample/
```
