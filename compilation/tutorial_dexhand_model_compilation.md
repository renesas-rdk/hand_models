# DexHand Model Compilation Tutorial

This tutorial demonstrates how to compile various hand pose estimation models using TVM.

## Prerequisites

First, change to the TVM tutorials directory and copy the compilation script:
```bash
cd $TVM_ROOT/tutorials
cp comipile_onnx_model_quant_<model>.py .
```

## HRNetV2 Model Compilation

### With Selected Hands Dataset
```bash
python3 compile_onnx_model_quant_hrnetv2.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/hrnetv2_onehand10k.onnx \
    -o hrnetv2_hands \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images /home/baoandu/ws/datasets/scripts/selected_hands/ \
    -v 100
```

### With FreiHand Dataset
```bash
python3 compile_onnx_model_quant_hrnetv2.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/hrnetv2_onehand10k.onnx \
    -o hrnetv2_freihand \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images /home/baoandu/ws/datasets/scripts/freihand_rois/ \
    -v 100
```

### Entropy Calibration (Note: Currently Not Working)
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_hrnetv2.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/hrnetv2_onehand10k.onnx \
    -o hrnetv2_hands_entropy \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images /home/baoandu/ws/datasets/scripts/selected_hands/ \
    -v 100 \
    -p "--calibrate_method Entropy"
```

## RTMPose Model Compilation

### Basic Compilation with FreiHand Dataset
```bash
python3 compile_onnx_model_quant_rtmpose.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/rtmpose.onnx \
    -o rtmpose_freihand \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images /home/baoandu/ws/datasets/scripts/selected_freihand/ \
    -v 100
```

### Optimized Compilation (Recommended)
```bash
SPARSE_ENABLE=false OPTIMIZER_ENABLE=false python3 compile_onnx_model_quant_rtmpose.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/rtmpose.onnx \
    -o rtmpose \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,256,256 \
    --images /home/baoandu/ws/datasets/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy --node_to_exclude /Shape,/Slice,/Concat,/Reshape,/mlp/mlp.0/ReduceL2,/mlp/mlp.0/Mul,/mlp/mlp.0/Clip,/mlp/mlp.0/Div,/mlp/mlp.0/Mul_1,/mlp/mlp.1/MatMul,/gau/ln/ReduceL2,/gau/ln/Mul,/gau/ln/Clip,/gau/ln/Div,/gau/ln/Mul_1,/gau/uv/MatMul,/gau/act_fn/Sigmoid,/gau/act_fn/Mul,/gau/Split,/gau/Unsqueeze,/gau/Mul,/gau/Add,/gau/Split_1,/gau/Squeeze_1,/gau/Transpose,/gau/Squeeze,/gau/MatMul,/gau/Div,/gau/Relu,/gau/Mul_1,/gau/MatMul_1,/gau/Mul_2,/gau/o/MatMul,/gau/res_scale/Mul,/gau/Add_1,/cls_x/MatMul,/cls_y/MatMul"
```

## MediaPipe Hand Landmark Models

### Full Model
```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mediapipe.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/hand_landmark_full.onnx \
    -o mediapipe_entropy \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,224,224 \
    --images /home/baoandu/ws/datasets/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy"
```

### Lite Model
```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mediapipe.py \
    /home/baoandu/ws/wip/dex_hand/hand_models/hand_landmark_lite.onnx \
    -o mediapipe_lite_entropy \
    -t $SDK \
    -d $TRANSLATOR \
    -c $QUANTIZER \
    -s 1,3,224,224 \
    --images /home/baoandu/ws/datasets/scripts/selected_freihand/ \
    -v 100 \
    -p "--calibrate_method Entropy"