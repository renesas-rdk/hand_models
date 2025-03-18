# ONNX Model Optimization Guide

## Model Simplification Tool
```bash
pip install onnxsim
python -m onnxsim sample.onnx sample_simplified.onnx
```
## MediaPipe Hand Landmark Full

### Operator Comparison

| Operator          | Original Model | Simplified Model |
|-------------------|----------------|------------------|
| Add               | 9              | 9                |
| Clip              | 32             | 32               |
| Constant          | 104            | 104              |
| Conv              | 47             | 47               |
| Gemm              | 4              | 4                |
| GlobalAveragePool | 1              | 1                |
| Sigmoid           | 2              | 2                |
| Squeeze           | 1              | 1                |
| Model Size        | 10.4MiB        | 10.4MiB          |

## MediaPipe Palm Detection Full

### Operator Comparison

| Operator    | Original Model | Simplified Model |
|-------------|----------------|------------------|
| Add         | 30             | 30               |
| Concat      | 2              | 2                |
| Constant    | 140            | 140              |
| Conv        | 63             | 63               |
| MaxPool     | 4              | 4                |
| PRelu       | 31             | 31               |
| Pad         | 3              | 3                |
| Reshape     | 4              | 4                |
| Resize      | 2              | 2                |
| Transpose   | 4              | 4                |
| Model Size  | 4.4MiB         | 4.4MiB           |

## MediaPipe Palm Detection (palm_detection_full_inf_post_192x192)

### Operator Comparison
| Operator          | Original Model | Simplified Model |
|-------------------|----------------|------------------|
| Add               | 63             | 63               |
| Concat            | 4              | 4                |
| Constant          | 154            | 151              |
| Conv              | 63             | 63               |
| Div               | 1              | 1                |
| Gather            | 7              | 7                |
| MaxPool           | 4              | 4                |
| Mul               | 32             | 32               |
| Neg               | 31             | 31               |
| NonMaxSuppression | 1              | 1                |
| Pad               | 3              | 3                |
| Relu              | 62             | 62               |
| Reshape           | 4              | 4                |
| Resize            | 2              | 2                |
| Sigmoid           | 1              | 1                |
| Slice             | 6              | 6                |
| Squeeze           | 2              | 2                |
| Sub               | 1              | 1                |
| Transpose         | 4              | 4                |
| Unsqueeze         | 4              | 3                |
| Model Size        | 4.6MiB         | 4.6MiB           |

## RTMPose SimCC Model Analysis

### Operator Comparison

| Operator          | Original Model | Simplified Model |
|-------------------|----------------|------------------|
| Add               | 12             | 12               |
| Clip              | 2              | 2                |
| Concat            | 6              | 6                |
| Constant          | 141            | 141              |
| Conv              | 62             | 62               |
| Div               | 3              | 3                |
| GlobalAveragePool | 4              | 4                |
| HardSigmoid       | 4              | 4                |
| MatMul            | 7              | 7                |
| MaxPool           | 3              | 3                |
| Mul               | 70             | 70               |
| ReduceL2          | 2              | 2                |
| Relu              | 1              | 1                |
| Reshape           | 1              | 1                |
| Shape             | 1              | 1                |
| Sigmoid           | 58             | 58               |
| Slice             | 1              | 1                |
| Split             | 2              | 2                |
| Squeeze           | 2              | 2                |
| Transpose         | 1              | 1                |
| Unsqueeze         | 1              | 1                |
| Model Size        | 52.6MiB        | 52.6MiB          |

### DRP Compatibility Notes
- **v1.02**: Unsupported operators - HardSigmoid, ReduceL2, Shape, Split
- **v1.03**: Unsupported operators - HardSigmoid, ReduceL2, Shape

## HRNetV2 Model Analysis

### Operator Comparison

| Operator    | Original Model | Simplified Model |
|-------------|----------------|------------------|
| Add         | 196            | 170              |
| Concat      | 5              | 1                |
| Constant    | 622            | 622              |
| Conv        | 307            | 307              |
| Relu        | 269            | 269              |
| Resize      | 35             | 35               |
| Shape       | 4              | 0                |
| Slice       | 4              | 0                |
| Model Size  | 36.9MiB        | 37.0MiB          |
