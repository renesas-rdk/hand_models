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
