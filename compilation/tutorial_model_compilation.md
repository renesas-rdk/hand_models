# DexHand Model Compilation Tutorial

This tutorial compiles the hand models for the RZ/V2H DRP-AI with
[RUHMI MPU DRP-AI3](https://github.com/renesas/ruhmi-mpu-drp-ai3)
(release `Release-2026-11-30`).

> **Note:** Earlier versions of this repository used DRP-AI TVM. RUHMI MPU
> DRP-AI3 replaces it, and the DRP-AI TVM scripts were removed. See
> [Changes from DRP-AI TVM](#changes-from-drp-ai-tvm).

## Supported Models

| Model | ONNX file | RUHMI MPU DRP-AI3 |
|---|---|---|
| YOLOX hand detection | `palm_detection/yolox/yolox_hand.onnx` | Supported |
| YOLOv8n rock paper scissors | `palm_detection/yolov8/yolov8n_rps_cut.onnx` | Supported |
| MediaPipe hand landmark (full, lite) | `hand_landmark_estimation/mp_hand_landmark/hand_landmark_{full,lite}.onnx` | Supported |
| HRNetV2 hand landmark | `hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx` | Supported |
| Gold-YOLO hand detection | `palm_detection/gold_yolo/*.onnx` | Not supported: `AveragePool` layers (4x4 stride 4, 9x9 stride 3, 11x11 stride 7) |
| RTMPose hand landmark | `hand_landmark_estimation/rtmpose/rtmpose.onnx` | Not supported: `ReduceL2`, `Squeeze`, `Unsqueeze` |
| MediaPipe palm detection | `palm_detection/mediapipe/palm_detection_*.onnx` | Not supported: `[ERROR A004] Failed at parse operation` on its 3-D outputs |
| RTMDet nano hand detection | `palm_detection/mmdetection/rtmdet_nano*.onnx` | Not supported: the model includes its post-processing (`TopK`, `NonMaxSuppression`, dynamic output shape); the DRP-AI Quantizer stops with `KeyError` |

RUHMI MPU DRP-AI3 runs the whole model on the DRP-AI. It has no CPU fallback
for operators that the DRP-AI Translator does not support.

## Prerequisites

Set up RUHMI MPU DRP-AI3 in the RZ/V2H RDK Docker container, as described in
the "Set Up RUHMI MPU DRP-AI3" page of the DRP-AI chapter of the RZ/V2H RDK
documentation (create the container, install the DRP-AI Translator with
`ruhmi-translator-setup`), and load its environment in your shell:

```bash
source ruhmi-env
```

Without the RDK container, follow the
[RUHMI MPU DRP-AI3 setup guide](https://github.com/renesas/ruhmi-mpu-drp-ai3/blob/main/setup/README.md)
and set `REPO_ROOT`, `TRANSLATOR`, `QUANTIZER`, and `SDK` as it describes.

Set the hand models directory and the output directory:

```bash
export HAND_MODELS_DIR=/path/to/hand_models
export DRPAI_MODELS_DIR=/path/to/output
mkdir -p $DRPAI_MODELS_DIR
```

The ONNX models and the calibration images are stored in Git LFS. Run
`git lfs pull` in `$HAND_MODELS_DIR` if the files are only LFS pointers.

## Compilation Scripts

Each `compile_onnx_model_quant_<model>.py` script in this directory is the
RUHMI MPU DRP-AI3 sample script (`$REPO_ROOT/tutorials/compile_onnx_model_quant.py`)
with the DRP-AI pre-processing of the model. The hand
models use a YUYV camera frame as the DRP-AI pre-processing input and crop a
region of it before resizing it to the model input.

| Script | Models | Pre-processing input | Crop | Normalization options |
|---|---|---|---|---|
| `compile_onnx_model_quant_yolox_hand_fhd_crop.py` | YOLOX hand | 1920 x 1920 | `0,0,1920,1920` | `--norm_mean [0,0,0] --norm_std [1/255,...]` |
| `compile_onnx_model_quant_yolov8_fhd_crop.py` | YOLOv8n rock paper scissors | 1920 x 1920 | `0,0,1920,1920` | `--norm_mean [0,0,0] --norm_std [1,1,1]` |
| `compile_onnx_model_quant_mp_handlandmark_fhd_crop.py` | MediaPipe hand landmark full / lite | 1920 x 1920 | `0,0,1920,1920` | `--norm_mean [0,0,0] --norm_std [1,1,1]` |
| `compile_onnx_model_quant_hrnetv2_fhd_crop.py` | HRNetV2 | 1920 x 1920 | `0,0,1920,1920` | none (ImageNet, the default) |
| `compile_onnx_model_quant_hrnetv2.py` | HRNetV2 (evaluation, VGA camera) | 640 x 480 | `192,0,256,256` | none (ImageNet, the default) |
| `compile_onnx_model_quant_mp_handlandmark.py` | MediaPipe hand landmark (evaluation, VGA camera) | 640 x 480 | `208,0,224,224` | `--norm_mean [0,0,0] --norm_std [1,1,1]` |

With the FHD crop scripts, the application changes the crop region at run time.

The scripts take the options of the RUHMI MPU DRP-AI3 sample script. Pass the
normalization of the model with `--norm_mean` and `--norm_std`, as in the
commands below. They import the RUHMI modules next to the sample
script, so copy them to `$REPO_ROOT/tutorials` and run them there:

```bash
cp $HAND_MODELS_DIR/compilation/compile_onnx_model_quant_*.py $REPO_ROOT/tutorials/
```

To compile a model with another pre-processing input, copy a script and
change `config.shape_in` and the `op.Crop(...)` operator in it.

## Calibration Images

The calibration images are in `$HAND_MODELS_DIR/dataset/scripts`:

| Directory | Images | Used for |
|---|---|---|
| `selected_hands` | 500 | YOLOX hand, HRNetV2 |
| `selected_rps_hands` | 150 | YOLOv8n rock paper scissors |
| `selected_freihand` | 500 | MediaPipe hand landmark |

The number of calibration images that you can use depends on the calibration
method of the DRP-AI Quantizer, not on RUHMI MPU DRP-AI3:

- `MinMax` (the default) updates the minimum and maximum values image by
  image, so its memory does not grow with the number of images. The YOLOX
  hand, YOLOv8n rock paper scissors, and HRNetV2 commands below use it with
  all the images.
- `Entropy` (`-p "--calibrate_method Entropy"`) keeps the outputs of all
  layers for all images in memory before it builds the histograms, so its
  memory grows with the number of images and the model size, and no option
  limits it. With the 500 images of `selected_freihand`, MediaPipe hand
  landmark needs more than 20 GB. DRP-AI TVM uses the same DRP-AI Quantizer
  and needs the same memory.

The `Entropy` commands below therefore use the following subsets, so that they
run in a Docker container with a 14 GB memory limit. If your PC has enough
memory, you can use the full directories instead.

| Subset | Images | Used for | Peak container memory (approx., includes file cache) |
|---|---|---|---|
| `selected_freihand_100` | 100 | MediaPipe hand landmark (`Entropy`) | 6 GB |
| `selected_hands_50` | 50 | HRNetV2 (`Entropy`) | 12 GB (more than 14 GB with 100 images) |

```bash
cd $HAND_MODELS_DIR/dataset/scripts
mkdir -p selected_freihand_100 selected_hands_50
ls selected_freihand | sort | awk 'NR % 5 == 1' | xargs -I{} cp selected_freihand/{} selected_freihand_100/
ls selected_hands | sort | awk 'NR % 10 == 1' | xargs -I{} cp selected_hands/{} selected_hands_50/
cd $REPO_ROOT/tutorials
```

## DexHand Demo Models (FHD Crop)

These are the models that the RZ/V2H RDK ROS 2 packages use. Run the commands
in `$REPO_ROOT/tutorials`.

### Palm Detection

YOLOX hand:

```bash
python3 compile_onnx_model_quant_yolox_hand_fhd_crop.py \
    $HAND_MODELS_DIR/palm_detection/yolox/yolox_hand.onnx \
    -o $DRPAI_MODELS_DIR/yolox_hand_fhd_crop \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,640,640 \
    --norm_mean [0,0,0] \
    --norm_std [0.00392156862745098,0.00392156862745098,0.00392156862745098] \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/
```

### Rock Paper Scissors Detection

YOLOv8n:

```bash
python3 compile_onnx_model_quant_yolov8_fhd_crop.py \
    $HAND_MODELS_DIR/palm_detection/yolov8/yolov8n_rps_cut.onnx \
    -o $DRPAI_MODELS_DIR/yolov8_rps \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,640,640 \
    --norm_mean [0,0,0] \
    --norm_std [1,1,1] \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_rps_hands
```

### Hand Landmark

MediaPipe hand landmark (recommended):

```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mp_handlandmark_fhd_crop.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/mp_hand_landmark/hand_landmark_full.onnx \
    -o $DRPAI_MODELS_DIR/mp_handlandmark_fhd_crop \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,224,224 \
    --norm_mean [0,0,0] \
    --norm_std [1,1,1] \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand_100/ \
    -p "--calibrate_method Entropy"
```

MediaPipe hand landmark lite:

```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mp_handlandmark_fhd_crop.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/mp_hand_landmark/hand_landmark_lite.onnx \
    -o $DRPAI_MODELS_DIR/mp_handlandmark_lite_fhd_crop \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,224,224 \
    --norm_mean [0,0,0] \
    --norm_std [1,1,1] \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand_100/ \
    -p "--calibrate_method Entropy"
```

HRNetV2 hand landmark:

```bash
python3 compile_onnx_model_quant_hrnetv2_fhd_crop.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o $DRPAI_MODELS_DIR/hrnetv2_hands_fhd_crop \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/
```

## Evaluation Models (VGA Center Crop)

HRNetV2:

```bash
python3 compile_onnx_model_quant_hrnetv2.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o $DRPAI_MODELS_DIR/hrnetv2_selected_hands \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands/
```

HRNetV2 with `Entropy` calibration:

```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_hrnetv2.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/hrnetv2/hrnetv2_onehand10k.onnx \
    -o $DRPAI_MODELS_DIR/hrnetv2_selected_hands_entropy \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,256,256 \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_hands_50/ \
    -p "--calibrate_method Entropy"
```

To calibrate HRNetV2 with hand regions from FreiHAND, create them with
`dataset/scripts/hand_roi_extractor.py` and pass that directory to `--images`.

MediaPipe hand landmark. Use `hand_landmark_lite.onnx` for the lite model:

```bash
SPARSE_ENABLE=false python3 compile_onnx_model_quant_mp_handlandmark.py \
    $HAND_MODELS_DIR/hand_landmark_estimation/mp_hand_landmark/hand_landmark_full.onnx \
    -o $DRPAI_MODELS_DIR/mediapipe_entropy \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    -s 1,3,224,224 \
    --norm_mean [0,0,0] \
    --norm_std [1,1,1] \
    --images $HAND_MODELS_DIR/dataset/scripts/selected_freihand_100/ \
    -p "--calibrate_method Entropy"
```

## Output Files

Each output directory holds the DRP-AI object files (`drp_desc.bin`,
`drp_config.mem`, `drp_param.bin`, `aimac_*.bin`, `weight.bin`, ...), the
memory map `addr_map.txt`, and the pre-processing object files in
`preprocess/`. The applications load the directory with `DrpAiRuntimeWrapper`
(`$REPO_ROOT/apps/DrpAiRuntimeWrapper.h`).

Copy the whole directory to the board, or only the files that the runtime
reads:

- Top level: `addr_map.txt`, `data_in_list.txt`, `data_out_list.txt`,
  `drp_param_info.txt`, `prepost_auto.yaml`, and the `.bin` and `.mem` files.
- `preprocess/`: `addr_map.txt`, `drp_param_info.txt`, and the `.bin` and
  `.mem` files.

`addr_map.yaml`, `drp_lib_info.txt`, `drp_param.txt`, `<model>_addr_map.txt`,
`preprocess/preprocess.yaml`, and the reports are not needed at run time.

## Using the Models in the ROS 2 Packages

The ROS 2 packages load the
models from `config/models/<model folder>`. To replace a model, copy the
runtime files of the output directory to the model folder, keeping its name:

| Output directory | Package | Model folder |
|---|---|---|
| `yolox_hand_fhd_crop` | `rzv_object_detection`, `rzv_pose_estimation` | `yolox_hand` |
| `yolov8_rps` | `rzv_object_detection` | `yolov8n_rps` |
| `mp_handlandmark_fhd_crop` | `rzv_pose_estimation` | `mediapipe_hand_landmark` |
| `hrnetv2_hands_fhd_crop` | `rzv_pose_estimation` | `hrnetv2_hand_landmark` |

## Changes from DRP-AI TVM

| DRP-AI TVM | RUHMI MPU DRP-AI3 |
|---|---|
| `cp compile_onnx_model_quant_<model>.py $TVM_ROOT/tutorials` | `cp compile_onnx_model_quant_<model>.py $REPO_ROOT/tutorials` (RUHMI MPU DRP-AI3 version of the script) |
| `-v 100` | Removed (the option does not exist). In DRP-AI TVM, `-v` only set the number of random frames used without `--images`; it did not limit the number of calibration images |
| `--mera1` | Removed (there is no MERA) |
| `OPTIMIZER_ENABLE=false` | Removed (the ONNX optimizer always runs) |
| `SPARSE_ENABLE=false` | Unchanged |
| `-p "<quantizer options>"` | Unchanged |
| `-p "--node_to_exclude ..."` runs the listed nodes on the CPU | No CPU fallback; every operator must be supported by the DRP-AI Translator |
| Output: `deploy.so`, `mera.plan`, ... | Output: DRP-AI object files, `addr_map.txt`, and `preprocess/` |
| Runtime: `MeraDrpRuntimeWrapper` | Runtime: `DrpAiRuntimeWrapper` |
