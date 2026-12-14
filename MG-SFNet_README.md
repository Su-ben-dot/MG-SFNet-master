# MG-SFNet Training Guide

English | [简体中文](MG-SFNet_README_zh.md)

## 1. Set up the environment

Follow the [MMAction2 installation guide](docs/en/get_started/installation.md) to set up PyTorch for your CUDA version. From the repository root, install this project and the dependencies in [requirements.txt](requirements.txt). Run all commands below from the same directory.

```bash
python -m pip install -r requirements.txt -e ".[mim]"
```

## 2. Generate motion scores for UCF101

This example uses UCF101 split 1. Follow the [UCF101 preparation guide](tools/data/ucf101/README.md) to prepare `data/ucf101/`. Keep the original videos, extract RGB frames, and generate both the video and rawframe file lists. You can skip optical flow.

Run this command once per dataset split to create separate JSON files for training and validation.

```bash
for split in train val; do
  python generate_multiscale_diff.py \
    --ann-file "data/ucf101/ucf101_${split}_split_1_rawframes.txt" \
    --frame-root data/ucf101/rawframes \
    --output "data/ucf101/${split}_rgb.json"
done
```

## 3. Start training

In the [UCF101 config](configs/recognition/slowfast/mg_sfnet_r50_ucf101.py), replace every occurrence of `/mnt/data/UCF101` with `data/ucf101`, including the path in `label_file`. Set the two motion score paths to the files you just generated.

```python
motion_train = 'data/ucf101/train_rgb.json'
motion_val = 'data/ucf101/val_rgb.json'
```

Choose one of the following commands based on your GPU count.

**Single GPU**

```bash
python tools/train.py configs/recognition/slowfast/mg_sfnet_r50_ucf101.py
```

**Two GPUs**

```bash
bash tools/dist_train.sh configs/recognition/slowfast/mg_sfnet_r50_ucf101.py 2
```

The first run downloads the pretrained weights. Training includes validation and saves logs and checkpoints to `work_dirs/mg_sfnet_r50_ucf101/`.
