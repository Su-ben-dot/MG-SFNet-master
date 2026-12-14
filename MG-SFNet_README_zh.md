# MG-SFNet 训练指南

[English](MG-SFNet_README.md) | 简体中文

## 1. 配置环境

参考 [MMAction2 安装指南](docs/zh_cn/get_started/installation.md) 准备与本机 CUDA 匹配的 PyTorch 环境，然后在项目根目录安装 [requirements.txt](requirements.txt) 中的依赖和本项目。以下命令均在项目根目录执行。

```bash
python -m pip install -r requirements.txt -e ".[mim]"
```

## 2. 生成 UCF101 运动分数 JSON

以 UCF101 的第一个官方划分（Split 1）为例，按 [UCF101 数据准备指南](tools/data/ucf101/README_zh-CN.md) 将数据放在 `data/ucf101/` 下。保留原始视频，提取 RGB 帧，并生成视频和帧序列两种文件列表。无需提取光流。

运行以下命令，分别为训练集和验证集生成 JSON。数据和划分不变时，只需运行一次。

```bash
for split in train val; do
  python generate_multiscale_diff.py \
    --ann-file "data/ucf101/ucf101_${split}_split_1_rawframes.txt" \
    --frame-root data/ucf101/rawframes \
    --output "data/ucf101/${split}_rgb.json"
done
```

## 3. 启动训练

打开 [UCF101 配置文件](configs/recognition/slowfast/mg_sfnet_r50_ucf101.py)，将所有 `/mnt/data/UCF101` 替换为 `data/ucf101`，包括 `label_file` 中的路径。将两个运动分数路径改为上一步生成的文件。

```python
motion_train = 'data/ucf101/train_rgb.json'
motion_val = 'data/ucf101/val_rgb.json'
```

根据 GPU 数量选择一条命令启动训练。

**单卡训练**

```bash
python tools/train.py configs/recognition/slowfast/mg_sfnet_r50_ucf101.py
```

**双卡训练**

```bash
bash tools/dist_train.sh configs/recognition/slowfast/mg_sfnet_r50_ucf101.py 2
```

首次运行会下载预训练权重。训练期间自动进行验证，日志和模型权重保存在 `work_dirs/mg_sfnet_r50_ucf101/`。
