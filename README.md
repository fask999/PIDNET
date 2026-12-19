<div align="center">

# PIDNet

### A Real-time Semantic Segmentation Network Inspired from PID Controller

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Cityscapes%20%7C%20CamVid-orange.svg)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2206.02066-b31b1b.svg)](https://arxiv.org/pdf/2206.02066)

基于 PID 控制器思想的三分支实时语义分割网络：以额外的边界分支弥补双分支网络的过冲问题，
在 Cityscapes 与 CamVid 上兼顾精度与速度。

[论文](https://arxiv.org/pdf/2206.02066) · [官方仓库](https://github.com/XuJiacong/PIDNet) · 本仓库为官方代码的同步副本（fork）

</div>

---

## ✨ 亮点

- **新颖的三分支结构**：在双分支网络上引入边界（D）分支，模拟 PID 控制器的 P / I / D 三个环节，分别负责细节保留、上下文嵌入与边界检测，缓解以往模型的过冲（overshoot）问题。
- **精度与速度兼顾**（以下为论文/官方 README 报告的数据，非本仓库复测）：PIDNet-S 在 Cityscapes 测试集 78.6% mIoU @ 93.2 FPS、CamVid 测试集 80.1% mIoU @ 153.7 FPS；PIDNet-L 在 Cityscapes 达到 80.6% mIoU，是当时实时网络中最准的一个。
- **三档规模齐全**：PIDNet-S / M / L 三种尺寸，配置与预训练权重一一对应，可按算力选型。

<p align="center">
  <img src="figs/cityscapes_score.jpg" alt="Cityscapes 上实时模型的精度-速度对比" width="500"/></br>
  <span>Cityscapes 测试集上实时模型的推理速度与精度对比（图源：仓库 figs/）</span>
</p>

## 🧠 架构示意

```mermaid
flowchart LR
    IN["输入图像"] --> P["P 分支<br/>细节保留<br/>(Proportional)"]
    IN --> I["I 分支<br/>上下文嵌入<br/>(Integral)"]
    IN --> D["D 分支<br/>边界检测<br/>(Derivative)"]
    P --> PAG["Pag 融合模块"]
    I --> PAG
    D --> BAG["Bag 融合模块"]
    PAG --> BAG
    BAG --> HEAD["分割头"]
    HEAD --> OUT["语义分割结果"]
```

> 架构原图见 [`figs/pidnet.jpg`](figs/pidnet.jpg)，详细结构表见 [`figs/pidnet_table.jpg`](figs/pidnet_table.jpg)。

## 🖼️ 效果示例（仓库自带样例的真实输出）

<p align="center">
  <span>上：samples/ 中的 Cityscapes 输入图；下：samples/outputs/ 中对应的预测结果（仓库自带文件拼接，未做任何修饰）</span>
</p>

演示视频（原图 / PIDNet-S / PIDNet-L 三栏对比）见 [`figs/video1_all.gif`](figs/video1_all.gif) 与 [`figs/video2_all.gif`](figs/video2_all.gif)。

## 🚀 快速开始

### 0. 准备数据

- 下载 [Cityscapes](https://www.cityscapes-dataset.com/) 与 [CamVid](http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) 数据集，分别解压到 `data/cityscapes` 与 `data/camvid`；
- 检查 `data/list` 中列表文件里的路径是否与本地数据对应；
- CamVid 数据准备的注意事项（数据来源与划分）见原 README 的说明，**不要直接使用 Kaggle 上的划分**，其划分有误、会得到异常偏高的精度。

### 1. 训练

下载 ImageNet 预训练模型放入 `pretrained_models/imagenet/`，例如在 Cityscapes 上训练 PIDNet-S（2 卡、总 batch 12）：

```bash
python tools/train.py --cfg configs/cityscapes/pidnet_small_cityscapes.yaml GPUS (0,1) TRAIN.BATCH_SIZE_PER_GPU 6
```

或用 train+val 一起训练 PIDNet-L（4 卡、总 batch 12）：

```bash
python tools/train.py --cfg configs/cityscapes/pidnet_large_cityscapes_trainval.yaml GPUS (0,1,2,3) TRAIN.BATCH_SIZE_PER_GPU 3
```

### 2. 评估

下载微调好的模型放入 `pretrained_models/cityscapes/` 或 `pretrained_models/camvid/`：

```bash
# Cityscapes 验证集（PIDNet-S）
python tools/eval.py --cfg configs/cityscapes/pidnet_small_cityscapes.yaml \
                     TEST.MODEL_FILE pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt

# CamVid 测试集（PIDNet-M）
python tools/eval.py --cfg configs/camvid/pidnet_medium_camvid.yaml \
                     TEST.MODEL_FILE pretrained_models/camvid/PIDNet_M_Camvid_Test.pt \
                     DATASET.TEST_SET list/camvid/test.lst
```

### 3. 测速

```bash
python models/speed/pidnet_speed.py --a 'pidnet-s' --c 19 --r 1024 2048
```

### 4. 自定义图片推理

把图片放进 `samples/`，用 Cityscapes 预训练的 PIDNet-L 推理（`.png` 为例）：

```bash
python tools/custom.py --a 'pidnet-l' --p '../pretrained_models/cityscapes/PIDNet_L_Cityscapes_test.pt' --t '.png'
```

## 📦 预训练模型

ImageNet 预训练（S / M / L）与 Cityscapes、CamVid 微调模型的下载链接见原 README 的模型表格。
官方报告的成绩（单卡 RTX 3090 测速，无第三方加速库）：

| 数据集 | 模型 | Val (% mIoU) | Test (% mIoU) | FPS |
|:---:|:---:|:---:|:---:|:---:|
| Cityscapes | PIDNet-S | 78.8 | 78.6 | 93.2 |
| Cityscapes | PIDNet-M | 79.9 | 79.8 | 42.2 |
| Cityscapes | PIDNet-L | 80.9 | 80.6 | 31.1 |
| CamVid | PIDNet-S | - | 80.1 | 153.7 |
| CamVid | PIDNet-M | - | 82.0 | 85.6 |

> ⚠️ 原 README 提示：部分旧下载链接已失效，全部权重可从原 README 顶部的汇总链接下载。

## 📁 目录结构

```text
PIDNet/
├── configs/            # 训练/评估配置（cityscapes、camvid 各 S/M/L 及 trainval 变体）
│   ├── cityscapes/
│   ├── camvid/
│   └── default.py
├── datasets/           # 数据集加载（base_dataset、cityscapes、camvid）
├── data/
│   ├── cityscapes/     # Cityscapes 数据（需自行下载放入）
│   ├── camvid/         # CamVid 数据（images / labels）
│   └── list/           # 训练/验证/测试列表
├── models/
│   ├── pidnet.py       # PIDNet 主干网络
│   ├── model_utils.py
│   ├── speed/          # 测速脚本
│   └── others/
├── tools/
│   ├── train.py        # 训练入口
│   ├── eval.py         # 评估入口
│   └── custom.py       # 自定义图片推理
├── pretrained_models/  # 预训练权重目录（imagenet / cityscapes / camvid）
├── samples/            # 示例输入图，outputs/ 为对应预测结果
├── figs/               # 论文图与演示动图
└── utils/
```

## 📝 说明

- 本实现基于 [HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) 修改；延迟测量代码借鉴自 [DDRNet](https://github.com/ydhongHIT/DDRNet)。
- 本仓库（fask999/PIDNET）为官方仓库的同步副本，便于在此基础上做后续实验与改进；功能与数据以官方实现为准。

## 📖 引用

```bibtex
@misc{xu2022pidnet,
      title={PIDNet: A Real-time Semantic Segmentation Network Inspired from PID Controller},
      author={Jiacong Xu and Zixiang Xiong and Shankar P. Bhattacharyya},
      year={2022},
      eprint={2206.02066},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

## 📄 License

[MIT](LICENSE)
