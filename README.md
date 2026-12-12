# DGG: Dynamic Gesture-Guided Pedestrian Intention Prediction via Dual-Stream Information Fusion

[![IEEE ITSC 2025](https://img.shields.io/badge/IEEE%20ITSC-2025-blue.svg)](https://ieeexplore.ieee.org/abstract/document/11423687)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Official PyTorch implementation of the IEEE ITSC 2025 paper:

> **Dynamic Gesture-Guided Pedestrian Intention Prediction via Dual-Stream Information Fusion**  
> Yaoning Li<sup>1</sup>, Zhang Zhang<sup>1,3\*</sup>, Ming-Zhe Li<sup>1,2</sup>, Da Li<sup>1</sup>, Liang Wang<sup>1,3</sup>  
> <sup>1</sup>New Laboratory of Pattern Recognition (NLPR), State Key Laboratory of Multimodal Artificial Intelligence Systems (MAIS), Institute of Automation, Chinese Academy of Sciences (CASIA)  
> <sup>2</sup>Pattern Recognition and Intelligent Systems Lab, School of Artificial Intelligence, BUPT  
> <sup>3</sup>School of Artificial Intelligence, University of Chinese Academy of Sciences (UCAS)  
> <sup>\*</sup>Corresponding author: Zhang Zhang (`zzhang@nlpr.ia.ac.cn`)  
> **Paper:** [IEEE Xplore (Document 11423687)](https://ieeexplore.ieee.org/abstract/document/11423687)

---

## Abstract

In the field of autonomous driving, Pedestrian Intention Prediction (PIP) aims to accurately determine whether pedestrians intend to cross the street or not. Most current models primarily rely on global spatio-temporal relationships between pedestrians and ego-vehicles while neglecting fine-grained dynamic gestures, leading to underestimated crossing intentions and low recall rates.

To address this issue, we propose a **Dynamic Gesture-Guided (DGG)** PIP framework with a **dual-stream information fusion network** that integrates global spatio-temporal features and local dynamic gesture motions at two levels:
- **Global Information Encoder (GE)**: A TrEP-based Transformer encoder ($C_e = 32$, 2 heads, 2 layers) encoding bounding boxes, bounding box centers, and ego-vehicle speed / driver behavior ($B \times T \times 7$).
- **Dynamic Information / Motion Encoder (ME)**: A 3-layer MotionBERT (DSTformer) spatio-temporal encoder ($C_d = 512$) extracting fine-grained dynamic gesture representations from 2D pose sequences and joint confidences ($B \times T \times J \times 3$).
- **Feature-Level Fusion Module (FM)**: A bidirectional multi-head cross-attention module ($C_f = 512$, 8 heads) with adaptive weighted residual connections combining global spatio-temporal features and dynamic gesture features.
- **Score-Level Gating Module (GM)**: A logistic regression-based gating module (LBFGS, class-balanced, 50,000 iterations) that adaptively selects the more reliable prediction between the GE and FM outputs.

---

## Architecture

### Overall Dual-Stream Framework
<p align="center">
  <img src="assets/overview.png" width="90%" alt="Overview of the DGG framework"/>
</p>
<p align="center">
  <em>Overview of the proposed DGG model. In Stage 1 (green boxes), the Global Information Encoder (GE) and Dynamic Information Encoder (ME) are trained individually. In Stage 2 (yellow box), both encoders are frozen while the Fusion Module (FM) and Gating Module (GM) are trained.</em>
</p>

### Cross-Attention Fusion & Gating Module
<p align="center">
  <img src="assets/fusion_module.png" width="80%" alt="Cross-Attention Fusion Module"/>
</p>
<p align="center">
  <em>Illustration of the cross-attention Feature-Level Fusion Module (FM) and Score-Level Gating Module (GM).</em>
</p>

---

## Main Results

### Comparisons on JAAD (Table I)

| Method | Spatio-Temporal Modal | Local Modal | Acc | AUC | F1 | P | R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ATGC | EC | ✗ | 0.64 | 0.60 | 0.53 | 0.50 | 0.63 |
| I3D | F | ✗ | 0.82 | 0.75 | 0.55 | 0.49 | 0.63 |
| MM-LSTM | F, O | ✗ | 0.80 | 0.77 | 0.58 | 0.51 | 0.67 |
| SF-GRU | B, F, EC, ES | PE | 0.83 | 0.77 | 0.58 | 0.51 | 0.67 |
| PCPA | B, ES | PE, LC | 0.83 | 0.77 | 0.57 | 0.50 | 0.66 |
| MMHA | S, PM, ES | LC | 0.84 | 0.80 | **0.62** | 0.54 | **0.73** |
| BiPed | F, S, PM, ES, GL | ✗ | 0.83 | 0.79 | 0.60 | 0.52 | 0.71 |
| TrEP (Baseline) | B, ES | ✗ | **0.87** | **0.88** | 0.61 | **0.62** | 0.60 |
| **DGG (Ours)** | B, ES | PE | 0.86 | **0.88** | **0.62** | 0.60 | 0.66 |

### Comparisons on PIE (Table II)

| Method | Spatio-Temporal Modal | Local Modal | Acc | AUC | F1 | P | R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ATGC | EC | ✗ | 0.59 | 0.55 | 0.36 | 0.35 | 0.37 |
| I3D | F | ✗ | 0.79 | 0.75 | 0.64 | 0.61 | 0.67 |
| MM-LSTM | F, O | ✗ | 0.84 | 0.84 | 0.75 | 0.68 | 0.84 |
| SF-GRU | F, EC, B, ES | PE | 0.86 | 0.83 | 0.75 | 0.73 | 0.77 |
| PCPA | B, ES | PE, LC | 0.86 | 0.84 | 0.76 | 0.73 | 0.79 |
| MMHA | S, PM, ES | LC | 0.89 | 0.88 | 0.81 | 0.77 | 0.85 |
| MCIP | B, S, ES | PE, LC | 0.89 | 0.87 | 0.81 | 0.81 | 0.81 |
| CIPF | B, S, ES, F | PE, LC | **0.91** | 0.89 | 0.84 | 0.85 | 0.83 |
| BiPed | F, S, PM, ES, GL | ✗ | **0.91** | 0.90 | **0.85** | 0.82 | **0.88** |
| PiP-Net | B, ES, S, D, CI | PE, LC, LM | **0.91** | 0.90 | 0.84 | 0.85 | 0.84 |
| TrEP (Baseline) | B, ES | ✗ | **0.91** | **0.93** | 0.83 | **0.87** | 0.80 |
| **DGG (Ours)** | B, ES | PE | **0.91** | **0.93** | 0.84 | 0.84 | 0.85 |

### Ablation Study on PIE & JAAD (Table III)

| Modules | PIE Acc | PIE F1 | PIE P | PIE R | JAAD Acc | JAAD F1 | JAAD P | JAAD R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GE | 0.91 | 0.83 | **0.87** | 0.80 | **0.87** | 0.61 | **0.62** | 0.60 |
| ME | 0.85 | 0.72 | 0.77 | 0.69 | 0.85 | 0.46 | 0.59 | 0.38 |
| GE + ME + GM | 0.90 | 0.81 | 0.84 | 0.78 | 0.87 | **0.63** | 0.62 | 0.63 |
| GE + ME + FM | 0.90 | 0.81 | 0.85 | 0.77 | 0.85 | 0.61 | 0.57 | 0.66 |
| **DGG (Ours: GE + ME + FM + GM)** | **0.91** | **0.84** | 0.84 | **0.85** | 0.86 | 0.62 | 0.60 | **0.66** |

---

## Repository Structure

```text
DGG/
├── main.py                         # Unified CLI entry point (train / test / extract / decision)
├── assets/
│   ├── overview.png                # Overall DGG dual-stream framework diagram (Fig. 2)
│   └── fusion_module.png           # Cross-attention fusion & gating module diagram (Fig. 3)
├── configs/
│   ├── context_trep.yaml           # Stage 1a: Global Information Encoder (GE / TrEP)
│   ├── gesture_motionbert.yaml     # Stage 1b: Dynamic Motion Encoder (ME / MotionBERT)
│   ├── dgg_fusion.yaml             # Stage 2a: Feature-Level Fusion Module (FM / Cross-Attention)
│   ├── dgg_decision.yaml           # Stage 2b: Score-Level Gating Module (GM / Logistic Regression)
│   └── baselines/                  # Preserved skeleton baselines & fusion ablation configs
│       ├── hi_trs.yaml
│       ├── sktrans.yaml
│       ├── efficientgcn.yaml
│       └── fusion_ablation.yaml
├── models/
│   ├── dgg.py                      # GE, ME, FM (CrossAttentionFusion) & baseline architectures
│   ├── loss.py                     # Evidential Deep Learning (EDL) losses
│   ├── transformer/                # DSTformer, ActionNet, Hi-TRS, Transkeleton, attention blocks
│   └── efficentgcn/                # EfficientGCN baseline
├── datasets/
│   └── dataset.py                  # JAAD / PIE / PSI data preparation & Dataset classes
├── engine/
│   ├── initializer.py              # Device, dataloader, model, optimizer & scheduler setup
│   ├── processor.py                # Single-stream trainer & prediction extractor
│   ├── processor_tb_one.py         # Dual-stream fusion (FM) & gating module (GM) trainer
│   └── processor_tb.py             # Alternating weight/bias dual-stream trainer
├── utils/
│   └── utils.py                    # Checkpointing, pose augmentation, metrics & logging
├── PedestrianActionBenchmark/      # Dataset interfaces for JAAD / PIE / PSI
├── requirements.txt
├── environment.yml
└── LICENSE
```

---

## Installation

### Option 1: Conda
```bash
conda env create -f environment.yml
conda activate dgg
```

### Option 2: Pip
```bash
conda create -n dgg python=3.10 -y
conda activate dgg
pip install -r requirements.txt
```

---

## Data & Pretrained Weights Preparation

### 1. Datasets (PIE & JAAD)
Following the evaluation protocols of PIE and JAAD with a clip sampling overlap of `0.5` (PIE: 3,975 training sequences / 995 crossing; JAAD: 3,915 training sequences / 800 crossing), we re-extract 2D pedestrian poses and per-joint confidence scores using [MMPose](https://github.com/open-mmlab/mmpose). Place the preprocessed `.pkl` files under `./data/`:

```text
data/
├── PIE_data/
│   ├── PIE_train.pkl
│   ├── PIE_val.pkl
│   └── PIE_test.pkl
└── JAAD_data/
    ├── JAAD_train.pkl
    ├── JAAD_val.pkl
    └── JAAD_test.pkl
```

> If preprocessed `.pkl` files are not present, `datasets/dataset.py` uses the `PedestrianActionBenchmark` loaders to construct and cache them automatically.

### 2. Pretrained MotionBERT Weights (Optional)
Download the pretrained **MotionBERT** checkpoint (`motionBERT_pretrain.bin`) from the official [MotionBERT repository](https://github.com/Walter0807/MotionBERT) and place it in `./pretrained/`:

```text
pretrained/
└── motionBERT_pretrain.bin
```

---

## Usage

As illustrated in Fig. 2 of the paper, training is organized into two stages, all executed via [`main.py`](main.py). Use `--dataset PIE` or `--dataset JAAD` and `--gpus 0` to override dataset and GPU settings directly from the CLI.

### Stage 1: Train Dual-Stream Encoders Individually

**1a. Global Information Encoder (GE / TrEP)**
```bash
# Train & evaluate GE
python main.py --config configs/context_trep.yaml --dataset PIE --gpus 0

# Extract GE train/val/test logits for the Gating Module (GM)
python main.py --config configs/context_trep.yaml --dataset PIE --gpus 0 --extract_mod
```

**1b. Dynamic Motion Encoder (ME / MotionBERT)**
```bash
python main.py --config configs/gesture_motionbert.yaml --dataset PIE --gpus 0
```

### Stage 2: Train Fusion Module (FM) & Gating Module (GM)

**2a. Feature-Level Fusion Module (FM)**  
Set `context_model.pretrained_path` and `pose_model.pretrained_path` in `configs/dgg_fusion.yaml` to the Stage-1 checkpoints (`./workdir/.../*.pth.tar`), keeping both encoders frozen (`finetune: False`), then run:

```bash
# Train & evaluate FM
python main.py --config configs/dgg_fusion.yaml --dataset PIE --gpus 0

# Extract FM train/val/test logits for the Gating Module (GM)
python main.py --config configs/dgg_fusion.yaml --dataset PIE --gpus 0 --extract_mod
```

**2b. Score-Level Gating Module (GM)**
```bash
python main.py --config configs/dgg_decision.yaml --dataset PIE --decision
```

> To run on **JAAD**, replace `--dataset PIE` with `--dataset JAAD` across the commands above.  
> To reproduce the **GE + ME + GM** ablation (Table III), extract ME logits with `--extract_mod` on `configs/gesture_motionbert.yaml` and set `decision.fusion_model_type: 'motionbert'` in `configs/dgg_decision.yaml`.

### Evaluation Only
```bash
python main.py --config configs/dgg_fusion.yaml --dataset PIE --gpus 0 --test_only
```

---

## Comparison Baselines & Fusion Ablations

Additional skeleton encoders and dual-stream fusion strategies are preserved under `configs/baselines/`:

```bash
# Skeleton-based baselines
python main.py --config configs/baselines/hi_trs.yaml --dataset PIE --gpus 0
python main.py --config configs/baselines/sktrans.yaml --dataset PIE --gpus 0
python main.py --config configs/baselines/efficientgcn.yaml --dataset PIE --gpus 0

# Dual-stream fusion ablations (set WORK_SET.gate_type to: weight_one | transformer | gate | weight)
python main.py --config configs/baselines/fusion_ablation.yaml --dataset PIE --gpus 0
```

---

## Citation

If you find this work or code helpful for your research, please cite our paper:

```bibtex
@inproceedings{li2025dgg,
  title     = {Dynamic Gesture-Guided Pedestrian Intention Prediction via Dual-Stream Information Fusion},
  author    = {Li, Yaoning and Zhang, Zhang and Li, Ming-Zhe and Li, Da and Wang, Liang},
  booktitle = {2025 IEEE 28th International Conference on Intelligent Transportation Systems (ITSC)},
  pages     = {3956--3963},
  year      = {2025},
  organization = {IEEE}
}
```

---

## Acknowledgements

This work was supported by the National Key R&D Program of China (2022ZD0117901) and the National Natural Science Foundation of China (Grant No. 62373355, 62236010).

This codebase builds upon and incorporates components from:
- [TrEP](https://github.com/zzmonlyyou/TrEP) (AAAI 2023)
- [MotionBERT](https://github.com/Walter0807/MotionBERT) (ICCV 2023)
- [MMPose](https://github.com/open-mmlab/mmpose)
- [PedestrianActionBenchmark](https://github.com/ykotseruba/PedestrianActionBenchmark)
- [EfficientGCN](https://github.com/yfsong0709/EfficientGCNv1), Hi-TRS, and Transkeleton

## License

This project is released under the [Apache 2.0 License](LICENSE).
