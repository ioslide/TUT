<div align="center">

<img src="assets/TUT_logo.png" width="320" alt="TUT: Taylor Utility-guided Test-Time Adaptation">

<br>

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-EE4C2C?logo=pytorch&logoColor=white)

 [Preparation](#-preparation) | [Run](#-run-tut-experiments) | [Baselines](#-included-baselines)

</div>

---

## ⚙️ Prerequisites

1. **Create a Conda environment:**

```bash
conda create -n tut python=3.8.1
conda activate tut
conda install -y ipython pip
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

A CUDA-capable device is recommended for full ImageNet-C evaluation.

---

## 🛠️ Preparation

### 💾 Dataset

Download [ImageNet-C](https://github.com/hendrycks/robustness) from the
[Hendrycks robustness benchmark on Zenodo](https://zenodo.org/record/2235448)
and place it under `DATA_DIR/ImageNet-C`.

Each corruption/severity directory can contain cached tensors:

```text
DATA_DIR/
`-- ImageNet-C/
    `-- <corruption>/
        `-- <severity>/
            |-- data.pt
            `-- label.pt
```

Raw images arranged as torchvision `ImageFolder` class directories are also
supported:

```text
DATA_DIR/ImageNet-C/<corruption>/<severity>/<class_name>/<image>
```

The default protocol uses severity `5`, 15 corruption types, and at most 5,000
examples per corruption.

TUT runs completely **source-free**: each adaptable normalization channel
initializes its activation reference $\mu_0^g$ from its pretrained affine bias
$\beta_0^g$, requiring no clean source dataset at test time.

### 🧠 Model

Experiments use the pretrained ImageNet ResNet-50 provided by
[torchvision](https://pytorch.org/vision/stable/models.html). PyTorch downloads
the weights automatically on first use.

---

## ▶️ Run TUT Experiments

Run TUT on ImageNet-C with the first corruption order:

```bash
python L-CS.py \
  -acfg configs/adapter/imagenet/TUT.yaml \
  -dcfg configs/dataset/imagenet.yaml \
  -ocfg configs/order/imagenet/0.yaml \
  -mcfg configs/models/resnet50.yaml \
  DATA_DIR /path/to/datasets \
  SEED 0 \
  TEST.ROUNDS 15 \
  TEST.BATCH_SIZE 64
```

### Batch Script

`run.sh` evaluates TUT on corruption order `0` for 15 rounds by default:

```bash
DATA_DIR=/path/to/datasets PYTHON_BIN=python ./run.sh
```

Run TUT and all included baselines over the four corruption orders:

```bash
METHODS="TUT Tent CoTTA RoTTA SAR DeYO TRIBE" \
ORDERS="0" \
ROUNDS=15 \
BATCH_SIZE=64 \
DATA_DIR=/path/to/datasets \
./run.sh
```

### Runtime Options

The batch script accepts the following environment variables:

| Variable | Default | Description |
|:--|:--|:--|
| `PYTHON_BIN` | `python` | Python executable |
| `CUDA_VISIBLE_DEVICES` | `0` | Visible CUDA device IDs |
| `METHODS` | `TUT` | Space-separated method names |
| `ORDERS` | `0` | Space-separated corruption-order IDs (`0`-`3`) |
| `ROUNDS` | `15` | Number of passes over the corruption stream |
| `BATCH_SIZE` | `64` | Evaluation batch size |
| `NUM_WORKERS` | `4` | Data-loader worker count |
| `NUM_EX` | `5000` | Maximum examples per corruption |
| `DATA_DIR` | `./data` | Parent directory of `ImageNet-C` |
| `SEED` | `0` | Random seed and result identifier |

---

## 📁 Repository Layout

```text
configs/adapter/imagenet/   # TUT and baseline hyperparameters
configs/dataset/            # ImageNet-C protocol
configs/models/             # ResNet-50 configuration
configs/order/imagenet/     # Four corruption orders
core/model/                 # Model construction and utilities
methods/TUT/                # TUT implementation
methods/                    # Baseline implementations
tests/                      # Public API and setup smoke tests
L-CS.py                     # Long-horizon evaluation entrypoint
run.sh                      # Batch experiment launcher
```

---

## 📊 Results

Each run writes a summary CSV and a detailed per-round, per-corruption CSV:

```text
results/
|-- TUT_order0_seed0_rounds15.csv
`-- detail/
    `-- TUT_order0_seed0_rounds15.csv
```

Runtime logs are written to `log/<method>.log`. The summary records average
accuracy for every round and across all rounds; the detailed file records every
corruption in every round.

---

## 🏆 Included Baselines

This repository includes six test-time adaptation baselines. Paper or official
project links are provided for reference:

- [**Tent**](https://openreview.net/forum?id=uXl3bZLkr3c): Fully Test-Time Adaptation by Entropy Minimization.
- [**CoTTA**](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html): Continual Test-Time Domain Adaptation.
- [**RoTTA**](https://openaccess.thecvf.com/content/CVPR2023/html/Yuan_Robust_Test-Time_Adaptation_in_Dynamic_Scenarios_CVPR_2023_paper.html): Robust Test-Time Adaptation in Dynamic Scenarios.
- [**SAR**](https://openreview.net/forum?id=g2YraF75Tj): Towards Stable Test-Time Adaptation in Dynamic Wild World.
- [**DeYO**](https://openreview.net/forum?id=9w3iw8wDuE): Entropy is not Enough for Test-Time Adaptation.
- [**TRIBE**](https://arxiv.org/abs/2309.14949): Tri-net Self-Training with Balanced Normalization.

Their implementations and experiment configurations are available under
[`methods/`](methods/) and [`configs/adapter/imagenet/`](configs/adapter/imagenet/).

---

## ✅ Verification

Run the repository checks from the project root:

```bash
python -m pip install pytest ruff
python -m pytest -q
python -m ruff check .
bash -n run.sh
```

---

## 🙏 Acknowledgements

This project builds upon open-source test-time adaptation and robustness
research, including the baseline methods listed above. We thank their authors and contributors.
