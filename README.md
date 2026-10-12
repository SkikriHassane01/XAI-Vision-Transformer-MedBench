<div align="center">

# XAI-Vision-Transformer-MedBench

**Benchmarking Vision Transformers (ViT / Swin) vs. CNNs for Medical Imaging with Explainability, Uncertainty Calibration, and ONNX/FastAPI Deployment**

[![CI](https://github.com/SkikriHassane01/XAI-Vision-Transformer-MedBench/actions/workflows/ci.yml/badge.svg)](https://github.com/SkikriHassane01/XAI-Vision-Transformer-MedBench/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

`XAI-Vision-Transformer-MedBench` provides a modular, reproducible benchmarking harness for comparing convolutional baselines (`resnet50`, `convnext_tiny`) against Vision Transformers (`vit_small_patch16_224`, `swin_tiny_patch4_window7_224`) on medical image classification tasks—evaluating **not just accuracy**, but also:

- **Explainability (XAI):** Grad-CAM (CNN feature hooks), Captum Integrated Gradients, and Vision Transformer Attention Rollout.
- **Uncertainty Calibration:** Expected Calibration Error (ECE), Maximum Calibration Error (MCE), reliability diagram binning, Brier score, and post-hoc **temperature scaling**.
- **Out-of-Distribution (OOD) Readiness:** Shannon predictive entropy and Maximum Softmax Probability (MSP) scoring.
- **Production Serving:** ONNX export helper and a containerized **FastAPI** + **ONNX Runtime** inference service.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A[Medical Image Dataset<br/>ImageFolder train/val] --> B[Backbone Factory<br/>timm: ResNet50 / ConvNeXt / ViT / Swin]
    B --> C[Benchmark Training<br/>src/training/benchmark.py]
    C --> D[Calibration & Metrics<br/>ECE / Brier / AUROC / Temp Scaling]
    C --> E[XAI Attribution<br/>Grad-CAM / IG / Attention Rollout]
    C --> F[ONNX Export<br/>export_to_onnx]
    F --> G[FastAPI + ONNX Runtime<br/>/health /predict /explain]
```

---

## Project Structure

```text
XAI-Vision-Transformer-MedBench/
├── .github/workflows/ci.yml      # GitHub Actions CI (compile + pytest + dry-run)
├── scripts/run.sh                # 1-command runner (api | benchmark | test)
├── src/
│   ├── models/factory.py         # Unified timm backbone factory & ONNX export
│   ├── xai/explain.py            # Grad-CAM, Integrated Gradients, Attention Rollout
│   ├── calibration/temperature.py# ECE, reliability diagram bins, TemperatureScaler
│   ├── evaluation/metrics.py     # AUROC, macro-F1, Brier score, OOD entropy
│   ├── training/benchmark.py     # Reproducible CNN vs ViT/Swin benchmark CLI
│   └── api/main.py               # FastAPI + ONNX Runtime inference API
├── tests/
│   ├── test_calibration_metrics.py
│   └── test_xai.py
├── Dockerfile
└── requirements.txt
```

---

## Benchmark Matrix

> **Honest reporting policy:** No fabricated metrics are committed to this repository. Run `src/training/benchmark.py` on your target dataset (e.g., MedMNIST, CheXpert, or local `ImageFolder`) to populate the table below.

| Backbone | Family | AUROC | Macro-F1 | ECE (Raw) | ECE (Cal.) | Brier (Cal.) | Optimal T |
|---|---|---:|---:|---:|---:|---:|---:|
| `resnet50` | CNN | _Run `src/training/benchmark.py` to populate_ | — | — | — | — | — |
| `convnext_tiny` | CNN | _Run `src/training/benchmark.py` to populate_ | — | — | — | — | — |
| `vit_small_patch16_224` | Transformer | _Run `src/training/benchmark.py` to populate_ | — | — | — | — | — |
| `swin_tiny_patch4_window7_224` | Transformer | _Run `src/training/benchmark.py` to populate_ | — | — | — | — | — |

---

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/SkikriHassane01/XAI-Vision-Transformer-MedBench.git
cd XAI-Vision-Transformer-MedBench
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit Tests & Pipeline Smoke Check

```bash
python3 -m unittest discover -s tests -v
python3 -m src.training.benchmark --dry-run --output-json outputs/smoke.json --output-md outputs/smoke.md
```

### 3. Benchmark on a Real Medical Imaging Dataset

Expected folder layout:

```text
data/my_dataset/
├── train/<class_name>/*.png
└── val/<class_name>/*.png
```

```bash
./scripts/run.sh benchmark \
  --dataset-dir data/my_dataset \
  --backbones resnet50 convnext_tiny vit_small_patch16_224 swin_tiny_patch4_window7_224 \
  --epochs 15 \
  --output-json outputs/benchmark_results.json \
  --output-md outputs/benchmark_summary.md
```

### 4. Serve via FastAPI + ONNX Runtime (or Docker)

```bash
MODEL_ONNX_PATH=artifacts/model.onnx CALIBRATION_TEMPERATURE=1.42 ./scripts/run.sh api
```

Endpoints:
- `GET /health` — service status, model load state, calibration temperature
- `GET /backbones` — supported CNN and Vision Transformer identifiers
- `POST /predict` — calibrated class probabilities, confidence, and OOD entropy
- `POST /explain?method=grad_cam` — attribution metadata hook (`grad_cam`, `integrated_gradients`, `attention_rollout`)

```bash
docker build -t xai-medbench .
docker run -p 8000:8000 -e MODEL_ONNX_PATH=/models/model.onnx -v ./artifacts:/models xai-medbench
```

---

## Author

- **Hassane Skikri**
- GitHub: [@SkikriHassane01](https://github.com/SkikriHassane01)
- LinkedIn: [hassane-skikri](https://www.linkedin.com/in/hassane-skikri)

## License

Released under the [MIT License](LICENSE).
