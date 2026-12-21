# Histopathologic Cancer Detection & Explainability (PCam · EfficientNet-B0 · ONNX Grad-CAM)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloud%20Run-2563eb?style=flat-square&logo=googlecloud)](https://histo-cancer-detection-452688031786.us-central1.run.app)
[![Test ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9664-10b981?style=flat-square)](#benchmark-results)
[![PR-AUC](https://img.shields.io/badge/Test%20PR--AUC-0.9714-10b981?style=flat-square)](#benchmark-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](#license)

A reproducible, cloud-native deep learning system for **metastatic cancer detection in H&E lymph node histopathology**, engineered with **exact zero-backprop Grad-CAM inside ONNX**, histological error analysis, and a lightweight CPU deployment on **Google Cloud Run**.

> **Live Demo:** https://histo-cancer-detection-452688031786.us-central1.run.app  
> **Portfolio Technical Report:** [EN](https://jonathan-kmjl.github.io/personalGithubPage/projects/histo-cancer-detection.html) · [繁體中文](https://jonathan-kmjl.github.io/personalGithubPage/projects/histo-cancer-detection-zh.html)  
> *Disclaimer: Portfolio demonstration and research artifact only — not a medical device or clinical diagnostic tool.*

---

## Benchmark Results

Trained on the official **PatchCamelyon (PCam)** benchmark (**262,144 train / 32,768 val / 32,768 test**, 96×96 H&E patches extracted at 10× magnification, ~0.97 µm/px) using **EfficientNet-B0** (resized 96→224, ImageNet normalization, AMP `fp16`, Stain Augmentation via HSV/color jitter, AdamW + CosineAnnealingLR). Best checkpoint selected at **Epoch 4** (`val_roc_auc = 0.9642`, `val_f1 = 0.8981`).

| Split | Samples | ROC-AUC | PR-AUC | F1 (@ 0.5) | Accuracy (@ 0.5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Validation (Best Epoch 4) | 32,768 | 0.9642 | — | 0.8981 | — |
| **Test (Independent Holdout)** | **32,768** | **0.9664** | **0.9714** | **0.8695** | **88.28%** |

*The test ROC-AUC (0.9664) slightly exceeds validation (0.9642), indicating strong cross-slide generalization without overfitting or data leakage.*

---

## Key Finding: Grad-CAM & Histological Error Analysis

All Grad-CAM overlays plot model attention across the **full 96×96 patch** (resized to 224×224 for a 7×7 spatial map) with the **PCam center 32×32 label-definition box** overlaid in white for reference.

### 1. High-Confidence True Positives (Model Learns Real Morphology)
Across true positives, Grad-CAM accurately highlights pleomorphic tumor nests with enlarged, atypical nuclei while ignoring adjacent normal stroma.

![High-Confidence True Positives](app/static/wsi_results/gallery_true_positives.png)

### 2. Top False Positives — Architectural Insight (GAP vs. Center-Box Label Rule)
Almost all top-confidence false positives (`P = 0.999–1.000`, `GT = 0`) show peak Grad-CAM activation **outside** the white center 32×32 label box — often on real peripheral tumor cells while the center contains only normal lymphocytes or blank adipose space.

- **Root Cause:** EfficientNet-B0's **Global Average Pooling (GAP)** weights all spatial locations equally, whereas PCam assigns a positive label only if tumor tissue appears inside the **center 32×32 pixels**.
- **Takeaway:** Many "false positives" are actually accurate cancer detections displaced from the center label window — a textbook example of why **explainability matters beyond aggregate AUC**.

![Top False Positives](app/static/wsi_results/gallery_false_positives.png)

### 3. Top False Negatives (Label Noise & Subtle Micrometastases)
Several top false negatives are boundary/artifact patches dominated by red blood cells/hemorrhage or empty adipose space (`#11281`, `#23441`, `#21967`), reflecting coarse polygon boundary noise in CAMELYON16 annotations; others (`#16782`, `#23349`) represent subtle tumor cells embedded in dense lymphoid tissue.

![Top False Negatives](app/static/wsi_results/gallery_false_negatives.png)

---

## Architecture & Engineering Safeguards

```text
GitHub Repo ───────────────────────────────────────────┐
                                                       ▼
Colab Pro (L4 + High-RAM) ◄── us-central1 ──► GCP Cloud Storage (GCS)
  • EfficientNet-B0 Training (AMP)              • Official PCam HDF5 (8.5 GB)
  • Stain Augmentation + Cosine LR              • best_model.pth + model.onnx
  • Test Grad-CAM & Error Galleries             • Test metrics & error CSV
  • Optional 10x WSI Heatmap (src/wsi_heatmap.py)      │
                                                       ▼
                                          GCP Cloud Run (CPU, min=0, max=2)
                                            • FastAPI + ONNXRuntime (<500 MB)
                                            • Exact Grad-CAM in single forward pass
                                            • Live Patch Inference + Galleries
```

1. **Exact Zero-Backprop Grad-CAM inside ONNX (`src/model.py`)**
   - Because the classification head is `GlobalAvgPool → Linear(1280, 1)`, exact positive-class Grad-CAM equals $\mathrm{ReLU}(\sum_c w_c F_c)$. Exporting `forward_with_cam()` directly into the ONNX graph allows **Cloud Run CPU** to return both cancer probability and the 7×7 Grad-CAM map in a single forward pass without PyTorch or autograd.
2. **Low-Memory Official PCam Pipeline (`src/dataset.py`, `notebooks/colab_end_to_end.ipynb`)**
   - Uses official PCam HDF5 splits (not Kaggle's anonymized subset), includes `verify_no_slide_leakage()` against `wsi` metadata CSVs, and supports `--preload-ram` for zero-I/O training on High-RAM runtimes.
3. **10× Magnification / MPP Alignment for WSI Inference (`src/wsi_heatmap.py`)**
   - Dynamically aligns `OpenSlide` pyramid reads to **~0.97 µm/px (10×)** matching PCam patch scale, applies Otsu tissue masking, and maps Level-0 CAMELYON16 XML annotations to heatmap coordinates for TP/FP/FN comparison.
4. **Scale-to-Zero Cost Control (`Dockerfile`, `scripts/deploy_cloud_run.ps1`)**
   - Slim `python:3.11-slim` + `onnxruntime` CPU container deployed with `--min-instances 0 --max-instances 2 --cpu 1 --memory 1Gi`.

---

## Project Structure

```text
├── app/
│   ├── main.py                # FastAPI ONNX CPU inference + Grad-CAM + gallery API
│   ├── requirements.txt       # Slim CPU-only runtime dependencies
│   ├── models/                # Exported model.onnx + model.onnx.data (~16.5 MB)
│   └── static/
│       ├── index.html         # Single-page live inference & evaluation UI
│       └── wsi_results/       # Precomputed Grad-CAM TP/FP/FN galleries
├── notebooks/
│   └── colab_end_to_end.ipynb # Full Colab Pro + GCS training, eval & WSI pipeline
├── scripts/
│   └── deploy_cloud_run.ps1   # One-click Cloud Run deploy (project: trail-40623)
├── src/
│   ├── config.py              # Centralized hyperparameters & GCP defaults
│   ├── dataset.py             # Official PCam HDF5 Dataset, Stain Aug & leakage checker
│   ├── model.py               # HistoEfficientNetB0 + ONNX (prob + exact Grad-CAM) export
│   ├── train.py               # AMP training loop, metrics logging & ONNX export
│   ├── gradcam_eval.py        # Test evaluation + Top FP/FN Grad-CAM galleries
│   └── wsi_heatmap.py         # 10x WSI sliding-window heatmap + XML GT comparison
├── Dockerfile                 # Slim Cloud Run container
├── .dockerignore
└── requirements-train.txt     # Colab / local GPU training dependencies
```

---

## Quickstart

### Run Live Demo Locally
```bash
pip install -r app/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080
```
Open `http://localhost:8080` and upload any 96×96 (or larger) H&E patch image.

### Retrain on Colab Pro / GPU
```bash
pip install -r requirements-train.txt
PYTHONPATH=. python src/train.py \
  --data-dir data/pcam \
  --output-dir outputs/run_stain_aug \
  --epochs 10 --batch-size 256 --input-size 224 \
  --preload-ram --export-onnx

PYTHONPATH=. python src/gradcam_eval.py \
  --data-dir data/pcam \
  --checkpoint outputs/run_stain_aug/best_model.pth \
  --output-dir outputs/eval_test --top-k 8
```

### Deploy to Google Cloud Run
```powershell
.\scripts\deploy_cloud_run.ps1 -SyncFromGcs
```

---

## Next Improvements
- **Threshold Tuning & 4-Way Rotation TTA** (training-free boost to F1 / Accuracy and probability calibration).
- **Center-Weighted Pooling** or cropped 64×64 input to directly address GAP peripheral-tumor false positives.
- **No-Stain-Augmentation Baseline Ablation** & **1–2 unseen CAMELYON16 WSI 4-panel overlays** (`src/wsi_heatmap.py`).

## License
MIT License — Copyright (c) 2026 Kwok Ming Jonathan Lee
