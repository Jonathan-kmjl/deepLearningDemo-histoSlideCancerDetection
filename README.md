# Histopathologic Cancer Detection + Explainability + WSI Validation

A reproducible, cloud-native deep learning system for **metastatic cancer detection in H&E lymph node histopathology**, combining:
- **Official PCam (PatchCamelyon) 96×96 training** with **EfficientNet-B0** and **Stain Augmentation ablation**
- **Exact ONNX-exportable Grad-CAM** overlaid with the **PCam center 32×32 label region** + histological FP/FN error analysis
- **10×-aligned CAMELYON16 Whole Slide Image (WSI) sliding-window heatmaps** with **Ground Truth XML comparison** and **automated Data Leakage prevention**
- **Ultra-lightweight GCP Cloud Run deployment** (CPU ONNXRuntime, `<500MB` container, scale-to-zero)

---

## Architecture (Low-Friction Full-Cloud Setup)

```text
GitHub Repo ───────────────────────────────────────────┐
                                                       ▼
Colab Pro (L4 + High-RAM) ◄── fast us-central1 ──► GCP Cloud Storage (GCS)
  • EfficientNet-B0 Training (AMP)                   • PCam HDF5 + metadata CSV
  • Stain Augmentation Ablation                      • 1-2 unseen CAMELYON16 WSIs
  • Grad-CAM + FP/FN Error Gallery                   • model.onnx + WSI 4-panel PNGs
  • 10x WSI Heatmap + GT Comparison                          │
                                                             ▼
                                                GCP Cloud Run (CPU, min=0)
                                                  • Live Patch Inference + Grad-CAM
                                                  • WSI vs Ground Truth Showcase
```

---

## Key Engineering Safeguards

1. **Zero Data Leakage (`src/dataset.py`, `src/wsi_heatmap.py`)**
   - Uses **official PCam HDF5 + slide metadata CSVs** (not Kaggle's anonymized subset).
   - `wsi_heatmap.py` automatically checks candidate CAMELYON16 slide IDs against `train_meta.csv` and `valid_meta.csv` and blocks execution if any overlap exists.
2. **10× Magnification / MPP Alignment (`src/wsi_heatmap.py`)**
   - PCam patches are sampled at **10× (~0.97 µm/px)**, not 40× (Level 0). `select_level_for_mpp()` dynamically aligns `OpenSlide` reads to ~0.97 µm/px before sliding-window inference, while mapping Level-0 XML tumor annotations accurately to heatmap coordinates.
3. **Exact Zero-Backprop Grad-CAM in ONNX (`src/model.py`)**
   - For EfficientNet-B0's `GlobalAvgPool -> Linear(1280, 1)` head, exact Grad-CAM equals $\mathrm{ReLU}(\sum_c w_c F_c)$. Exporting this inside the ONNX graph allows **Cloud Run CPU** to return both cancer probability and exact Grad-CAM in `<50 ms` without shipping PyTorch.
4. **Scientific Clarity on Center 32×32 vs. Grad-CAM (`src/gradcam_eval.py`)**
   - Full patches (resized 96→224 for 7×7 feature resolution) are fed to the model; the white center 32×32 box is overlaid purely as a ground-truth label reference. Grad-CAM is presented as model attention, not pixel-level tumor segmentation.

---

## Project Structure

```text
├── app/
│   ├── main.py                # FastAPI ONNX CPU inference + Grad-CAM + WSI gallery API
│   ├── requirements.txt       # Slim CPU-only runtime dependencies
│   ├── models/                # Place exported model.onnx here before deploy
│   └── static/
│       ├── index.html         # Interactive single-page web UI
│       └── wsi_results/       # Place precomputed wsi_4panel_comparison.png here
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
├── Dockerfile                 # Slim python:3.11-slim Cloud Run container
├── .dockerignore
└── requirements-train.txt     # Colab / local GPU training dependencies
```

---

## Quickstart

### 1. Run Training, Grad-CAM & WSI Heatmap on Colab Pro
1. Upload this repo to GitHub (or open `notebooks/colab_end_to_end.ipynb` in Colab Pro with **L4 + High-RAM**).
2. Upload official PCam HDF5 + metadata CSVs once to `gs://trail-40623-histo-cancer-mvp/data/pcam/`.
3. Execute cells 1–8 in `notebooks/colab_end_to_end.ipynb`. The final cell calls `runtime.unassign()` automatically to protect your Compute Units.

### 2. Deploy Live Web Demo to GCP Cloud Run (`trail-40623`)
```powershell
# Pull model.onnx & WSI 4-panel images from GCS and deploy via Cloud Build (no local Docker needed)
.\scripts\deploy_cloud_run.ps1 -SyncFromGcs
```

### 3. Cost Guardrails
- **GCS Region:** `us-central1` (same region as Colab, fast transfer, 5GB Always Free tier).
- **Cloud Run:** `--min-instances 0 --max-instances 2 --cpu 1 --memory 1Gi`.
- **Billing Alert:** Set a US\$5 / US\$10 budget alert in GCP project `trail-40623`.
