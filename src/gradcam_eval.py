"""Test-set evaluation, Grad-CAM with center 32x32 reference box, and FP/FN error gallery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import PCamHDF5Dataset, build_transforms, get_default_pcam_paths
from src.model import HistoEfficientNetB0


def overlay_cam_with_center_box(
    rgb_img: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.45,
    draw_center_box: bool = True,
) -> np.ndarray:
    """Overlay Grad-CAM heatmap on an RGB image and draw the PCam center 32x32 label region."""
    h, w = rgb_img.shape[:2]
    cam_resized = cv2.resize(cam_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(rgb_img, 1.0 - alpha, heat_rgb, alpha, 0)

    if draw_center_box:
        # Center 32x32 out of 96x96 = middle 1/3 of width and height
        x1, x2 = w // 3, (2 * w) // 3
        y1, y2 = h // 3, (2 * h) // 3
        cv2.rectangle(blended, (x1, y1), (x2, y2), (255, 255, 255), thickness=2)
    return blended


def save_error_gallery(
    title: str,
    indices: list[int],
    probs: np.ndarray,
    labels: np.ndarray,
    raw_x: np.ndarray,
    model: HistoEfficientNetB0,
    transform,
    device: torch.device,
    out_path: Path,
) -> None:
    """Save a 2-row visual grid (Original + Grad-CAM w/ 32x32 box) for error analysis."""
    n = len(indices)
    if n == 0:
        return

    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4))
    if n == 1:
        axes = np.expand_dims(axes, axis=1)

    model.eval()
    for col, idx in enumerate(indices):
        raw_patch = raw_x[idx]  # (96, 96, 3) uint8
        display_img = cv2.resize(raw_patch, (224, 224), interpolation=cv2.INTER_CUBIC)
        tensor = transform(Image.fromarray(raw_patch)).unsqueeze(0).to(device)

        with torch.no_grad():
            _, cam = model.forward_with_cam(tensor)
        cam_np = cam[0].cpu().numpy()
        overlay = overlay_cam_with_center_box(display_img, cam_np, draw_center_box=True)

        axes[0, col].imshow(display_img)
        axes[0, col].set_title(f"#{idx}\nGT={int(labels[idx])} | P={probs[idx]:.3f}", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(overlay)
        axes[1, col].set_title("Grad-CAM + 32x32 box", fontsize=8)
        axes[1, col].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate on PCam test set & generate Grad-CAM error galleries")
    parser.add_argument("--data-dir", type=str, default="data/pcam")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/eval_test")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8, help="Number of top FP and FN cases to visualize")
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = get_default_pcam_paths(args.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    input_size = int(ckpt.get("input_size", 224))

    model = HistoEfficientNetB0(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    val_tf = build_transforms(input_size=input_size, is_train=False, use_stain_aug=False)
    test_ds = PCamHDF5Dataset(paths["test_x"], paths["test_y"], transform=val_tf, max_samples=args.max_samples)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Test Inference"):
            images = images.to(device, non_blocking=True)
            probs = torch.sigmoid(model(images)).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels).astype(int)
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "num_samples": int(len(labels)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "f1": float(f1_score(labels, preds)),
        "accuracy": float(accuracy_score(labels, preds)),
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Test Metrics:", json.dumps(metrics, indent=2))

    # Identify top-confidence False Positives and False Negatives
    fp_idx = np.where((labels == 0) & (preds == 1))[0]
    fn_idx = np.where((labels == 1) & (preds == 0))[0]
    tp_idx = np.where((labels == 1) & (preds == 1))[0]

    top_fp = fp_idx[np.argsort(-probs[fp_idx])[: args.top_k]].tolist()
    top_fn = fn_idx[np.argsort(probs[fn_idx])[: args.top_k]].tolist()
    top_tp = tp_idx[np.argsort(-probs[tp_idx])[: args.top_k]].tolist()

    records = []
    for kind, idxs in [("FP", top_fp), ("FN", top_fn), ("TP", top_tp)]:
        for i in idxs:
            records.append({"error_type": kind, "patch_index": i, "gt_label": int(labels[i]), "pred_prob": float(probs[i])})
    pd.DataFrame(records).to_csv(out_dir / "error_analysis.csv", index=False)

    with h5py.File(paths["test_x"], "r") as fx:
        raw_x = fx["x"]
        save_error_gallery(
            "Top False Positives (GT=Normal, Predicted Cancer)",
            top_fp, probs, labels, raw_x, model, val_tf, device, out_dir / "gallery_false_positives.png",
        )
        save_error_gallery(
            "Top False Negatives (GT=Cancer, Predicted Normal)",
            top_fn, probs, labels, raw_x, model, val_tf, device, out_dir / "gallery_false_negatives.png",
        )
        save_error_gallery(
            "High-Confidence True Positives (Grad-CAM vs Center 32x32 Label Box)",
            top_tp, probs, labels, raw_x, model, val_tf, device, out_dir / "gallery_true_positives.png",
        )
    print(f"Saved Grad-CAM error galleries and CSV to {out_dir}")


if __name__ == "__main__":
    main()
