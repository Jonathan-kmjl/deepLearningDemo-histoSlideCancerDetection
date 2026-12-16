"""CAMELYON16 WSI 10x-aligned sliding-window heatmap + Ground Truth comparison.

Key engineering safeguards built in:
1. Enforces Data Leakage check against PCam train/valid metadata CSVs.
2. Aligns OpenSlide reading to 10x (~0.97 um/px) matching PCam patch magnification.
3. Applies Otsu tissue mask to skip white background (5-10x speedup).
4. Maps Level-0 CAMELYON16 XML annotations to heatmap coordinates for TP/FP/FN overlay.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import openslide
import torch
from PIL import Image
from tqdm import tqdm

from src.dataset import build_transforms, verify_no_slide_leakage
from src.model import HistoEfficientNetB0


def select_level_for_mpp(slide: openslide.OpenSlide, target_mpp: float = 0.97) -> tuple[int, float]:
    """Select the OpenSlide pyramid level closest to PCam's 10x (~0.97 um/px)."""
    mpp_x_str = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp_x_str is None:
        # Fallback: CAMELYON16 40x slides typically have 10x at level 2 (downsample=4)
        level = min(2, slide.level_count - 1)
        return level, 1.0

    base_mpp = float(mpp_x_str)
    target_downsample = target_mpp / base_mpp
    best_level = slide.get_best_level_for_downsample(target_downsample)
    level_downsample = slide.level_downsamples[best_level]
    scale_factor = target_downsample / level_downsample
    return best_level, float(scale_factor)


def compute_tissue_mask(rgb_thumb: np.ndarray) -> np.ndarray:
    """Compute binary tissue mask via HSV saturation + Otsu thresholding."""
    hsv = cv2.cvtColor(rgb_thumb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return (mask > 0).astype(np.uint8)


def parse_camelyon_xml_mask(
    xml_path: Path,
    slide_w0: int,
    slide_h0: int,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Rasterize CAMELYON16 Level-0 XML tumor polygons onto (out_h, out_w) mask."""
    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    sx = out_w / float(slide_w0)
    sy = out_h / float(slide_h0)

    for ann in root.findall(".//Annotation"):
        part_group = (ann.attrib.get("PartOfGroup") or "").lower()
        # CAMELYON16 uses _0 / _1 / Tumor for tumor regions, _2 for exclusions
        is_exclusion = part_group in {"_2", "exclusion", "normal"}
        coords = []
        for coord in ann.findall(".//Coordinate"):
            x = float(coord.attrib["X"]) * sx
            y = float(coord.attrib["Y"]) * sy
            coords.append([int(round(x)), int(round(y))])
        if len(coords) >= 3:
            poly = np.array([coords], dtype=np.int32)
            cv2.fillPoly(mask, poly, 0 if is_exclusion else 1)
    return mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 10x-aligned WSI sliding window inference + GT comparison")
    parser.add_argument("--wsi-path", type=str, required=True, help="Path to CAMELYON16 .tif WSI")
    parser.add_argument("--xml-path", type=str, default=None, help="Optional CAMELYON16 Ground Truth .xml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained best_model.pth")
    parser.add_argument("--train-meta", type=str, default=None, help="PCam train metadata CSV for leakage check")
    parser.add_argument("--valid-meta", type=str, default=None, help="PCam valid metadata CSV for leakage check")
    parser.add_argument("--allow-leakage-override", action="store_true", help="Proceed even if slide appears in metadata")
    parser.add_argument("--output-dir", type=str, default="outputs/wsi_results")
    parser.add_argument("--stride-10x", type=int, default=48, help="Sliding window stride at 10x (default 48px = 50% overlap)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wsi_path = Path(args.wsi_path)
    slide_id = wsi_path.stem
    out_dir = Path(args.output_dir) / slide_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict Data Leakage Guard
    if args.train_meta and args.valid_meta:
        leak_report = verify_no_slide_leakage(args.train_meta, args.valid_meta, [slide_id])
        print("Leakage Check:", json.dumps(leak_report, indent=2))
        if (leak_report["leaked_in_train"] or leak_report["leaked_in_valid"]) and not args.allow_leakage_override:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED: Slide '{slide_id}' appears in PCam train/valid metadata! "
                "Choose an unseen CAMELYON16 test slide."
            )

    # 2. Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    input_size = int(ckpt.get("input_size", 224))
    model = HistoEfficientNetB0(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    tf = build_transforms(input_size=input_size, is_train=False, use_stain_aug=False)

    # 3. Open WSI & Align to 10x (~0.97 um/px)
    slide = openslide.OpenSlide(str(wsi_path))
    w0, h0 = slide.dimensions
    read_level, scale_to_10x = select_level_for_mpp(slide, target_mpp=0.97)
    level_ds = slide.level_downsamples[read_level]
    eff_ds = level_ds * scale_to_10x  # Level-0 pixels per 10x pixel
    print(f"Slide: {slide_id} ({w0}x{h0}) | read_level={read_level} (ds={level_ds:.2f}) | eff_10x_ds={eff_ds:.2f}")

    # Thumbnail for tissue mask & visualization (max dim ~2048px)
    thumb_scale = max(w0, h0) / 2048.0
    thumb_w, thumb_h = max(1, int(w0 / thumb_scale)), max(1, int(h0 / thumb_scale))
    thumb_rgb = np.array(slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB"))
    thumb_h, thumb_w = thumb_rgb.shape[:2]
    tissue_mask = compute_tissue_mask(thumb_rgb)

    # 4. Build Grid of Tissue Patches at 10x
    patch_10x = 96
    stride_10x = args.stride_10x
    patch_l0 = int(round(patch_10x * eff_ds))
    stride_l0 = int(round(stride_10x * eff_ds))
    read_size = int(round(patch_10x * scale_to_10x))

    grid_cols = max(1, (w0 - patch_l0) // stride_l0 + 1)
    grid_rows = max(1, (h0 - patch_l0) // stride_l0 + 1)

    coords: list[tuple[int, int, int, int]] = []
    for r in range(grid_rows):
        y0 = r * stride_l0
        ty = min(thumb_h - 1, int((y0 + patch_l0 / 2) / h0 * thumb_h))
        for c in range(grid_cols):
            x0 = c * stride_l0
            tx = min(thumb_w - 1, int((x0 + patch_l0 / 2) / w0 * thumb_w))
            if tissue_mask[ty, tx] > 0:
                coords.append((r, c, x0, y0))

    print(f"Grid: {grid_rows}x{grid_cols} | Tissue patches to score: {len(coords)}")

    # 5. Batched GPU Inference
    prob_grid = np.zeros((grid_rows, grid_cols), dtype=np.float32)
    batch_imgs: list[torch.Tensor] = []
    batch_rc: list[tuple[int, int]] = []

    with torch.no_grad():
        for r, c, x0, y0 in tqdm(coords, desc="WSI Sliding Window"):
            region = slide.read_region((x0, y0), read_level, (read_size, read_size)).convert("RGB")
            if read_size != patch_10x:
                region = region.resize((patch_10x, patch_10x), Image.BICUBIC)
            batch_imgs.append(tf(region))
            batch_rc.append((r, c))

            if len(batch_imgs) == args.batch_size:
                x_t = torch.stack(batch_imgs).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    probs = torch.sigmoid(model(x_t)).cpu().numpy()
                for (rr, cc), p in zip(batch_rc, probs):
                    prob_grid[rr, cc] = float(p)
                batch_imgs.clear()
                batch_rc.clear()

        if batch_imgs:
            x_t = torch.stack(batch_imgs).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                probs = torch.sigmoid(model(x_t)).cpu().numpy()
            for (rr, cc), p in zip(batch_rc, probs):
                prob_grid[rr, cc] = float(p)

    # Upsample probability grid to thumbnail size
    prob_map = cv2.resize(prob_grid, (thumb_w, thumb_h), interpolation=cv2.INTER_LINEAR)
    prob_map = prob_map * tissue_mask

    heat_uint8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay_ai = cv2.addWeighted(thumb_rgb, 0.55, heat_rgb, 0.45, 0)

    # 6. Optional Ground Truth Comparison (TP / FP / FN)
    metrics: dict[str, float | int | str] = {
        "slide_id": slide_id,
        "scored_tissue_patches": len(coords),
        "max_prob": float(prob_map.max()),
    }

    gt_mask: Optional[np.ndarray] = None
    if args.xml_path and Path(args.xml_path).exists():
        gt_mask = parse_camelyon_xml_mask(Path(args.xml_path), w0, h0, thumb_w, thumb_h)
        pred_mask = (prob_map >= args.threshold).astype(np.uint8)

        tp = np.logical_and(pred_mask == 1, gt_mask == 1).sum()
        fp = np.logical_and(pred_mask == 1, gt_mask == 0).sum()
        fn = np.logical_and(pred_mask == 0, gt_mask == 1).sum()

        dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        metrics.update({"dice": float(dice), "precision": float(precision), "recall": float(recall)})

        # Color-coded error overlay: Green=TP, Red=FP, Blue=FN
        err_vis = thumb_rgb.copy()
        err_layer = np.zeros_like(thumb_rgb)
        err_layer[np.logical_and(pred_mask == 1, gt_mask == 1)] = [0, 220, 90]   # TP Green
        err_layer[np.logical_and(pred_mask == 1, gt_mask == 0)] = [240, 50, 50]  # FP Red
        err_layer[np.logical_and(pred_mask == 0, gt_mask == 1)] = [50, 120, 255] # FN Blue
        active = (err_layer.sum(axis=-1) > 0)
        err_vis[active] = cv2.addWeighted(thumb_rgb, 0.45, err_layer, 0.55, 0)[active]

        fig, axes = plt.subplots(1, 4, figsize=(22, 6))
        axes[0].imshow(thumb_rgb)
        axes[0].set_title(f"Original WSI ({slide_id})")
        axes[1].imshow(overlay_ai)
        axes[1].set_title("AI Probability Heatmap (10x)")
        axes[2].imshow(gt_mask, cmap="magma")
        axes[2].set_title("Ground Truth Tumor Mask")
        axes[3].imshow(err_vis)
        axes[3].set_title(f"TP(Green) / FP(Red) / FN(Blue)\nDice={dice:.3f} | P={precision:.3f} | R={recall:.3f}")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "wsi_4panel_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(thumb_rgb)
        axes[0].set_title(f"Original WSI ({slide_id})")
        axes[1].imshow(overlay_ai)
        axes[1].set_title("AI Probability Heatmap (10x)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "wsi_2panel_heatmap.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    (out_dir / "wsi_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("WSI Metrics:", json.dumps(metrics, indent=2))
    print(f"Saved WSI visualization to {out_dir}")


if __name__ == "__main__":
    main()
