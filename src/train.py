"""Training script for PCam + EfficientNet-B0 with AMP, ablation logging, and ONNX export."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import PCamHDF5Dataset, build_transforms, get_default_pcam_paths
from src.model import HistoEfficientNetB0, export_model_to_onnx


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += float(loss.item()) * images.size(0)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels).astype(int)
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "loss": total_loss / max(len(y_true), 1),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on official PCam HDF5")
    parser.add_argument("--data-dir", type=str, default="data/pcam")
    parser.add_argument("--output-dir", type=str, default="outputs/run_stain_aug")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-stain-aug", action="store_true", help="Disable stain jitter for baseline ablation")
    parser.add_argument("--preload-ram", action="store_true", help="Preload HDF5 to RAM (recommended on Colab High-RAM)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional subset size for quick smoke tests")
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--export-onnx", action="store_true", help="Export best model to ONNX after training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = get_default_pcam_paths(args.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_stain_aug = not args.no_stain_aug
    print(f"Device: {device} | AMP: {use_amp} | StainAug: {use_stain_aug} | PreloadRAM: {args.preload_ram}")

    train_tf = build_transforms(input_size=args.input_size, is_train=True, use_stain_aug=use_stain_aug)
    val_tf = build_transforms(input_size=args.input_size, is_train=False, use_stain_aug=False)

    train_ds = PCamHDF5Dataset(
        paths["train_x"],
        paths["train_y"],
        transform=train_tf,
        preload_to_ram=args.preload_ram,
        max_samples=args.max_train_samples,
    )
    val_ds = PCamHDF5Dataset(
        paths["valid_x"],
        paths["valid_y"],
        transform=val_tf,
        preload_to_ram=args.preload_ram,
        max_samples=args.max_val_samples,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = HistoEfficientNetB0(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_auc = -1.0
    history: list[dict] = []
    best_ckpt_path = output_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{running_loss / seen:.4f}")

        scheduler.step()
        val_metrics = evaluate(model, val_loader, criterion, device, use_amp)
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "val_loss": val_metrics["loss"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_accuracy": val_metrics["accuracy"],
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(record)
        print(
            f"[Epoch {epoch}] train_loss={record['train_loss']:.4f} | "
            f"val_auc={record['val_roc_auc']:.4f} | val_f1={record['val_f1']:.4f} | {elapsed:.1f}s"
        )

        if val_metrics["roc_auc"] > best_auc:
            best_auc = val_metrics["roc_auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": args.input_size,
                    "use_stain_aug": use_stain_aug,
                    "val_metrics": val_metrics,
                    "epoch": epoch,
                },
                best_ckpt_path,
            )

    summary = {
        "config": vars(args),
        "best_val_roc_auc": best_auc,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Best Val ROC-AUC: {best_auc:.4f}. Saved to {best_ckpt_path}")

    if args.export_onnx:
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        onnx_path = export_model_to_onnx(model, output_dir / "model.onnx", input_size=args.input_size)
        print(f"Exported ONNX model (prob + exact Grad-CAM) to {onnx_path}")


if __name__ == "__main__":
    main()
