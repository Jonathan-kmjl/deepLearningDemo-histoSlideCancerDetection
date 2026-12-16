"""Official PCam HDF5 Dataset, Stain Augmentation, and Data Leakage verification."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import ProjectConfig


class RandomRotate90:
    """Lossless 90-degree rotation augmentation tailored for histopathology patches."""

    def __call__(self, img: Image.Image) -> Image.Image:
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 0:
            return img
        return img.rotate(90 * k)


def build_transforms(
    input_size: int = 224,
    is_train: bool = True,
    use_stain_aug: bool = True,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Build train/eval transforms with optional H&E stain-simulating color jitter."""
    ops: list = []

    if input_size != 96:
        ops.append(transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC))

    if is_train:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            RandomRotate90(),
        ])
        if use_stain_aug:
            # Simulates inter-lab H&E staining intensity and hue variations
            ops.append(
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.25,
                    hue=0.05,
                )
            )

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


class PCamHDF5Dataset(Dataset):
    """PyTorch Dataset for official PatchCamelyon (PCam) HDF5 files.

    Supports `preload_to_ram=True` for Colab High-RAM runtimes to eliminate disk I/O
    bottlenecks (~7GB uint8 array fits comfortably in 50GB+ High-RAM).
    """

    def __init__(
        self,
        x_path: str | Path,
        y_path: str | Path,
        transform: Optional[transforms.Compose] = None,
        preload_to_ram: bool = False,
        max_samples: Optional[int] = None,
    ) -> None:
        self.x_path = str(x_path)
        self.y_path = str(y_path)
        self.transform = transform
        self.preload_to_ram = preload_to_ram

        with h5py.File(self.x_path, "r") as fx, h5py.File(self.y_path, "r") as fy:
            total = len(fx["x"])
            self.length = min(total, max_samples) if max_samples is not None else total
            if self.preload_to_ram:
                self._x_data = fx["x"][: self.length]
                self._y_data = fy["y"][: self.length].reshape(-1).astype(np.float32)
            else:
                self._x_data = None
                self._y_data = None

        self._fx: Optional[h5py.File] = None
        self._fy: Optional[h5py.File] = None

    def _ensure_open(self) -> None:
        if self._fx is None:
            self._fx = h5py.File(self.x_path, "r")
        if self._fy is None:
            self._fy = h5py.File(self.y_path, "r")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.preload_to_ram:
            img_np = self._x_data[idx]
            label = float(self._y_data[idx])
        else:
            self._ensure_open()
            img_np = self._fx["x"][idx]
            label = float(self._fy["y"][idx].item())

        img = Image.fromarray(img_np)
        if self.transform is not None:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.float32)


def verify_no_slide_leakage(
    train_meta_csv: str | Path,
    valid_meta_csv: str | Path,
    candidate_wsi_ids: list[str],
) -> dict[str, list[str]]:
    """Verify candidate CAMELYON16 WSI IDs do not overlap with PCam train/valid slides.

    PCam metadata CSVs contain a `wsi` column (e.g., `tumor_001`, `normal_001`).
    """
    train_df = pd.read_csv(train_meta_csv)
    valid_df = pd.read_csv(valid_meta_csv)

    col = "wsi" if "wsi" in train_df.columns else train_df.columns[0]
    train_slides = set(train_df[col].astype(str).str.replace(".tif", "", regex=False))
    valid_slides = set(valid_df[col].astype(str).str.replace(".tif", "", regex=False))

    clean_candidates = [s.replace(".tif", "") for s in candidate_wsi_ids]
    leaked_train = [s for s in clean_candidates if s in train_slides]
    leaked_valid = [s for s in clean_candidates if s in valid_slides]
    safe_slides = [s for s in clean_candidates if s not in train_slides and s not in valid_slides]

    return {
        "safe_slides": safe_slides,
        "leaked_in_train": leaked_train,
        "leaked_in_valid": leaked_valid,
        "num_train_slides": [str(len(train_slides))],
        "num_valid_slides": [str(len(valid_slides))],
    }


def get_default_pcam_paths(data_dir: str | Path) -> dict[str, Path]:
    """Standard filenames from the official PCam repository."""
    d = Path(data_dir)
    return {
        "train_x": d / "camelyonpatch_level_2_split_train_x.h5",
        "train_y": d / "camelyonpatch_level_2_split_train_y.h5",
        "valid_x": d / "camelyonpatch_level_2_split_valid_x.h5",
        "valid_y": d / "camelyonpatch_level_2_split_valid_y.h5",
        "test_x": d / "camelyonpatch_level_2_split_test_x.h5",
        "test_y": d / "camelyonpatch_level_2_split_test_y.h5",
        "train_meta": d / "camelyonpatch_level_2_split_train_meta.csv",
        "valid_meta": d / "camelyonpatch_level_2_split_valid_meta.csv",
        "test_meta": d / "camelyonpatch_level_2_split_test_meta.csv",
    }
