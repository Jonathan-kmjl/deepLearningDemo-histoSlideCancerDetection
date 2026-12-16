"""Centralized configuration for training, evaluation, WSI inference, and GCP."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectConfig:
    # GCP / Cloud defaults
    gcp_project_id: str = "trail-40623"
    gcp_region: str = "us-central1"
    gcs_bucket: str = "trail-40623-histo-cancer-mvp"

    # Data & preprocessing
    raw_patch_size: int = 96
    center_label_size: int = 32
    input_size: int = 224  # Resize 96->224 for ImageNet scale & 7x7 Grad-CAM map
    pcam_target_mpp: float = 0.97  # PCam patches are extracted at 10x (~0.97 um/px)

    # ImageNet normalization
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Training defaults
    model_name: str = "efficientnet_b0"
    epochs: int = 10
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 42
    use_stain_aug: bool = True

    # Paths
    data_dir: Path = Path("data/pcam")
    output_dir: Path = Path("outputs")
