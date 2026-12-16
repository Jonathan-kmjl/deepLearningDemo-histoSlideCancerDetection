"""EfficientNet-B0 classifier with mathematically exact ONNX-exportable Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class HistoEfficientNetB0(nn.Module):
    """EfficientNet-B0 binary cancer classifier.

    Because the head is GlobalAvgPool -> Linear(1280, 1), the exact Grad-CAM map
    for the positive class equals ReLU(sum_c w_c * F_c), allowing zero-backprop
    Grad-CAM computation directly inside ONNXRuntime on Cloud Run CPU.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_features = backbone.classifier[1].in_features
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.avgpool(feat).flatten(1)
        logit = self.fc(self.dropout(pooled)).squeeze(-1)
        return logit

    def forward_with_cam(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (probability, normalized_cam) in a single forward pass.

        Returns:
            prob: shape (B,), sigmoid cancer probability in [0, 1].
            cam: shape (B, H', W'), exact Grad-CAM normalized to [0, 1].
        """
        feat = self.features(x)  # (B, 1280, H', W')
        pooled = self.avgpool(feat).flatten(1)
        logit = self.fc(pooled).squeeze(-1)
        prob = torch.sigmoid(logit)

        # Exact Grad-CAM for GAP + Linear head: ReLU(sum_c w_c * feat_c)
        weights = self.fc.weight.view(1, -1, 1, 1)  # (1, 1280, 1, 1)
        cam = F.relu((feat * weights).sum(dim=1))  # (B, H', W')

        # Min-max normalize each CAM map safely to [0, 1]
        b = cam.shape[0]
        cam_flat = cam.view(b, -1)
        cam_max = cam_flat.max(dim=1, keepdim=True).values.view(b, 1, 1)
        cam = cam / (cam_max + 1e-6)
        return prob, cam


class _ONNXExportWrapper(nn.Module):
    """Wraps HistoEfficientNetB0.forward_with_cam for clean ONNX export."""

    def __init__(self, model: HistoEfficientNetB0) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_with_cam(x)


def export_model_to_onnx(
    model: HistoEfficientNetB0,
    onnx_path: str | Path,
    input_size: int = 224,
) -> Path:
    """Export model to ONNX outputting both `prob` and `cam` for Cloud Run CPU."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    wrapper = _ONNXExportWrapper(model_cpu).eval()
    dummy_input = torch.randn(1, 3, input_size, input_size)

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["image"],
        output_names=["prob", "cam"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "prob": {0: "batch_size"},
            "cam": {0: "batch_size"},
        },
    )
    return onnx_path
