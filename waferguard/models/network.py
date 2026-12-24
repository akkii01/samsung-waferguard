"""WaferNetHybrid: Residual CNN + SpatialAttention + 3 Heads (PRD Sec 3.1 & 5.2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from waferguard.models.blocks import ResidualBlock, SpatialAttention


class WaferNetHybrid(nn.Module):
    """Multi-head wafer vision network:
    - Head A: 7-class defect classifier (Focal Loss)
    - Head B: ConvTranspose2d decoder -> [B, 2, 64, 64] for masked novelty MSE
    - Head C: Fusion(z [256], sensor_summary [48]) -> yield-loss severity (%)
    """

    def __init__(self, num_classes: int = 7, sensor_dim: int = 48) -> None:
        super().__init__()
        # Stem: 64 -> 64, 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Encoder: 64 -> 32 -> 16 -> 16 (attn) -> 8
        self.block1 = ResidualBlock(32, 64, stride=2)
        self.block2 = ResidualBlock(64, 128, stride=2)
        self.spatial_attn = SpatialAttention(kernel_size=7)
        self.block3 = ResidualBlock(128, 256, stride=2)  # Grad-CAM target layer
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Head A: Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

        # Head B: ConvTranspose2d Decoder (8 -> 16 -> 32 -> 64, 256 -> 128 -> 64 -> 2)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 2, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

        # Head C: Fusion(z [256] + sensor_summary [48]) -> severity yield loss %
        self.severity_head = nn.Sequential(
            nn.Linear(256 + sensor_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(
        self, x: torch.Tensor, sensors: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.spatial_attn(h)
        feat_map = self.block3(h)  # [B, 256, 8, 8]
        z = self.pool(feat_map).flatten(1)  # [B, 256]

        logits = self.classifier(z)
        recon = self.decoder(feat_map)  # [B, 2, 64, 64]

        if sensors is None:
            sensors = torch.zeros((x.size(0), 48), dtype=x.dtype, device=x.device)
        severity = self.severity_head(torch.cat([z, sensors], dim=1)).squeeze(1)

        return {
            "logits": logits,
            "recon": recon,
            "severity": severity,
            "z": z,
            "feat_map": feat_map,
        }