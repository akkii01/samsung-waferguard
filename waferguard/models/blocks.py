"""CNN building blocks & Conv2D sizing math (PRD Section 5.2)."""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_out(w: int, k: int, s: int, p: int) -> int:
    """Exact Conv2D output spatial dimension: floor((W + 2P - K) / S) + 1."""
    return (w + 2 * p - k) // s + 1


def conv_transpose_out(w: int, k: int, s: int, p: int) -> int:
    """Exact ConvTranspose2d output spatial dimension: (W - 1)*S - 2P + K."""
    return (w - 1) * s - 2 * p + k


class ResidualBlock(nn.Module):
    """Two-conv residual block with optional stride-2 downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip: nn.Module = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention (7x7 conv, padding=3) preserving spatial size."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, stride=1, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_pool, max_pool], dim=1)))
        return x * attn