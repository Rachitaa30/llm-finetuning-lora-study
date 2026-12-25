"""Clean from-scratch PyTorch implementation of LoRA (Hu et al., 2021).

Replaces a frozen linear layer y = W_0 x with:
    y = W_0 x + (alpha / r) * B (A x)
where A ~ N(0, sigma^2) and B = 0 at initialization so the adapted model starts
identically to the pretrained backbone. Supports lossless `merge()` for zero-overhead inference.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Linear layer wrapped with a trainable low-rank adapter (A, B)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be >= 1.")
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.merged = False

        # Freeze pretrained base parameters
        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.merged:
            lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
            out = out + self.scaling * lora_out
        return out

    def merge(self) -> None:
        """Fold adapter delta into base weight for zero-latency inference."""
        if self.merged:
            return
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.add_(delta)
        self.merged = True


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (trainable / total * 100.0) if total else 0.0
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(pct, 2),
    }
