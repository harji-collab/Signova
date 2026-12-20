"""PyTorch model definitions. Input normalization is baked into the module (as buffers) so the
exported ONNX graph takes raw features and nothing has to be kept in sync by hand."""
from __future__ import annotations

import torch
from torch import nn


class Normalizer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        self.mean.copy_(flat.mean(0))
        self.std.copy_(flat.std(0).clamp_min(1e-3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class StaticMLP(nn.Module):
    """Lightweight MLP for held handshapes. Input (B, D) -> logits (B, C).

    norm: "layer" (LayerNorm, default) or "batch" (BatchNorm1d); act: "gelu" (default) or "relu".
    """

    def __init__(self, in_dim: int, n_classes: int, hidden: tuple[int, ...] = (256, 128), dropout: float = 0.3,
                 norm: str = "layer", act: str = "gelu"):
        super().__init__()
        self.norm = Normalizer(in_dim)
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h) if norm == "batch" else nn.LayerNorm(h),
                       nn.ReLU() if act == "relu" else nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class DynamicGRU(nn.Module):
    """Bidirectional GRU over a fixed-length resampled sequence. Input (B, L, D) -> logits (B, C)."""

    def __init__(self, in_dim: int, n_classes: int, proj: int = 128, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.norm = Normalizer(in_dim)
        self.proj = nn.Sequential(nn.Linear(in_dim, proj), nn.GELU(), nn.Dropout(dropout * 0.5))
        self.gru = nn.GRU(proj, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.proj(self.norm(x)))
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        return self.head(pooled)


def build_model(kind: str, in_dim: int, n_classes: int, arch: dict | None = None) -> nn.Module:
    """arch: optional constructor kwargs recorded in metadata.json["arch"] (e.g. hidden sizes)."""
    arch = dict(arch or {})
    if kind == "static":
        if "hidden" in arch:
            arch["hidden"] = tuple(arch["hidden"])
        return StaticMLP(in_dim, n_classes, **arch)
    if kind == "dynamic":
        return DynamicGRU(in_dim, n_classes)
    raise ValueError(kind)
