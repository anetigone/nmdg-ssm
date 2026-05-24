"""Mamba baseline for sequence classification.

Reference: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (Gu & Dao, 2023)

Wraps the official `mamba_ssm` package for use as a classification baseline.
Requires: pip install mamba-ssm (needs CUDA)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class MambaClassifier(nn.Module):
    """Mamba 分类模型，用于序列分类任务（如 sCIFAR-10）。

    结构: Input Encoder → [MambaBlock + FFN × num_layers] → Last-token pooling → Classifier
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 128,
        output_dim: int = 10,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        self.encoder = nn.Linear(input_dim, hidden_dim)

        try:
            from mamba_ssm import Mamba
        except ImportError as e:
            raise ImportError(
                "mamba-ssm is required for the Mamba baseline. "
                "Install it with: pip install mamba-ssm  "
                "(requires CUDA and a compatible compiler)"
            ) from e

        self.mamba_layers = nn.ModuleList()
        self.ff_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.mamba_layers.append(
                Mamba(
                    d_model=hidden_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
            )
            self.ff_layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            ))
            self.norms.append(nn.ModuleDict({
                "norm1": nn.LayerNorm(hidden_dim),
                "norm2": nn.LayerNorm(hidden_dim),
            }))

        self.final_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_seq: Tensor) -> tuple[Tensor, list[Tensor]]:
        """前向传播。

        Args:
            x_seq: (B, L, input_dim)

        Returns:
            logits: (B, output_dim)
            layer_means: 各层状态均值列表
        """
        h = self.encoder(x_seq)
        layer_means = []

        for i in range(self.num_layers):
            # Mamba + 残差
            y = self.mamba_layers[i](h)
            h = self.norms[i]["norm1"](h + y)
            # FFN + 残差
            h = self.norms[i]["norm2"](h + self.ff_layers[i](h))
            layer_means.append(h.mean(dim=(0, 1)))

        h = self.final_norm(h)
        logits = self.classifier(h[:, -1, :])
        return logits, layer_means

    def get_model_size(self) -> dict:
        """返回模型参数统计。"""
        trainable = [(n, p.numel()) for n, p in self.named_parameters() if p.requires_grad]
        total = sum(c for _, c in trainable)
        return {
            "total_trainable": total,
            "slow_variables": 0,
            "num_layers": self.num_layers,
        }
