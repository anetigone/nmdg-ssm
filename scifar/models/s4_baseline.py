"""S4 (Structured State Space for Sequence Modeling) baseline.

Reference: "Efficiently Modeling Long Sequences with Structured State Spaces" (Gu et al., 2022)

This implements a simplified S4 using the diagonal + low-rank (DPLR) parameterization
with parallel scan, suitable for sequence classification tasks like sCIFAR-10.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch import Tensor


class S4Kernel(nn.Module):
    """S4 核心参数化层：对角 + 低秩 (DPLR) 结构。

    将连续 SSM (A, B, C) 离散化为递推形式 h_k = Ā h_{k-1} + B̄ u_k, y_k = C h_k。
    使用 HiPPO-LegS 初始化的近似对角结构。
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state = max(d_state, 1)

        # 对角部分 Λ (HiPPO-LegS 近似: 实部负)
        self.log_lambda_real = nn.Parameter(
            torch.log(0.5 * torch.ones(d_model, d_state))
            + torch.randn(d_model, d_state) * 0.01
        )
        self.lambda_imag = nn.Parameter(
            torch.randn(d_model, d_state) * (math.pi / d_state)
        )

        # B, C 投影
        self.B = nn.Parameter(torch.randn(d_model, d_state) * (1.0 / d_state**0.5))
        self.C = nn.Parameter(torch.randn(d_model, d_state) * (1.0 / d_state**0.5))
        self.D = nn.Parameter(torch.ones(d_model))

        # Δt (离散化步长), 每个模型维度独立
        log_dt = torch.empty(d_model).uniform_(
            math.log(dt_min), math.log(dt_max)
        )
        self.log_dt = nn.Parameter(log_dt)

    def _get_params(self) -> tuple[Tensor, Tensor, Tensor]:
        """获取离散化后的参数。"""
        dt = self.log_dt.exp()                              # (d_model,)
        Lambda = -self.log_lambda_real.exp() + 1j * self.lambda_imag  # (d_model, N)
        B = self.B.to(torch.cfloat)                         # (d_model, N)
        C = self.C.to(torch.cfloat)                         # (d_model, N)

        # 离散化: Ā = exp(ΔΛ), B̄ = (Ā - I) Λ^{-1} B
        dtLambda = dt.unsqueeze(-1) * Lambda                # (d_model, N)
        A_bar = torch.exp(dtLambda)                         # (d_model, N)
        B_bar = (A_bar - 1.0) * (Lambda**-1) * B           # (d_model, N)

        return A_bar, B_bar, C

    def forward(self, u: Tensor) -> Tensor:
        """前向传播。

        Args:
            u: (B, L, d_model) 输入序列。

        Returns:
            (B, L, d_model) 输出序列。
        """
        A_bar, B_bar, C = self._get_params()
        B_batch, L, _ = u.shape

        # 并行扫描: 复数域
        # h_k = Ā h_{k-1} + B̄ u_k
        # y_k = Re(C h_k) + D u_k
        u_c = u.to(torch.cfloat)
        Bu = u_c.unsqueeze(-1) * B_bar.unsqueeze(0).unsqueeze(0)  # (B, L, d_model, N)

        gamma = A_bar.unsqueeze(0).unsqueeze(0).expand(B_batch, L, -1, -1)
        beta = Bu

        step = 1
        while step < L:
            gamma_shift = gamma[:, :-step, :, :]
            beta_shift = beta[:, :-step, :, :]

            beta_new = gamma[:, step:, :, :] * beta_shift + beta[:, step:, :, :]
            gamma_new = gamma[:, step:, :, :] * gamma_shift

            beta = torch.cat([beta[:, :step, :, :], beta_new], dim=1)
            gamma = torch.cat([gamma[:, :step, :, :], gamma_new], dim=1)

            step *= 2

        h_seq = beta  # (B, L, d_model, N) 复数隐状态序列

        # y_k = Re(C h_k) + D u_k
        y = (h_seq * C.unsqueeze(0).unsqueeze(0)).real.sum(dim=-1)  # (B, L, d_model)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * u

        return y


class S4Block(nn.Module):
    """单个 S4 层 + 前馈网络，含 LayerNorm 和残差连接。"""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_ff: int | None = None,
        dropout: float = 0.0,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ) -> None:
        super().__init__()
        d_ff = d_ff or d_model * 2

        self.s4 = S4Kernel(d_model, d_state, dt_min, dt_max)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """前向传播。"""
        # S4 + 残差
        y = self.s4(x)
        x = self.norm1(x + self.dropout(y))
        # FFN + 残差
        x = self.norm2(x + self.ff(x))
        return x


class S4Classifier(nn.Module):
    """S4 分类模型，用于序列分类任务（如 sCIFAR-10）。

    结构: Input Encoder → [S4Block × num_layers] → Last-token pooling → Classifier
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 128,
        output_dim: int = 10,
        d_state: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            S4Block(hidden_dim, d_state, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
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
        for block in self.blocks:
            h = block(h)
            layer_means.append(h.mean(dim=(0, 1)))

        h = self.norm(h)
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
