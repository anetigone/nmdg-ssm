from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def create_watts_strogatz(
    n: int,
    k: int = 4,
    p: float = 0.1,
    sparsity: float = 0.8,
) -> Tensor:
    """构建类 Watts-Strogatz 小世界邻接矩阵。

    Args:
        n: 节点数。
        k: 每个节点的初始近邻数（取偶数）。
        p: 重连概率。
        sparsity: 额外稀疏化比例（越大越稀疏）。

    Returns:
        [n, n] 的浮点邻接矩阵。
    """
    # 环状正则图
    adj = torch.zeros(n, n)
    half_k = k // 2
    for i in range(n):
        for d in range(1, half_k + 1):
            adj[i, (i + d) % n] = 1
            adj[i, (i - d) % n] = 1

    # 随机重连
    for i in range(n):
        for d in range(1, half_k + 1):
            j = (i + d) % n
            if torch.rand(1).item() < p:
                available = torch.where((adj[i] == 0) & (torch.arange(n) != i))[0]
                if len(available) > 0:
                    new_j = available[torch.randint(0, len(available), (1,))]
                    adj[i, j] = 0
                    adj[i, new_j] = 1

    # 稀疏化并保证无孤立节点
    adj = adj * (torch.rand(n, n) > sparsity).float()
    row_sum = adj.sum(dim=1)
    for i in range(n):
        if row_sum[i] == 0:
            adj[i, torch.randint(0, n, (1,))] = 1

    return adj


def parallel_scan(
    gamma_seq: Tensor,
    B_seq: Tensor,
    h_init: Tensor | None = None,
) -> Tensor:
    """并行前缀扫描：h_k = γ_k · h_{k-1} + B_k。

    使用 Blelloch 式 doubling 算法，对 Autograd 友好。

    Args:
        gamma_seq: [B, L, N] 遗忘因子序列。
        B_seq:     [B, L, N] 输入序列。
        h_init:    [B, N] 可选初始隐状态。

    Returns:
        [B, L, N] 隐状态序列。
    """
    gamma = gamma_seq
    B = B_seq

    if h_init is not None:
        B_0 = B[:, 0:1, :] + gamma[:, 0:1, :] * h_init.unsqueeze(1)
        B = torch.cat([B_0, B[:, 1:, :]], dim=1)

    step = 1
    while step < gamma.shape[1]:
        gamma_shift = gamma[:, :-step, :]
        B_shift = B[:, :-step, :]

        B_new = gamma[:, step:, :] * B_shift + B[:, step:, :]
        gamma_new = gamma[:, step:, :] * gamma_shift

        B = torch.cat([B[:, :step, :], B_new], dim=1)
        gamma = torch.cat([gamma[:, :step, :], gamma_new], dim=1)

        step *= 2

    return B


class PolyadicSynapseLayer(nn.Module):
    """结构保持的多路突触路由层。"""

    def __init__(self, num_units: int, k_channels: int, chem_adj: Tensor) -> None:
        super().__init__()
        self.num_units = num_units
        self.k_channels = k_channels

        self.U = nn.Parameter(torch.randn(num_units, k_channels))

        chem_adj_tensor = (
            chem_adj.detach().clone()
            if isinstance(chem_adj, Tensor)
            else torch.tensor(chem_adj, dtype=torch.float32)
        )
        self.register_buffer("chem_adj", chem_adj_tensor)

        self.corr_gate = nn.Linear(k_channels, 2 * k_channels, bias=False)
        self.adj_scale = nn.Parameter(torch.tensor(0.01))

        A = (chem_adj_tensor - chem_adj_tensor.T) / 2
        self.register_buffer("A_antisym", A)

    def forward(self, x_seq: Tensor, z_seq: Tensor) -> Tensor:
        """计算化学突触空间驱动力。

        Args:
            x_seq: [B, L, N] 输入序列。
            z_seq: [B, L, K] 调质序列。

        Returns:
            [B, L, N] 化学突触电流。
        """
        B, L, N = x_seq.shape
        K = self.k_channels

        # 输入驱动的秩-2 反对称修正（时不变，对时间维度取均值）
        z_mean = z_seq.mean(dim=(0, 1))  # [K]
        ab = self.corr_gate(z_mean)       # [2K]
        a_low = torch.sigmoid(ab[:K])     # [K]
        b_low = torch.tanh(ab[K:])        # [K]

        u = self.U @ a_low  # [N]
        v = self.U @ b_low  # [N]

        delta_A = torch.outer(u, v) - torch.outer(v, u)        # [N, N]
        A_dynamic = self.A_antisym + self.adj_scale * delta_A   # [N, N]

        # I_n = Σ_k U_{n,k} · z_k · [Σ_m A_{n,m} · U_{m,k} · x_m]
        X_U = x_seq.unsqueeze(-1) * self.U.unsqueeze(0).unsqueeze(0)   # [B, L, N, K]
        AX_U = torch.einsum("nm,blmk->blnk", A_dynamic, X_U)           # [B, L, N, K]
        I_chem = torch.einsum("nk,blk,blnk->bln", self.U, z_seq, AX_U) # [B, L, N]

        return I_chem


class GapJunctionLayer(nn.Module):
    """间隙连接层：前馈多尺度图拉普拉斯扩散。"""

    def __init__(self, gap_adj: Tensor, alpha: float = 0.05) -> None:
        super().__init__()
        gap_adj_tensor = gap_adj.detach().clone()
        self.register_buffer("gap_adj", gap_adj_tensor)

        L = self._graph_laplacian(self.gap_adj)
        self.register_buffer("L", L)
        self.register_buffer("L2", L @ L)

        self.alpha1 = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
        self.alpha2 = nn.Parameter(torch.tensor(alpha * 0.5, dtype=torch.float32))

    @staticmethod
    def _graph_laplacian(adj: Tensor) -> Tensor:
        """计算对称归一化图拉普拉斯矩阵。"""
        adj = (adj + adj.T) / 2
        degree = adj.sum(dim=1)
        inv_sqrt_d = torch.where(degree > 0, degree.rsqrt(), torch.zeros_like(degree))
        D_inv_sqrt = torch.diag(inv_sqrt_d)
        return torch.eye(adj.shape[0], device=adj.device) - D_inv_sqrt @ adj @ D_inv_sqrt

    def forward(self, x_seq: Tensor) -> Tensor:
        """前馈多尺度图拉普拉斯扩散。

        Args:
            x_seq: [B, L, N] 输入序列。

        Returns:
            [B, L, N] 间隙连接输出。
        """
        x = x_seq.unsqueeze(-1)  # [B, L, N, 1]
        gap1 = self.alpha1 * (self.L @ x).squeeze(-1)   # [B, L, N]
        gap2 = self.alpha2 * (self.L2 @ x).squeeze(-1)  # [B, L, N]
        return gap1 + gap2


class NMPGSSMCell(nn.Module):
    """NMPG SSM 核心单元：胞体-突触解耦的对角选择性 SSM。"""

    def __init__(
        self,
        num_units: int,
        k_channels: int,
        chem_adj: Tensor,
        gap_adj: Tensor,
        backbone_dim: int = 16,
        tau_base: float = 10.0,
    ) -> None:
        super().__init__()
        self.num_units = num_units
        self.tau_base = tau_base
        self.k_channels = k_channels

        self.chem_synapse = PolyadicSynapseLayer(num_units, k_channels, chem_adj)
        self.gap_junction = GapJunctionLayer(gap_adj, alpha=0.05)

        self.x_proj = nn.Linear(num_units, backbone_dim)
        self.z_proj = nn.Linear(k_channels, backbone_dim)
        self.u_proj = nn.Linear(num_units, backbone_dim)

        self.backbone = nn.Sequential(
            nn.Linear(backbone_dim, backbone_dim),
            nn.SiLU(),
            nn.Linear(backbone_dim, backbone_dim),
        )

        self.f_proj = nn.Linear(backbone_dim, num_units)
        self.g_proj = nn.Linear(backbone_dim, num_units)

        self.s_slow = nn.Parameter(torch.zeros(num_units), requires_grad=False)

    def get_time_constant(self) -> Tensor:
        """时间常数 τ = τ_base · (1 + tanh(s))。"""
        return self.tau_base * (1.0 + torch.tanh(self.s_slow))

    def forward(
        self,
        x_seq: Tensor,
        z_seq: Tensor,
        I_spatial_seq: Tensor,
        dt: float = 0.1,
    ) -> tuple[Tensor, Tensor]:
        """计算 SSM 参数并返回 γ_k 和 B_k。

        Args:
            x_seq:          [B, L, N] 输入序列。
            z_seq:          [B, L, K] 调质序列。
            I_spatial_seq:  [B, L, N] 空间驱动力序列。
            dt: 时间步长。

        Returns:
            gamma_seq: [B, L, N] 遗忘门序列。
            B_seq:     [B, L, N] 输入序列。
        """
        # CfC 闭式门控（并行）
        xi = self.backbone(self.x_proj(x_seq) + self.z_proj(z_seq) + self.u_proj(I_spatial_seq))

        lambda_seq = F.softplus(self.f_proj(xi)) + 0.01                          # [B, L, N]
        h_target = torch.tanh(self.g_proj(xi)) + I_spatial_seq                   # [B, L, N]

        tau = self.get_time_constant().unsqueeze(0).unsqueeze(0)                  # [1, 1, N]
        gamma_seq = torch.exp(-(lambda_seq / tau) * dt)                          # [B, L, N]
        B_seq = (1 - gamma_seq) * h_target                                       # [B, L, N]

        return gamma_seq, B_seq


class ModulatorySSM(nn.Module):
    """调质发生器：用小型对角 SSM 替代 GRU，完全并行生成调质序列。"""

    def __init__(self, input_dim: int, k_channels: int, ctrl_dim: int = 16) -> None:
        super().__init__()
        self.k_channels = k_channels
        self.ctrl_dim = ctrl_dim

        self.proj = nn.Linear(input_dim, 3 * ctrl_dim)
        self.register_buffer("m_init", torch.zeros(1, ctrl_dim))
        self.output_proj = nn.Linear(ctrl_dim, k_channels)
        self.activation = nn.Softplus()

    def forward(
        self,
        x_seq: Tensor,
        m_init: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """并行生成调质序列。

        Args:
            x_seq:   [B, L, input_dim] 输入序列。
            m_init:  [B, ctrl_dim] 初始隐状态（可选）。

        Returns:
            z_seq: [B, L, K] 调质序列。
            m_seq: [B, L, ctrl_dim] 隐状态序列。
        """
        proj = self.proj(x_seq)
        v_k = proj[:, :, :self.ctrl_dim]
        delta_k = F.softplus(proj[:, :, self.ctrl_dim : 2 * self.ctrl_dim])
        C_k = proj[:, :, 2 * self.ctrl_dim :]

        gamma_ctrl = torch.exp(-delta_k)
        B_ctrl = (1 - gamma_ctrl) * v_k

        if m_init is None:
            m_init = self.m_init.expand(x_seq.shape[0], -1)

        m_seq = parallel_scan(gamma_ctrl, B_ctrl, m_init)
        z_seq = self.activation(self.output_proj(m_seq))

        return z_seq, m_seq


class NMPGSSMLayer(nn.Module):
    """单层 NMPG-SSM，含门控残差连接和 LayerNorm。

    y = SiLU(W_gate · x) ⊙ h_ssm
    h_out = LN(x + W_proj · y)
    """

    def __init__(
        self,
        num_units: int,
        k_channels: int,
        chem_adj: Tensor,
        gap_adj: Tensor,
        backbone_dim: int = 16,
        tau_base: float = 10.0,
    ) -> None:
        super().__init__()
        self.num_units = num_units
        self.core_cell = NMPGSSMCell(num_units, k_channels, chem_adj, gap_adj, backbone_dim, tau_base)

        self.gate_linear = nn.Linear(num_units, num_units, bias=False)
        self.proj_linear = nn.Linear(num_units, num_units, bias=False)
        self.layer_norm = nn.LayerNorm(num_units)

    def forward(self, x_seq: Tensor, z_seq: Tensor, dt: float = 0.1) -> Tensor:
        """前向传播。

        Args:
            x_seq: [B, L, N] 输入序列。
            z_seq: [B, L, K] 调质序列。
            dt:    时间步长。

        Returns:
            [B, L, N] 本层输出。
        """
        # 空间驱动力
        I_chem = self.core_cell.chem_synapse(x_seq, z_seq)
        I_gap = self.core_cell.gap_junction(x_seq)
        I_spatial = I_chem - I_gap

        # SSM 扫描
        gamma_seq, B_seq = self.core_cell(x_seq, z_seq, I_spatial, dt=dt)
        h_ssm = parallel_scan(gamma_seq, B_seq)

        # 门控残差
        gate = F.silu(self.gate_linear(x_seq))
        y = gate * h_ssm

        return self.layer_norm(x_seq + self.proj_linear(y))


class NMPGSSMClassifier(nn.Module):
    """NMPG-SSM 分类模型（多层堆叠），端到端并行。"""

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 32,
        output_dim: int = 10,
        backbone_dim: int = 16,
        ctrl_dim: int = 16,
        k_channels: int = 4,
        sparsity: float = 0.8,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.k_channels = k_channels
        self.num_layers = num_layers

        self.encoder = nn.Linear(input_dim, hidden_dim)
        nn.init.xavier_normal_(self.encoder.weight, gain=0.1)

        self.z_generator = ModulatorySSM(hidden_dim, k_channels, ctrl_dim)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            chem_adj = create_watts_strogatz(hidden_dim, k=4, p=0.1, sparsity=sparsity)
            gap_adj = create_watts_strogatz(hidden_dim, k=4, p=0.15, sparsity=sparsity + 0.1)
            self.layers.append(
                NMPGSSMLayer(hidden_dim, k_channels, chem_adj, gap_adj, backbone_dim=backbone_dim)
            )

        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_seq: Tensor) -> tuple[Tensor, list[Tensor]]:
        """前向传播。

        Args:
            x_seq: [B, L, input_dim] 输入序列。

        Returns:
            logits:     [B, output_dim] 分类 logits。
            layer_means: list of [N]，各层状态在 batch×time 维度上的平均值。
        """
        x_enc = self.encoder(x_seq)
        z_seq, _ = self.z_generator(x_enc)

        h = x_enc
        layer_means = []
        for layer in self.layers:
            h = layer(h, z_seq, dt=0.1)
            layer_means.append(h.mean(dim=(0, 1)))  # [N]

        logits = self.classifier(h[:, -1, :])
        return logits, layer_means

    def update_slow_variables(
        self,
        layer_means: list[Tensor],
        eta: float = 0.005,
        h_target: float = 0.1,
    ) -> None:
        """稳态可塑性调节。

        Args:
            layer_means: list of [N]，各层状态平均值（由 forward 返回）。
            eta:         学习率。
            h_target:    目标活跃度。
        """
        with torch.no_grad():
            for layer, h_mean in zip(self.layers, layer_means):
                s = layer.core_cell.s_slow
                tanh_s = torch.tanh(s)
                dtau_ds = layer.core_cell.tau_base * (1.0 - tanh_s**2)
                grad = torch.clamp((h_mean - h_target) * dtau_ds, min=-0.5, max=0.5)
                s.sub_(eta * grad).clamp_(-2.5, 2.5)

    def get_model_size(self) -> dict:
        """返回模型参数统计信息。"""
        trainable = [(n, p.numel()) for n, p in self.named_parameters() if p.requires_grad]
        total = sum(c for _, c in trainable)
        slow_vars = sum(lay.core_cell.s_slow.numel() for lay in self.layers)

        breakdown: dict[str, int] = {
            "z_generator": 0,
            "encoder": 0,
            "layers": 0,
            "classifier": 0,
        }
        for name, count in trainable:
            for key in breakdown:
                if key in name:
                    breakdown[key] += count
                    break

        return {
            "total_trainable": total,
            "slow_variables": slow_vars,
            "num_layers": self.num_layers,
            "breakdown": breakdown,
            "detailed_list": trainable,
        }


if __name__ == "__main__":
    import torch.profiler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NMPGSSMClassifier(input_dim=1, hidden_dim=64, num_layers=3).to(device)
    info = model.get_model_size()
    print(f"Model Parameters (num_layers={info['num_layers']}): {info}")

    x_dummy = torch.randn(4, 784, 1).to(device)

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        logits, layer_means = model(x_dummy)

    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    prof.export_chrome_trace("trace_ssm.json")
    print("Profile trace saved to trace_ssm.json")

    print(f"Logits Shape: {logits.shape}")
    print(f"Layer Means: {len(layer_means)} layers, each [N]={layer_means[0].shape}")

    model.update_slow_variables(layer_means)
    print("Slow variables updated successfully")
