import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import networkx as nx


class PolyadicSynapseLayer(nn.Module):
    def __init__(self, num_units, k_channels, chem_adj):
        super().__init__()
        self.num_units = num_units
        self.k_channels = k_channels

        self.U = nn.Parameter(torch.randn(num_units, k_channels))
        chem_adj_tensor = torch.tensor(chem_adj, dtype=torch.float32)
        self.register_buffer('chem_adj', chem_adj_tensor)

        # ✅ 替换 O(N²) 的 adj_proj
        # 在 K 维子空间内做输入驱动的方向选择，参数量 O(K²)
        self.corr_gate = nn.Linear(k_channels, 2 * k_channels, bias=False)  # K → 2K
        self.adj_scale = nn.Parameter(torch.tensor(0.01))

        # ✅ 预计算反对称化的先验图（固定部分）
        A = (chem_adj_tensor - chem_adj_tensor.T) / 2
        self.register_buffer('A_antisym', A)

    def forward(self, h, z_t):
        # ---------- 1. 调制矩阵 W_mod（原有逻辑不变）----------
        diag_z = torch.diag_embed(z_t)          # [B, K, K]
        U_diag_z = self.U @ diag_z              # [B, N, K]
        W_mod = U_diag_z @ self.U.T             # [B, N, N]

        # ---------- 2. 输入驱动的秩-2反对称修正（O(K²) 参数）----------
        # 用 z_t 的均值表征当前调质状态（也可换成 h@U 的均值）
        z_mean = z_t.mean(dim=0)                # [K]，全局调质特征
        ab = self.corr_gate(z_mean)             # [2K]
        a_low = torch.sigmoid(ab[:self.k_channels])   # [K]
        b_low = torch.tanh(ab[self.k_channels:])      # [K]，不同激活→保证 u≠v

        u = self.U @ a_low   # [N]，低维方向提升到 N 维
        v = self.U @ b_low   # [N]

        # 秩-2 反对称修正（天然满足斜对称约束，无需再次反对称化）
        delta_A = torch.outer(u, v) - torch.outer(v, u)  # [N, N]，已反对称

        # ---------- 3. 有效图（无需反对称化，已经保证斜对称）----------
        A_dynamic = self.A_antisym + self.adj_scale * delta_A  # [N, N]

        # ---------- 4. 有效突触矩阵 + 化学电流 ----------
        A_eff = A_dynamic * W_mod                           # [B, N, N]，哈达玛积
        I_chem = (A_eff @ h.unsqueeze(-1)).squeeze(-1)      # [B, N]
        return I_chem



class GapJunctionLayer(nn.Module):
    def __init__(self, gap_adj, alpha=0.05):
        super().__init__()
        # 1. 将原始邻接矩阵转换为tensor并注册为buffer（自动跟随模型设备）
        gap_adj_tensor = torch.tensor(gap_adj, dtype=torch.float32)
        self.register_buffer('gap_adj', gap_adj_tensor)
        
        # 2. 预计算图拉普拉斯并注册为buffer（避免每次forward重复计算）
        L = self._graph_laplacian(self.gap_adj)
        self.register_buffer('L', L)
        self.register_buffer('L2', L @ L)  # 二阶拉普拉斯
        
        # 3. 可学习的尺度参数（多尺度扩散）
        self.alpha1 = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
        self.alpha2 = nn.Parameter(torch.tensor(alpha*0.5, dtype=torch.float32))

    def _graph_laplacian(self, adj):
        """计算对称归一化图拉普拉斯（保证数值稳定性）"""
        # 邻接矩阵转对称（防止有向图偏差）
        adj = (adj + adj.T) / 2
        # 度矩阵
        degree = torch.sum(adj, dim=1)
        # 归一化因子（避免除零）
        degree_inv_sqrt = torch.where(degree > 0, 1.0 / torch.sqrt(degree), torch.zeros_like(degree))
        # 对称归一化拉普拉斯：L = I - D^-0.5 * A * D^-0.5
        D_inv_sqrt = torch.diag(degree_inv_sqrt)
        L = torch.eye(adj.shape[0], device=adj.device) - D_inv_sqrt @ adj @ D_inv_sqrt
        return L

    def forward(self, h):
        """
        多尺度图拉普拉斯扩散
        Args:
            h: [Batch, N] 神经元状态（已在正确设备上）
        Returns:
            gap_out: [Batch, N] 间隙连接输出
        """
        # 扩展维度以支持批量矩阵乘法：[B, N] → [B, N, 1]
        h_reshaped = h.unsqueeze(-1)
        
        # 批量矩阵乘法（自动匹配设备）
        # 一阶拉普拉斯：捕捉局部细节
        gap1 = self.alpha1 * (self.L @ h_reshaped).squeeze(-1)
        # 二阶拉普拉斯：捕捉全局特征
        gap2 = self.alpha2 * (self.L2 @ h_reshaped).squeeze(-1)
        
        # 多尺度融合
        gap_out = gap1 + gap2
        return gap_out


class NMPGCell(nn.Module):
    """
    神经调质多路图神经元 (ODE Cell)
    轻量化CfC门控：保留闭式解优势，大幅削减参数
    """
    def __init__(self, num_units, k_channels, chem_adj, gap_adj, backbone_dim=16, tau_base=10.0):
        super().__init__()
        self.num_units = num_units
        self.tau_base = tau_base
        self.k_channels = k_channels

        # 核心组件
        self.chem_synapse = PolyadicSynapseLayer(num_units, k_channels, chem_adj)
        self.gap_junction = GapJunctionLayer(gap_adj, alpha=0.05)

        # --- 轻量化CfC组件 ---
        # 1. 分别投影各个输入（小维度投影，而非直接拼接）
        self.h_proj = nn.Linear(num_units, backbone_dim)
        self.z_proj = nn.Linear(k_channels, backbone_dim)
        self.u_proj = nn.Linear(num_units, backbone_dim)  # u(t) = I_chem + I_gap + I_ext

        # 2. 轻量级backbone (小网络，参数可控)
        self.backbone = nn.Sequential(
            nn.Linear(backbone_dim, backbone_dim),
            nn.SiLU(),
            nn.Linear(backbone_dim, backbone_dim)
        )
        
        # 3. 分别输出f和g (而非一次性输出3N)
        self.f_proj = nn.Linear(backbone_dim, num_units) # 生成时间常数倒数 λ
        self.g_proj = nn.Linear(backbone_dim, num_units) # 生成目标态 H_target

        # 慢变量 (Slow Variables)：稳态可塑性调节时间常数τ
        self.s_slow = nn.Parameter(torch.zeros(num_units), requires_grad=False)

    def get_time_constant(self):
        # tau = tau_base * (1 + tanh(s))：τ∈(0, 2τ_base)，保证时间常数为正
        return self.tau_base * (1.0 + torch.tanh(self.s_slow))

    def forward(self, h, z_t, I_ext, dt=0.1):
        """
        计算 dh/dt (轻量化CfC闭式更新)
        """
        # 1. 计算物理电流 (保留生物动力学核心) u(t) = I_chem(t) + I_gap(t) + I_ext(t)
        I_chem = self.chem_synapse(h, z_t)
        I_gap = self.gap_junction(h)
        u_t = I_chem + I_gap + I_ext

        # 2. 轻量化CfC闭式门控更新
        # 2.1 分别投影各个输入并融合 (求和而非拼接，维度可控)
        proj_h = self.h_proj(h)
        proj_z = self.z_proj(z_t)
        proj_u = self.u_proj(u_t)
        
        # 2.2 轻量级backbone处理
        xi = self.backbone(proj_h + proj_z + proj_u)
        
        # 2.3 分别输出f(衰减率 λ)和g(目标态)
        # λ(t) = Softplus(W_λ * xi + b) + epsilon
        lambda_t = F.softplus(self.f_proj(xi)) + 0.01
        
        # 2.4 目标态融合生物驱力
        # H_target(t) = tanh(W_target * xi + b) + u(t)
        h_target = torch.tanh(self.g_proj(xi)) + u_t

        # 2.5 引入时间常数τ和时间步t, 计算严格闭式指数更新
        tau = self.get_time_constant().unsqueeze(0)
        
        # 瞬态保留率 γ(t) = exp(- (λ(t) / tau_base) * dt )
        gamma = torch.exp(-(lambda_t / tau) * dt)

        # 闭式状态更新: h(t+dt) = γ * h(t) + (1 - γ) * H_target
        h_new = gamma * h + (1 - gamma) * h_target

        return h_new


class ModulatoryController(nn.Module):
    """
    轻量级指令神经元：产生随时间变化的神经调质 z_t
    """
    def __init__(self, input_dim, k_channels, ctrl_dim=16):
        super().__init__()
        # 使用 GRU 一次性处理整条序列
        self.rnn = nn.GRU(input_dim, ctrl_dim, batch_first=True)
        self.project = nn.Linear(ctrl_dim, k_channels)
        self.activation = nn.Softplus()  # 浓度必须为正

    def forward(self, x_seq, h_ctrl):
        # x_seq: [B, T, input_dim]
        # h_ctrl: [B, ctrl_dim]
        h0 = h_ctrl.unsqueeze(0)  # [1, B, ctrl_dim]
        outputs, h_n = self.rnn(x_seq, h0)
        z_seq = self.activation(self.project(outputs))  # [B, T, K]
        return z_seq, h_n.squeeze(0)
    

class NMPGClassifier(nn.Module):
    """
    NMPG分类模型
    """
    def __init__(self, input_dim=1, hidden_dim=32, output_dim=10, backbone_dim=16, ctrl_dim=16,
                 k_channels=4, sparsity=0.8):
        """
        Args:
            input_dim: 输入维度 (MNIST像素值=1)
            hidden_dim: 隐藏神经元数量
            output_dim: 输出类别数 (MNIST=10)
            k_channels: 化学通道数
            sparsity: 拓扑稀疏度 (0-1, 越高越稀疏)
            dt_init: 时间步长初始值
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.k_channels = k_channels

        # --- Watts-Strogatz小世界拓扑 ---
        chem_adj = self._create_watts_strogatz(hidden_dim, k=4, p=0.1, sparsity=sparsity)      

        gap_adj = self._create_watts_strogatz(hidden_dim, k=4, p=0.15, sparsity=sparsity + 0.1)

        # 调质生成器 (从输入统计特征生成)
        self.z_generator = ModulatoryController(input_dim, k_channels, ctrl_dim)

        # 感官编码器：输入→外部电流I_ext
        self.encoder = nn.Linear(input_dim, hidden_dim)
        nn.init.xavier_normal_(self.encoder.weight, gain=0.1)  # 弱化输入，避免主导动力学

        # 核心动力学 (轻量化CfC门控)
        self.core_cell = NMPGCell(hidden_dim, k_channels, chem_adj, gap_adj, backbone_dim=backbone_dim)

        # 分类头：
        self.classifier = nn.Linear(hidden_dim, output_dim)

        self.core_cell = torch.compile(self.core_cell)

        # 初始化控制器状态
        self.register_buffer('h_ctrl_buffer', torch.zeros(1, ctrl_dim))

    def _create_watts_strogatz(self, n, k=4, p=0.1, sparsity=0.8):
        """
        实现类Watts-Strogatz小世界网络
        """
        # 1. 初始化规则环形网络
        adj = torch.zeros(n, n)
        for i in range(n):
            for d in range(1, k//2 + 1):
                adj[i, (i + d) % n] = 1
                adj[i, (i - d) % n] = 1

        # 2. 随机重连 (Watts-Strogatz核心)
        for i in range(n):
            for d in range(1, k//2 + 1):
                j = (i + d) % n
                if torch.rand(1).item() < p:
                    # 随机选择新的连接节点 (排除自身和已有连接)
                    available = torch.where((adj[i] == 0) & (torch.arange(n) != i))[0]
                    if len(available) > 0:
                        new_j = available[torch.randint(0, len(available), (1,))]
                        adj[i, j] = 0
                        adj[i, new_j] = 1

        # 3. 精准控制稀疏度
        adj = adj * (torch.rand(n, n) > sparsity).float()
        # 保证每个节点至少有1个连接
        row_sum = adj.sum(dim=1)
        for i in range(n):
            if row_sum[i] == 0:
                adj[i, torch.randint(0, n, (1,))] = 1

        return adj

    def _create_sparse_full_adj(self, n, keep_p=0.15):
        """稀疏全连接邻接矩阵：全局连通，无局部偏好，适配PMnist"""
        adj = torch.rand(n, n) < keep_p
        adj = adj.float()
        adj = adj - torch.diag_embed(torch.diag(adj))  # 去自环
        # 保证每个节点至少1个连接
        row_sum = adj.sum(dim=1)
        for i in range(n):
            if row_sum[i] == 0:
                adj[i, torch.randint(0, n, (1,))] = 1

        return adj

    def forward(self, x_seq):
        """
        Args:
            x_seq: [Batch, Seq_Len, Input_Dim]
        Returns:
            logits: [Batch, Output_Dim]
            h_final: [Batch, Hidden_Dim]
        """
        batch_size, seq_len, _ = x_seq.shape
        device = x_seq.device

        # 1. 初始化状态
        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        h_ctrl = self.h_ctrl_buffer.expand(batch_size, -1).contiguous()
        h_total = 0  

        # 2. 生成整条序列的调质向量 z_seq
        z_seq, h_ctrl = self.z_generator(x_seq, h_ctrl)  # [Batch, Seq_Len, K]

        # 2.5 一次性编码外部输入序列为 I_ext_seq
        I_ext_seq = self.encoder(x_seq)  # [Batch, Seq_Len, Hidden_Dim]

        # 3. 时间步循环
        for t in range(seq_len):
            # 3.1 获取当前输入
            x_t = x_seq[:, t, :]  # [Batch, 1]
            z_t = z_seq[:, t, :]  # [Batch, K]

            # 3.2 获取当前外部电流 I_ext
            I_ext = I_ext_seq[:, t, :]  # [Batch, Hidden_Dim]

            # 3.3 核心动力学 (轻量化CfC更新)
            h = self.core_cell(h, z_t, I_ext, dt=0.10)

            # 3.4 累积平均活跃度（用于稳态可塑性调节）
            h_total += h

        # 3. 分类：使用最后时间步状态
        h_final = h
        logits = self.classifier(h_final)

        h_mean = h_total / seq_len  # 平均活跃度，用于慢变量调节

        return logits, h_mean

    def update_slow_variables(self, h_mean, eta=0.005, h_target=0.1):
        with torch.no_grad():
            s_slow = self.core_cell.s_slow
            
            # 1. 稳定的导数：tau = base*(1+tanh(s)) → dtau/ds = base*(1-tanh²(s))
            tanh_s = torch.tanh(s_slow)
            dtau_ds = self.core_cell.tau_base * (1.0 - tanh_s ** 2)

            # 2. 纯稳态可塑性梯度：仅依赖神经元平均活跃度（无loss耦合！）
            # 目标：让神经元平均活跃度逼近h_target（低活跃，生物合理）
            plasticity_grad = (h_mean - h_target) * dtau_ds

            # 3. 数值安全：梯度归一化 + 裁剪
            plasticity_grad = torch.clamp(plasticity_grad, min=-0.5, max=0.5)
            
            # 4. 极小步长更新（慢变量必须慢！）
            s_slow.sub_(eta * plasticity_grad)
            
            # 5. 强约束：绝对禁止超出范围（防止tau爆炸/归零）
            s_slow.clamp_(-2.5, 2.5)

    def get_model_size(self):
        """
        返回模型参数统计信息(仅统计可学习参数)
        不包括: buffer、requires_grad=False的参数

        Returns:
            dict: 包含详细的参数统计信息
        """
        # 统计所有可学习参数
        trainable_params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.append((name, param.numel()))

        # 分类统计
        total = sum(count for _, count in trainable_params)

        # 慢变量(s_slow, requires_grad=False,不包含在total中)
        slow_vars = self.core_cell.s_slow.numel()

        # 按组件分组统计
        component_stats = {
            'z_generator': 0,    # 调质生成器
            'encoder': 0,         # 感官编码器
            'core_cell': 0,       # 核心动力学细胞
            'chem_synapse': 0,    # 化学突触
            'gap_junction': 0,    # 间隙连接
            'classifier': 0       # 分类头
        }

        for name, count in trainable_params:
            if 'z_generator' in name:
                component_stats['z_generator'] += count
            elif 'encoder' in name:
                component_stats['encoder'] += count
            elif 'classifier' in name:
                component_stats['classifier'] += count
            elif 'chem_synapse' in name or name.startswith('core_cell.chem'):
                component_stats['chem_synapse'] += count
            elif 'gap_junction' in name or name.startswith('core_cell.gap'):
                component_stats['gap_junction'] += count
            elif 'core_cell' in name:
                component_stats['core_cell'] += count

        return {
            'total_trainable': total,
            'slow_variables': slow_vars,
            'breakdown': component_stats,
            'detailed_list': trainable_params
        }

# 测试运行代码 (可选)
if __name__ == '__main__':
    import torch.profiler
    
    batch_size = 4
    seq_len = 784
    input_dim = 1
    
    model = NMPGClassifier(input_dim=input_dim, hidden_dim=64)
    print(f"Model Parameters: {model.get_model_size()}")
    
    # 构造假数据测试前向传播
    x_dummy = torch.randn(batch_size, seq_len, input_dim)
    
    # 使用torch.profiler分析模型性能
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        logits, h_final = model(x_dummy)
    
    # 输出profile结果
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    
    # 保存trace文件（可选，用于Chrome查看）
    prof.export_chrome_trace("trace.json")
    print("Profile trace saved to trace.json")
    
    print(f"Logits Shape: {logits.shape}")
