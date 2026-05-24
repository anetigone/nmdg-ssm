"""
Training utilities for Sequential MNIST experiment
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class WarmupCosineScheduler:
    """
    学习率调度器：先warmup，然后使用cosine annealing

    Args:
        optimizer: PyTorch优化器
        warmup_epochs: warmup的轮数
        total_epochs: 总训练轮数
        warmup_start_lr: warmup起始学习率
        lr: 目标学习率
        min_lr: 最小学习率
    """
    def __init__(self, optimizer, warmup_epochs, total_epochs, warmup_start_lr=1e-6, lr=1e-3, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.warmup_start_lr = warmup_start_lr
        self.base_lr = lr
        self.min_lr = min_lr
        self.current_epoch = 0

    def step(self):
        """更新学习率"""
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            # Warmup阶段：线性增加学习率
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * (
                self.current_epoch / self.warmup_epochs
            )
        else:
            # Cosine annealing阶段
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265359)))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        return lr

    def get_lr(self):
        """获取当前学习率"""
        return self.optimizer.param_groups[0]['lr']


def debug(model, optimizer, criterion, data, target, epochs=100):
    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        print(loss.item())
        if loss.item() < 0.22:
            break
    input('Press Enter to continue...')


def _model_forward(model, data):
    """统一前向传播，兼容返回 tuple 或单个 tensor 的模型。"""
    output = model(data)
    if isinstance(output, tuple):
        return output
    return (output, None)


def train_epoch(model, dataloader, optimizer, criterion, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        output, layer_means = _model_forward(model, data)

        loss = criterion(output, target)
        if torch.isnan(loss) or torch.isinf(loss):
            raise ValueError(f"[NaN/Inf DETECT] loss={loss.item()} at batch {batch_idx}, epoch {epoch}")

        loss.backward()

        # Detect NaN/Inf in gradients
        grad_nan = False
        grad_inf = False
        bad_param_name = ""
        for name, p in model.named_parameters():
            if p.grad is not None:
                if torch.isnan(p.grad).any():
                    grad_nan = True
                    bad_param_name = name
                    break
                if torch.isinf(p.grad).any():
                    grad_inf = True
                    bad_param_name = name
                    break
        if grad_nan:
            raise ValueError(f"[NaN/Inf DETECT] NaN gradient in '{bad_param_name}' at batch {batch_idx}, epoch {epoch}")
        if grad_inf:
            raise ValueError(f"[NaN/Inf DETECT] Inf gradient in '{bad_param_name}' at batch {batch_idx}, epoch {epoch}")

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

        pbar.set_postfix({
            'loss': f'{total_loss / (batch_idx + 1):.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)

            output, _ = _model_forward(model, data)

            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / len(dataloader.dataset)
    return avg_loss, accuracy


def test(model, dataloader, device):
    """测试"""
    model.eval()
    correct = 0

    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)

            output, _ = _model_forward(model, data)

            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    accuracy = 100. * correct / len(dataloader.dataset)
    return accuracy


def train_single_run(model, train_loader, val_loader, test_loader,
                     epochs=50, lr=1e-3, weight_decay=1e-4, device='cuda', save_dir='./checkpoints',
                     model_name='model', seed=0, warmup_epochs=5):
    """
    运行单次训练实验

    Args:
        model: 模型实例
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
        epochs: 训练轮数
        lr: 学习率
        weight_decay: 权重衰减
        device: 设备
        save_dir: 保存目录
        model_name: 模型名称
        seed: 随机种子
        warmup_epochs: warmup轮数

    Returns:
        dict: 包含测试准确率、验证准确率历史等结果
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器和学习率调度器
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # 使用warmup + cosine annealing
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=warmup_epochs,
        total_epochs=epochs,
        lr=lr
    )
    # 或者使用原始的cosine annealing
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 训练循环
    best_val_acc = 0
    best_epoch = 0
    val_acc_history = []
    train_acc_history = []

    print(f"\nTraining {model_name} (seed={seed})...")
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)

        # 更新学习率
        current_lr = scheduler.step()

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            checkpoint_path = os.path.join(
                save_dir,
                f'{model_name}_seed{seed}_best.pth'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'seed': seed
            }, checkpoint_path)

        print(f'Val Acc: {val_acc:.2f}% (Best: {best_val_acc:.2f}% at epoch {best_epoch}) | LR: {current_lr:.6f}')

    # 加载最佳模型进行测试
    checkpoint_path = os.path.join(save_dir, f'{model_name}_seed{seed}_best.pth')
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_acc = test(model, test_loader, device)
    print(f'\nFinal Test Accuracy: {test_acc:.2f}%')

    # 获取模型参数信息
    if hasattr(model, 'get_model_size'):
        size_info = model.get_model_size()
        if isinstance(size_info, dict):
            total_params = size_info.get("total_trainable",
                                         sum(p.numel() for p in model.parameters() if p.requires_grad))
            slow_vars = size_info.get("slow_variables", 0)
        else:
            total_params, slow_vars = size_info
    else:
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        slow_vars = 0

    return {
        'test_acc': test_acc,
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'train_acc_history': train_acc_history,
        'val_acc_history': val_acc_history,
        'total_params': total_params,
        'slow_vars': slow_vars
    }
