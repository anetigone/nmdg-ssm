"""
Main experiment runner for Sequential MNIST

Following the experimental protocol:
- Adam optimizer with lr=1e-3
- Cosine annealing scheduler
- 5 runs with different random seeds
- Model selection based on validation performance
"""

import os
import json
import torch
import numpy as np
import argparse

from dataset import create_data_loaders
from nmpg_model import NMPGClassifier
from models import *
from trainer import train_single_run


def get_model(model_type, input_dim, hidden_dim, output_dim, num_layers, device):
    """
    获取模型实例

    Args:
        model_type: 模型类型 ('nmpg', 's4', 'mamba')
        input_dim: 输入维度
        hidden_dim: 隐藏层维度
        output_dim: 输出维度
        device: 设备

    Returns:
        torch.nn.Module: 模型实例
    """
    if model_type == 'nmpg':
        return NMPGClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers
        ).to(device)
    elif model_type == 's4':
        from models import S4Classifier
        return S4Classifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
        ).to(device)
    elif model_type == 'mamba':
        from models import MambaClassifier
        return MambaClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_multiple_runs(model_type='nmpg', num_runs=5, device='cuda', permuted=False,
                      epochs=50, batch_size=32, lr=1e-3, weight_decay=1e-4, hidden_dim=32,
                      num_layers=1, data_dir='./data', save_dir='./checkpoints',
                      input_mode='pixel_by_pixel', noise_std=0.1, pad_length=1000):
    """
    运行多次实验并报告统计结果

    Args:
        model_type: 模型类型 ('nmpg', 'lstm', 'indrnn', 'ltc', 'cfc', etc.)
        num_runs: 实验次数
        device: 设备
        permuted: 是否使用 Permuted CIFAR-10
        epochs: 训练轮数
        batch_size: 批大小
        lr: 学习率
        hidden_dim: 隐藏层维度
        num_layers: 层数
        data_dir: 数据目录
        save_dir: 保存目录
        input_mode: 输入模式 ('pixel_by_pixel' 或 'noise_padded')
        noise_std: 噪声标准差 (仅用于noise_padded模式)
        pad_length: noise_padded模式的总序列长度

    Returns:
        dict: 统计结果
    """
    # 创建数据加载器（所有runs共享相同的数据划分）
    print(f"Loading data (input_mode={input_mode}, permuted={permuted})...")
    (train_loader, val_loader, test_loader), data_input_dim, data_output_dim = create_data_loaders(
        batch_size=batch_size,
        data_dir=data_dir,
        permuted=permuted,
        input_mode=input_mode,
        noise_std=noise_std,
        pad_length=pad_length
    )
    input_dim = data_input_dim
    output_dim = data_output_dim

    # 打印数据集信息
    data_sample, _ = next(iter(train_loader))
    print(f"Data shape: {data_sample.shape}")
    print(f"Sequence length: {data_sample.shape[1]}")
    print(f"Input dimension: {input_dim}")
    print(f"Output dimension: {output_dim}")

    results = []

    print(f"\n{'='*60}")
    print(f"Running {num_runs} experiments for {model_type.upper()}")
    print(f"{'='*60}\n")

    for run in range(num_runs):
        # 设置随机种子
        torch.manual_seed(run)
        np.random.seed(run)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(run)

        print(f"\n--- Run {run + 1}/{num_runs} (seed={run}) ---")

        # 创建模型
        model = get_model(
            model_type=model_type,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            device=device
        )

        # 训练
        result = train_single_run(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
            save_dir=os.path.join(save_dir, model_type),
            model_name=model_type,
            seed=run
        )
        results.append(result)

    # 计算统计量
    test_accs = [r['test_acc'] for r in results]
    val_accs = [r['best_val_acc'] for r in results]

    mean_test = np.mean(test_accs)
    std_test = np.std(test_accs)
    mean_val = np.mean(val_accs)
    std_val = np.std(val_accs)

    print(f"\n{'='*60}")
    print(f"{model_type.upper()} Results over {num_runs} runs:")
    print(f"{'='*60}")
    print(f"Test Accuracy: {mean_test:.2f}% ± {std_test:.2f}%")
    print(f"Best Val Accuracy: {mean_val:.2f}% ± {std_val:.2f}%")
    print(f"Parameters: {results[0]['total_params']:,}")
    print(f"Slow Variables: {results[0]['slow_vars']}")

    return {
        'model_type': model_type,
        'num_runs': num_runs,
        'mean_test_acc': mean_test,
        'std_test_acc': std_test,
        'mean_val_acc': mean_val,
        'std_val_acc': std_val,
        'total_params': results[0]['total_params'],
        'slow_vars': results[0]['slow_vars'],
        'all_results': results
    }


def save_results(all_results, results_file):
    """保存结果到JSON文件"""
    # 转换numpy类型为python类型以便JSON序列化
    def convert_to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        return obj

    serializable_results = {}
    for key, value in all_results.items():
        serializable_results[key] = json.loads(
            json.dumps(value, default=convert_to_serializable)
        )

    with open(results_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\nResults saved to {results_file}")


def print_comparison_table(all_results):
    """打印对比表格"""
    if len(all_results) < 2:
        return

    print(f"\n{'='*70}")
    print("Comparison Table:")
    print(f"{'='*70}")
    print(f"{'Model':<10} {'Test Acc':<20} {'Val Acc':<20} {'Params':<15}")
    print(f"{'-'*70}")

    for model_name, results in all_results.items():
        print(f"{model_name.upper():<10} "
              f"{results['mean_test_acc']:.2f}% ± {results['std_test_acc']:.2f}%   "
              f"{results['mean_val_acc']:.2f}% ± {results['std_val_acc']:.2f}%   "
              f"{results['total_params']:,}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='CIFAR-10 Sequential Experiment')
    parser.add_argument('--model', type=str, default='nmpg',
                        choices=['nmpg', 's4', 'mamba'],
                        help='Model type')
    parser.add_argument('--input_mode', type=str, default='noise_padded',
                        choices=['pixel_by_pixel', 'row_by_row', 'noise_padded'],
                        help='Input mode')
    parser.add_argument('--noise_std', type=float, default=0.1,
                        help='Noise standard deviation for noise_padded mode')
    parser.add_argument('--pad_length', type=int, default=1000,
                        help='Total sequence length for noise_padded mode')
    parser.add_argument('--permuted', action='store_true',
                        help='Use Permuted CIFAR-10')
    parser.add_argument('--num_runs', type=int, default=5,
                        help='Number of experimental runs')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=1,
                        help='Number of layers')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Data directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Checkpoint directory')

    args = parser.parse_args()

    results = run_multiple_runs(
        model_type=args.model,
        num_runs=args.num_runs,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        permuted=args.permuted,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        input_mode=args.input_mode,
        noise_std=args.noise_std,
        pad_length=args.pad_length
    )

    # 保存结果
    model_suffix = f"{args.model}_{args.input_mode}"
    if args.permuted:
        model_suffix += "_permuted"
    results_file = f'./{model_suffix}_results.json'
    save_results(results, results_file)
