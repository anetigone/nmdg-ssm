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
from trainer import train_single_run



def get_model(model_type, input_dim, hidden_dim, output_dim, num_layers, device):
    """
    获取模型实例

    Args:
        model_type: 模型类型 ('nmpg' or 'lstm')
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
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_multiple_runs(model_type='nmpg', num_runs=5, device='cuda', permuted=False,
                      epochs=50, batch_size=32, lr=1e-3, input_dim=1, hidden_dim=32, output_dim=10, num_layers=1,
                      data_dir='./data', save_dir='./checkpoints'):
    """
    运行多次实验并报告统计结果

    Args:
        model_type: 模型类型 ('nmpg' or 'lstm')
        num_runs: 实验次数
        device: 设备
        epochs: 训练轮数
        batch_size: 批大小
        lr: 学习率
        hidden_dim: 隐藏层维度
        data_dir: 数据目录
        save_dir: 保存目录

    Returns:
        dict: 统计结果
    """
    # 创建数据加载器（所有runs共享相同的数据划分）
    print("Loading data...")
    train_loader, val_loader, test_loader = create_data_loaders(
        batch_size=batch_size,
        data_dir=data_dir,
        permuted=permuted,
        stride=input_dim,
    )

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
            device=device,
            save_dir=os.path.join(save_dir, model_type),
            model_name=model_type,
            seed=run
        )
        save_results(result, os.path.join(save_dir, model_type, f'{model_type}_run{run}.json'))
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
    parser = argparse.ArgumentParser(description='Sequential MNIST Experiment') 
    parser.add_argument('--model', type=str, default='nmpg',choices=['nmpg', 'lstm', 'indrnn', 'ltc', 'cfc', 'ctrnn', 'ctgru', 'neuralode', 'cornn', 'antisym', 'lipschitz'])
    parser.add_argument('--permuted', action='store_true', default=False, help='Use permuted data')
    parser.add_argument('--hidden_dim', type=int, default=32, help='Hidden dimension (fixed per protocol)')
    parser.add_argument('--input_dim', type=int, default=1, help='Input dimension')
    parser.add_argument('--num_layers', type=int, default=1, help='Number of layers (fixed per protocol)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    args = parser.parse_args()
    model_type = args.model
    results = run_multiple_runs(
        model_type=model_type,
        num_runs=1,
        device='cuda',
        permuted=args.permuted,
        epochs=args.epochs,
        batch_size=256,
        lr=1e-3,
        input_dim=args.input_dim,
        output_dim=10,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        data_dir='./data',
        save_dir='./checkpoints'
    )

    save_results(results, f'./{model_type}_results.json')