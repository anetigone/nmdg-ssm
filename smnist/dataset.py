import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms


class SequentialMNIST(Dataset):
    """
    Sequential / Permuted MNIST Dataset
    将28x28图像展平为长度784的像素序列，可选加入固定的随机排列(Permuted MNIST)
    """
    def __init__(self, root='./data', train=True, download=False, permuted=False, stride=1):
        """
        Args:
            root: 数据目录
            train: True=训练集, False=测试集
            download: 是否下载（默认False，使用已转换的数据）
            permuted: 是否使用 Permuted MNIST 模式（打乱像素序列）
            stride: 步长，1=逐像素，28=按行输入
        """
        self.stride = stride

        # 加载原始MNIST数据集
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        mnist = datasets.MNIST(
            root=root,
            train=train,
            download=download,
            transform=transform
        )

        # 在init中预处理所有数据
        self.data = []
        self.labels = []

        # 预计算打乱索引（如果需要）
        if permuted:
            g = torch.Generator()
            g.manual_seed(923)
            permute_idx = torch.randperm(784, generator=g)
        else:
            permute_idx = None

        # 预处理所有样本
        for img, label in mnist:
            # 展平图像
            img_flat = img.squeeze().view(-1)  # [784]

            # 如果需要打乱
            if permuted:
                img_flat = img_flat[permute_idx]

            # 根据步长重塑为序列格式
            seq_len = 784 // self.stride
            img_seq = img_flat.view(seq_len, self.stride)

            self.data.append(img_seq)
            self.labels.append(label)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def create_data_loaders(batch_size=32, num_workers=0, data_dir='./data', permuted=False, stride=1):
    """
    创建数据加载器，遵循训练/验证/测试划分比例

    Args:
        batch_size: 批大小
        num_workers: 数据加载线程数
        data_dir: 数据保存目录
        permuted: 是否开启 Permuted MNIST
        stride: 步长，1=逐像素，28=按行输入

    Returns:
        train_loader, val_loader, test_loader
    """
    # 传递 permuted 和 stride 参数给 Dataset
    full_train_dataset = SequentialMNIST(root=data_dir, train=True, permuted=permuted, stride=stride)
    test_dataset = SequentialMNIST(root=data_dir, train=False, permuted=permuted, stride=stride)

    # 计算划分数量
    total_train = len(full_train_dataset)
    train_size = int(0.8 * total_train)  # 60000 * 0.8 = 48000
    val_size = total_train - train_size  # 60000 - 48000 = 12000

    # 随机划分 (固定种子保证可复现)
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试普通的 Sequential MNIST (stride=1)
    print("--- Testing Sequential MNIST (stride=1, 逐像素) ---")
    train_loader_seq, _, _ = create_data_loaders(batch_size=4, permuted=False, stride=1)
    data_seq, _ = next(iter(train_loader_seq))
    print(f"Seq Data shape: {data_seq.shape}")  # [4, 784, 1]
    print(f"单个样本shape: {data_seq[0].shape}")  # [784, 1]

    # 测试按行输入 (stride=28)
    print("\n--- Testing Sequential MNIST (stride=28, 按行输入) ---")
    train_loader_row, _, _ = create_data_loaders(batch_size=4, permuted=False, stride=28)
    data_row, _ = next(iter(train_loader_row))
    print(f"Row Data shape: {data_row.shape}")  # [4, 28, 28] - 每行作为一个时间步
    print(f"单个样本shape: {data_row[0].shape}")  # [28, 28]

    # 测试 Permuted MNIST (stride=1)
    print("\n--- Testing Permuted MNIST (stride=1) ---")
    train_loader_perm, _, _ = create_data_loaders(batch_size=4, permuted=True, stride=1)
    data_perm, _ = next(iter(train_loader_perm))
    print(f"Perm Data shape: {data_perm.shape}")  # [4, 784, 1]

    # 测试 Permuted MNIST 按行输入 (stride=28)
    print("\n--- Testing Permuted MNIST (stride=28, 按行输入) ---")
    train_loader_perm_row, _, _ = create_data_loaders(batch_size=4, permuted=True, stride=28)
    data_perm_row, _ = next(iter(train_loader_perm_row))
    print(f"Perm Row Data shape: {data_perm_row.shape}")  # [4, 28, 28]

    # 验证是否真的被打乱了
    print(f"\nFirst 5 pixels (Seq):  {data_seq[0, :5, 0].tolist()}")
    print(f"First 5 pixels (Perm): {data_perm[0, :5, 0].tolist()}")

    # 验证按行输入的数据格式
    print(f"\n第一行数据 (Row): {data_row[0, 0, :].tolist()[:5]}...")
    print(f"第一行数据 (Perm Row): {data_perm_row[0, 0, :].tolist()[:5]}...")
