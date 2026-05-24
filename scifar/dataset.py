import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms


class SequentialCIFAR10(Dataset):
    """
    Sequential CIFAR-10 Dataset with different input modes

    支持三种输入模式:
    1. pixel_by_pixel: 逐像素输入，序列长度1024，每步输入1个RGB像素(3维)
    2. row_by_row: 按行输入，序列长度32，每步输入一行RGB像素(32*3=96维)
    3. noise_padded: 标准Noise-Padded CIFAR，前32步为图像行，后续补高斯噪声
    """
    def __init__(self, root='./data', train=True, download=True, permuted=False,
                 input_mode='pixel_by_pixel', noise_std=0.1, pad_length=1000):
        """
        Args:
            root: 数据目录
            train: True=训练集, False=测试集
            download: 是否下载
            permuted: 是否使用 Permuted CIFAR-10 模式（打乱像素序列）
            input_mode: 输入模式
                - 'pixel_by_pixel': 逐像素输入，序列长度1024，输入维度3
                - 'row_by_row': 按行输入，序列长度32，输入维度96
                - 'noise_padded': 前32步为图像行，补噪声到pad_length，输入维度96
            noise_std: 噪声标准差（用于noise_padded模式）
            pad_length: noise_padded模式的总序列长度，标准设置通常为1000
        """
        self.permuted = permuted
        self.input_mode = input_mode
        self.noise_std = noise_std
        self.pad_length = pad_length

        if input_mode == 'noise_padded' and pad_length < 32:
            raise ValueError("pad_length must be >= 32 for noise_padded CIFAR-10")

        # CIFAR-10的归一化参数
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

        cifar10 = datasets.CIFAR10(
            root=root,
            train=train,
            download=download,
            transform=transform
        )

        # 预计算打乱索引（如果需要）
        # CIFAR-10: 32x32x3 = 3072
        if permuted:
            g = torch.Generator()
            g.manual_seed(923)
            self.permute_idx = torch.randperm(1024, generator=g)
        else:
            self.permute_idx = None

        self.data = []
        self.labels = []
        for img, label in cifar10:
            if input_mode == 'pixel_by_pixel':
                # img: (3, 32, 32) -> (32, 32, 3) -> (1024, 3)
                img_rgb = img.permute(1, 2, 0).reshape(-1, 3)
                if self.permuted:
                    img_rgb = img_rgb[self.permute_idx]
                img_seq = img_rgb
            elif input_mode in ('row_by_row', 'noise_padded'):
                if self.permuted:
                    img_flat = img.reshape(-1)[self.permute_idx]
                    img_seq = img_flat.view(32, 96)
                else:
                    img_seq = img.permute(1, 2, 0).reshape(32, 96)
            else:
                raise ValueError(f"Unknown input_mode: {input_mode}")

            self.data.append(img_seq)
            self.labels.append(label)

        self.data = torch.stack(self.data)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return self.labels.numel()

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def make_noise_padded_collate_fn(pad_length=1000, noise_std=0.1):
    """Batch-wise noise padding: __getitem__ stays cheap, noise is generated once per batch."""
    def collate_fn(batch):
        image_rows, labels = zip(*batch)
        image_rows = torch.stack(image_rows)
        labels = torch.stack(labels)

        batch_size, image_steps, input_dim = image_rows.shape
        noise_steps = pad_length - image_steps
        if noise_steps < 0:
            raise ValueError(f"pad_length={pad_length} is shorter than image length={image_steps}")

        if noise_steps == 0:
            return image_rows, labels

        noise = torch.randn(batch_size, noise_steps, input_dim) * noise_std
        return torch.cat([image_rows, noise], dim=1), labels

    return collate_fn


def create_data_loaders(batch_size=32, num_workers=0, data_dir='./data', permuted=False,
                        input_mode='pixel_by_pixel', noise_std=0.1, pad_length=1000):
    """
    创建数据加载器，遵循训练/验证/测试划分比例

    Args:
        batch_size: 批大小
        num_workers: 数据加载线程数
        data_dir: 数据保存目录
        permuted: 是否开启 Permuted CIFAR-10
        input_mode: 输入模式 ('pixel_by_pixel' 或 'noise_padded')
        noise_std: 噪声标准差（仅用于noise_padded模式）
        pad_length: noise_padded模式的总序列长度

    Returns:
        (train_loader, val_loader, test_loader), input_dim, output_dim
    """
    # 传递 permuted 和 input_mode 参数给 Dataset
    full_train_dataset = SequentialCIFAR10(
        root=data_dir,
        train=True,
        permuted=permuted,
        input_mode=input_mode,
        noise_std=noise_std,
        pad_length=pad_length
    )
    test_dataset = SequentialCIFAR10(
        root=data_dir,
        train=False,
        permuted=permuted,
        input_mode=input_mode,
        noise_std=noise_std,
        pad_length=pad_length
    )

    # 计算划分数量
    total_train = len(full_train_dataset)
    train_size = int(0.8 * total_train)  # 50000 * 0.8 = 40000
    val_size = total_train - train_size  # 50000 - 40000 = 10000

    # 随机划分 (固定种子保证可复现)
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    collate_fn = make_noise_padded_collate_fn(pad_length, noise_std) if input_mode == 'noise_padded' else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    # 计算 input_dim 和 output_dim
    input_dim = full_train_dataset.data.shape[2]
    output_dim = 10  # CIFAR-10

    return (train_loader, val_loader, test_loader), input_dim, output_dim


if __name__ == "__main__":
    # 测试 Pixel-by-Pixel 模式
    print("="*60)
    print("Testing Pixel-by-Pixel Mode")
    print("="*60)
    train_loader_pbp, _, _ = create_data_loaders(
        batch_size=4,
        permuted=False,
        input_mode='pixel_by_pixel'
    )[0]
    data_pbp, _ = next(iter(train_loader_pbp))
    print(f"Pixel-by-Pixel Data shape: {data_pbp.shape}")  # [4, 1024, 3]
    print(f"单个样本shape: {data_pbp[0].shape}")  # [1024, 3]
    print(f"序列长度: {data_pbp.shape[1]}, 输入维度: {data_pbp.shape[2]}")

    # 测试 Noise Padded 模式
    print("\n" + "="*60)
    print("Testing Noise Padded Mode")
    print("="*60)
    train_loader_np, _, _ = create_data_loaders(
        batch_size=4,
        permuted=False,
        input_mode='noise_padded',
        noise_std=0.1
    )[0]
    data_np, _ = next(iter(train_loader_np))
    print(f"Noise Padded Data shape: {data_np.shape}")  # [4, 1000, 96]
    print(f"单个样本shape: {data_np[0].shape}")  # [1000, 96]
    print(f"序列长度: {data_np.shape[1]}, 输入维度: {data_np.shape[2]}")

    # 验证 noise padded 的数据格式（应该看到像素和噪声交替）
    print(f"\n前10个时间步 (应包含像素和噪声交替):")
    print(f"Noise Padded: {data_np[0, :10, 0].tolist()}")
    print(f"Pixel-by-Pixel: {data_pbp[0, :5, 0].tolist()}")

    # 测试 Permuted CIFAR-10 (Pixel-by-Pixel)
    print("\n" + "="*60)
    print("Testing Permuted CIFAR-10 (Pixel-by-Pixel)")
    print("="*60)
    train_loader_perm, _, _ = create_data_loaders(
        batch_size=4,
        permuted=True,
        input_mode='pixel_by_pixel'
    )[0]
    data_perm, _ = next(iter(train_loader_perm))
    print(f"Permuted Data shape: {data_perm.shape}")  # [4, 1024, 3]

    # 验证是否真的被打乱了
    print(f"\n前5个像素值对比:")
    print(f"Normal:  {data_pbp[0, :5, 0].tolist()}")
    print(f"Permuted: {data_perm[0, :5, 0].tolist()}")

    # 测试 Permuted CIFAR-10 (Noise Padded)
    print("\n" + "="*60)
    print("Testing Permuted CIFAR-10 (Noise Padded)")
    print("="*60)
    train_loader_perm_np, _, _ = create_data_loaders(
        batch_size=4,
        permuted=True,
        input_mode='noise_padded',
        noise_std=0.1
    )[0]
    data_perm_np, _ = next(iter(train_loader_perm_np))
    print(f"Permuted Noise Padded Data shape: {data_perm_np.shape}")  # [4, 1000, 96]

    # 测试数据集大小
    print("\n" + "="*60)
    print("Dataset Sizes")
    print("="*60)
    train_loader_np, val_loader_np, _ = create_data_loaders(
        batch_size=4,
        permuted=False,
        input_mode='noise_padded',
        noise_std=0.1
    )[0]
    print(f"训练集大小: {len(train_loader_np.dataset)}")
    print(f"验证集大小: {len(val_loader_np.dataset)}")
