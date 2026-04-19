"""
实验 4（深度学习）：DataLoader num_workers 对数据加载速度的影响
================================================================
PyTorch DataLoader 的 num_workers 参数本质上是 multiprocessing：
每个 worker 是一个独立子进程，有独立的 GIL，可以并行预处理数据。

本实验模拟一个带有耗时预处理的 Dataset（随机 resize + normalize），
对比 num_workers=0（主进程单线程）和 num_workers>0 的加载速度。

依赖：
    pip install torch torchvision

运行方式：
    python 01_dataloader_workers.py
"""

import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────
# 模拟一个耗时的图像 Dataset
# ──────────────────────────────────────────────

class FakeImageDataset(Dataset):
    """
    生成随机图像数据，并在 __getitem__ 中模拟耗时的预处理操作。
    这里用 numpy 随机操作来模拟 resize / augmentation 等 CPU 计算，
    这类操作在实际项目中非常常见（torchvision.transforms）。
    """

    def __init__(self, size: int = 2000, image_hw: int = 256):
        self.size = size
        self.image_hw = image_hw
        # 预先生成原始数据（模拟从磁盘 load 进来的图像）
        self.data = np.random.randint(0, 256, (size, 3, image_hw, image_hw), dtype=np.uint8)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        img = self.data[idx].astype(np.float32)

        # 模拟耗时预处理：
        # 1. 随机水平翻转
        if np.random.rand() > 0.5:
            img = img[:, :, ::-1].copy()

        # 2. 归一化到 [0, 1]
        img = img / 255.0

        # 3. 标准化（ImageNet 均值/方差）
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        img = (img - mean) / std

        # 4. 模拟一个稍重的计算（特征增强等）
        img = np.clip(img * 1.1 + np.random.normal(0, 0.01, img.shape), -3, 3)

        return torch.from_numpy(img.copy()), idx % 10   # 返回 (图像, 伪标签)


# ──────────────────────────────────────────────
# 实验：遍历一轮 DataLoader，统计耗时
# ──────────────────────────────────────────────

def benchmark_dataloader(num_workers: int, dataset: Dataset, batch_size: int = 32) -> float:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        # pin_memory=True 可以加速 CPU→GPU 传输，这里不涉及 GPU 所以关掉
        pin_memory=False,
        # prefetch_factor 控制每个 worker 预取的 batch 数（num_workers>0 时有效）
        prefetch_factor=2 if num_workers > 0 else None,
    )

    t0 = time.perf_counter()
    for batch_imgs, batch_labels in loader:
        # 模拟训练循环中简单的 forward（不真正训练，只测加载速度）
        _ = batch_imgs.mean()
    return time.perf_counter() - t0


def main():
    DATASET_SIZE = 2000
    BATCH_SIZE   = 32

    print(f"数据集大小：{DATASET_SIZE} 张图像（256×256），batch_size={BATCH_SIZE}\n")
    dataset = FakeImageDataset(size=DATASET_SIZE)

    results = {}
    for nw in [0, 1, 2, 4]:
        elapsed = benchmark_dataloader(nw, dataset, BATCH_SIZE)
        results[nw] = elapsed
        label = "（主进程，受 GIL 限制）" if nw == 0 else f"（{nw} 个子进程，各有独立 GIL）"
        print(f"  num_workers={nw}：{elapsed:.2f}s  {label}")

    print()
    base = results[0]
    print("加速比（相对 num_workers=0）：")
    for nw, t in results.items():
        if nw > 0:
            print(f"  num_workers={nw}：{base/t:.2f}x")

    print()
    print("关键结论：")
    print("  - num_workers=0：所有预处理在主进程执行，GIL 使其无法利用多核")
    print("  - num_workers>0：每个 worker 是独立进程，预处理真正并行，GPU 训练不被数据加载卡住")
    print("  - 并非越大越好：进程间数据传输有代价，通常 num_workers = CPU 核数 / 2 是合理起点")


if __name__ == "__main__":
    main()
