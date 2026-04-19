"""
实验 4（深度学习）：DataLoader num_workers 对数据加载速度的影响
================================================================
PyTorch DataLoader 的 num_workers 参数本质上是 multiprocessing：
每个 worker 是一个独立子进程，有独立的 GIL，可以并行预处理数据。

【重要】为什么必须把数据存到磁盘再测？
---------------------------------------
如果数据全在内存（如 numpy array），num_workers 多进程方案反而会更慢：
  - 子进程无法共享主进程内存（fork + COW），需要通过 IPC 传递数据
  - 数据已经在内存里，多进程传输的开销反而超过了并行预处理的收益

真实场景中图像从磁盘读取（JPEG 解码 + augmentation 是 CPU 密集操作），
num_workers 才能发挥应有的并行加速效果。

本实验：
  1. 先将随机生成的图像以 .npy 格式保存到磁盘（模拟真实图像文件）
  2. Dataset.__getitem__ 从磁盘读文件，再做预处理
  3. 对比 num_workers=0/1/2/4 的加载速度

依赖：
    pip install torch numpy

运行方式：
    python 04_dataloader_workers.py
"""

import os
import time
import shutil
import tempfile
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────
# Step 1：将图像数据保存到磁盘
# ──────────────────────────────────────────────

def prepare_dataset_on_disk(size: int, image_hw: int, data_dir: str):
    """
    生成随机图像数据并保存为独立的 .npy 文件（每张图一个文件）。
    模拟真实项目中图像以文件形式存储在磁盘上的场景。
    """
    os.makedirs(data_dir, exist_ok=True)
    print(f"生成 {size} 张 {image_hw}×{image_hw} 图像并写入磁盘：{data_dir}")
    t0 = time.perf_counter()
    for i in range(size):
        img = np.random.randint(0, 256, (3, image_hw, image_hw), dtype=np.uint8)
        np.save(os.path.join(data_dir, f"{i:05d}.npy"), img)
    elapsed = time.perf_counter() - t0
    print(f"写入完成，耗时 {elapsed:.1f}s\n")


# ──────────────────────────────────────────────
# Step 2：从磁盘读取的 Dataset
# ──────────────────────────────────────────────

class DiskImageDataset(Dataset):
    """
    每次 __getitem__ 从磁盘读取一个 .npy 文件，并做 CPU 预处理。

    这才是 num_workers 有效的关键前提：
      - 磁盘读取是 IO 操作（GIL 在系统调用时会释放）
      - numpy 解码 + 数据增强是 CPU 计算（多进程可并行）
      - 两者都受益于 num_workers 的多进程并行
    """

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        # 收集所有文件路径
        self.files = sorted([
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith(".npy")
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # 从磁盘读取（IO 操作，GIL 释放）
        img = np.load(self.files[idx]).astype(np.float32)

        # CPU 预处理（在 worker 子进程中并行执行，独立 GIL）
        # 1. 随机水平翻转
        if np.random.rand() > 0.5:
            img = img[:, :, ::-1].copy()

        # 2. 归一化到 [0, 1]
        img = img / 255.0

        # 3. 标准化（ImageNet 均值/方差）
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        img = (img - mean) / std

        # 4. 模拟额外的增强计算（cutout / mixup 等场景）
        img = np.clip(img * 1.1 + np.random.normal(0, 0.01, img.shape).astype(np.float32), -3, 3)

        label = idx % 10
        return torch.from_numpy(img.copy()), label


# ──────────────────────────────────────────────
# Step 3：基准测试
# ──────────────────────────────────────────────

def benchmark_dataloader(num_workers: int, dataset: Dataset, batch_size: int = 32) -> float:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=False,
        prefetch_factor=2 if num_workers > 0 else None,
        # persistent_workers：worker 进程在 epoch 结束后不销毁，减少重启开销
        persistent_workers=True if num_workers > 0 else False,
    )

    # 预热一个 batch（让 worker 进程完成 fork + import）
    loader_iter = iter(loader)
    next(loader_iter)

    # 正式计时：遍历剩余所有 batch
    t0 = time.perf_counter()
    for batch_imgs, batch_labels in loader_iter:
        _ = batch_imgs.mean()   # 模拟 forward 中的简单操作
    return time.perf_counter() - t0


def main():
    DATASET_SIZE = 1000    # 图像数量（太多会写磁盘很慢，1000 张足够说明问题）
    IMAGE_HW     = 128     # 图像尺寸（128×128，比 256 小，减少磁盘空间）
    BATCH_SIZE   = 32

    # 使用临时目录存储图像，脚本结束后自动清理
    data_dir = os.path.join(tempfile.gettempdir(), "gil_fake_images")

    try:
        # 准备磁盘数据集
        prepare_dataset_on_disk(DATASET_SIZE, IMAGE_HW, data_dir)
        dataset = DiskImageDataset(data_dir)

        print(f"数据集：{DATASET_SIZE} 张 {IMAGE_HW}×{IMAGE_HW} 图像（从磁盘读取），batch_size={BATCH_SIZE}\n")

        results = {}
        for nw in [0, 1, 2, 4]:
            elapsed = benchmark_dataloader(nw, dataset, BATCH_SIZE)
            results[nw] = elapsed
            label = "主进程串行，受 GIL 限制" if nw == 0 else f"{nw} 个 worker 子进程，独立 GIL"
            print(f"  num_workers={nw}：{elapsed:.2f}s  （{label}）")

        print()
        base = results[0]
        print("加速比（相对 num_workers=0）：")
        for nw, t in results.items():
            if nw > 0:
                speedup = base / t
                print(f"  num_workers={nw}：{speedup:.2f}x")

        print()
        print("关键结论：")
        print("  - 数据在磁盘时，num_workers 真正发挥作用：")
        print("    主进程做 forward 的同时，worker 进程已在并行读盘+预处理下一批")
        print("  - num_workers=0（主进程串行）：读盘和预处理都在主线程，GPU 会空等数据")
        print("  - persistent_workers=True：避免每个 epoch 重建进程，进一步减少开销")
        print("  - 如果数据集本身在内存（如本脚本原始版本），多进程的 IPC 开销反而会拖慢速度")

    finally:
        # 清理临时目录
        if os.path.exists(data_dir):
            shutil.rmtree(data_dir)
            print(f"\n已清理临时数据目录：{data_dir}")


if __name__ == "__main__":
    main()
