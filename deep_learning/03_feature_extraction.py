"""
实验 6（深度学习）：大规模特征提取的并行策略
============================================
训练好模型后，常见需求是对大量样本提取 embedding（特征向量），
例如图像检索、语义相似度计算等。

这类任务的特点：
  - 每个样本独立，天然可并行
  - 预处理（Python 层）和推理（C++ 层）混合
  - 数据量大时，加速效果显著

本实验对比：
  1. 串行提取（基准）
  2. 多线程提取（GIL 限制预处理部分）
  3. 多进程提取（ProcessPoolExecutor，绕开 GIL）
  4. 批量向量化提取（最优方案）

依赖：
    pip install torch numpy

运行方式：
    python 03_feature_extraction.py
"""

import time
import threading
import concurrent.futures
import numpy as np
import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# 模拟一个特征提取器（Encoder）
# ──────────────────────────────────────────────

class Encoder(nn.Module):
    """轻量 Encoder，将输入映射到固定维度的 embedding。"""
    def __init__(self, input_dim=784, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


INPUT_DIM  = 784    # 模拟 28×28 的展平图像（MNIST 尺寸）
EMBED_DIM  = 128
N_SAMPLES  = 2000   # 要提取特征的样本总数
BATCH_SIZE = 64
WORKERS    = 4


# ──────────────────────────────────────────────
# 预处理函数（Python 层，受 GIL 影响）
# ──────────────────────────────────────────────

def preprocess(raw: np.ndarray) -> torch.Tensor:
    """
    模拟典型的预处理流程：归一化 + 轻微数据增强。
    这部分是纯 Python/NumPy 操作，在多线程中受 GIL 影响。
    """
    img = raw.astype(np.float32) / 255.0
    # 模拟随机噪声增强
    img += np.random.normal(0, 0.01, img.shape).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    return torch.from_numpy(img)


# ──────────────────────────────────────────────
# 策略 1：串行提取（基准）
# ──────────────────────────────────────────────

def extract_serial(model, raw_data):
    model.eval()
    embeddings = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, N_SAMPLES, BATCH_SIZE):
            batch_raw = raw_data[i:i+BATCH_SIZE]
            # 逐样本预处理后堆叠（模拟常见写法）
            batch = torch.stack([preprocess(x) for x in batch_raw])
            emb = model(batch)
            embeddings.append(emb)
    elapsed = time.perf_counter() - t0
    return elapsed, torch.cat(embeddings)


# ──────────────────────────────────────────────
# 策略 2：多线程预处理 + 串行推理
# ──────────────────────────────────────────────

def extract_threaded_preprocess(model, raw_data):
    """
    用多线程并行做预处理，推理仍在主线程串行执行。
    预处理部分受 GIL 影响，加速效果有限；
    但若预处理含 IO（如从磁盘读图），多线程会有效。
    """
    model.eval()
    n_batches = N_SAMPLES // BATCH_SIZE
    processed_batches = [None] * n_batches

    def preprocess_batch(batch_idx):
        start = batch_idx * BATCH_SIZE
        end   = start + BATCH_SIZE
        batch_raw = raw_data[start:end]
        processed_batches[batch_idx] = torch.stack([preprocess(x) for x in batch_raw])

    t0 = time.perf_counter()
    # 多线程并行预处理所有 batch
    threads = [threading.Thread(target=preprocess_batch, args=(i,)) for i in range(n_batches)]
    for t in threads: t.start()
    for t in threads: t.join()

    # 主线程串行推理
    embeddings = []
    with torch.no_grad():
        for batch in processed_batches:
            embeddings.append(model(batch))

    elapsed = time.perf_counter() - t0
    return elapsed, torch.cat(embeddings)


# ──────────────────────────────────────────────
# 策略 3：多进程预处理（ProcessPoolExecutor）
# ──────────────────────────────────────────────

def _preprocess_chunk(args):
    """子进程中执行的预处理函数，需要独立 import。"""
    chunk, start_idx = args
    results = []
    for raw in chunk:
        img = raw.astype(np.float32) / 255.0
        img += np.random.normal(0, 0.01, img.shape).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)
        results.append(img)
    return np.stack(results)


def extract_multiprocess(model, raw_data):
    """
    用多进程并行预处理，然后主进程批量推理。
    预处理完全绕开 GIL，适合预处理 CPU 密集的场景。
    """
    model.eval()
    chunk_size = BATCH_SIZE
    chunks = [(raw_data[i:i+chunk_size], i) for i in range(0, N_SAMPLES, chunk_size)]

    t0 = time.perf_counter()

    # 多进程并行预处理
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as executor:
        processed = list(executor.map(_preprocess_chunk, chunks))

    # 主进程批量推理
    embeddings = []
    with torch.no_grad():
        for chunk_np in processed:
            batch = torch.from_numpy(chunk_np)
            embeddings.append(model(batch))

    elapsed = time.perf_counter() - t0
    return elapsed, torch.cat(embeddings)


# ──────────────────────────────────────────────
# 策略 4：向量化批量提取（最优）
# ──────────────────────────────────────────────

def extract_batched_vectorized(model, raw_data):
    """
    一次性将所有数据向量化预处理，再分批推理。
    预处理用 NumPy 广播完成（GIL 在 C 层释放），推理用 PyTorch 向量化。
    这是最简洁也最快的方案。
    """
    model.eval()
    t0 = time.perf_counter()

    # NumPy 向量化预处理：一次操作整个数组，无 Python 循环
    data_f32 = raw_data.astype(np.float32) / 255.0
    data_f32 = np.clip(data_f32 + np.random.normal(0, 0.01, data_f32.shape).astype(np.float32), 0, 1)
    all_tensors = torch.from_numpy(data_f32)

    # 分批推理
    embeddings = []
    with torch.no_grad():
        for i in range(0, N_SAMPLES, BATCH_SIZE):
            batch = all_tensors[i:i+BATCH_SIZE]
            embeddings.append(model(batch))

    elapsed = time.perf_counter() - t0
    return elapsed, torch.cat(embeddings)


def main():
    print(f"任务：对 {N_SAMPLES} 个样本提取 {EMBED_DIM}d embedding，batch_size={BATCH_SIZE}\n")

    # 生成模拟原始数据（uint8，模拟未预处理的图像像素值）
    raw_data = np.random.randint(0, 256, (N_SAMPLES, INPUT_DIM), dtype=np.uint8)
    model = Encoder(INPUT_DIM, EMBED_DIM)

    t1, _ = extract_serial(model, raw_data)
    print(f"  串行（基准）：{t1:.3f}s")

    t2, _ = extract_threaded_preprocess(model, raw_data)
    print(f"  多线程预处理：{t2:.3f}s，加速比：{t1/t2:.2f}x  ← GIL 限制，提升有限")

    t3, _ = extract_multiprocess(model, raw_data)
    print(f"  多进程预处理：{t3:.3f}s，加速比：{t1/t3:.2f}x  ← 绕开 GIL，预处理真并行")

    t4, _ = extract_batched_vectorized(model, raw_data)
    print(f"  向量化批量：  {t4:.3f}s，加速比：{t1/t4:.2f}x  ← 最优，消除 Python 循环")

    print()
    print("结论：")
    print("  - 多线程预处理受 GIL 限制，仅适合 IO 密集型预处理（如读磁盘）")
    print("  - 多进程绕开 GIL，但有进程间通信开销（传 numpy 数组）")
    print("  - 向量化最快：NumPy 广播 + PyTorch batch 推理，消除了所有 Python 循环")


if __name__ == "__main__":
    main()
