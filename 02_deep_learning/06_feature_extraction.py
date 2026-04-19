"""
实验 6（深度学习）：大规模特征提取的并行策略
============================================
训练好模型后，对大量样本提取 embedding（图像检索、语义相似度）是常见需求。

本实验的核心问题：当预处理是 Python 循环时，GIL 会成为瓶颈。
正确做法是用 NumPy 向量化将预处理「批量化」，消除 Python 循环。

数据规模：
  - 50,000 个样本（模拟真实规模的特征提取任务）
  - 每个样本：2048 维向量（模拟 ResNet 特征图展平后的大小）
  - Encoder：3 层 MLP，hidden=2048，embed=256

本实验对比：
  1. 串行逐样本预处理（Python for 循环，基准）
  2. 多线程预处理（受 GIL 限制）
  3. 多进程预处理（ProcessPoolExecutor，绕开 GIL）
  4. NumPy 向量化批量预处理（最优）

依赖：
    pip install torch numpy

运行方式：
    python 06_feature_extraction.py
"""

import time
import threading
import concurrent.futures
import numpy as np
import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# 模型：较大的 Encoder，让推理本身有一定的计算量
# ──────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=2048, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


INPUT_DIM  = 2048    # 模拟 ResNet 最后一层特征展平
EMBED_DIM  = 256
N_SAMPLES  = 50_000  # 足够大，才能体现向量化优势
BATCH_SIZE = 256     # 推理 batch size
WORKERS    = 4


# ──────────────────────────────────────────────
# 预处理函数（Python 层版本，逐样本调用）
# 刻意做了几步计算，模拟真实的特征归一化流程
# ──────────────────────────────────────────────

def preprocess_one(raw: np.ndarray) -> torch.Tensor:
    """
    对单个样本做预处理：L2 归一化 + 随机 dropout + clip。
    每次调用都在执行 Python 字节码，GIL 全程持有。
    """
    feat = raw.astype(np.float32)
    # L2 归一化
    norm = np.linalg.norm(feat) + 1e-8
    feat = feat / norm
    # 模拟随机 feature dropout（训练时增强）
    mask = (np.random.rand(len(feat)) > 0.1).astype(np.float32)
    feat = feat * mask
    # clip 防止极端值
    feat = np.clip(feat, -5.0, 5.0)
    return torch.from_numpy(feat)


# ──────────────────────────────────────────────
# 策略 1：串行逐样本预处理（基准）
# ──────────────────────────────────────────────

def extract_serial(model: nn.Module, raw_data: np.ndarray):
    """
    最朴素的写法：for 循环逐样本预处理，然后 batch 推理。
    preprocess_one 在 Python 层执行，GIL 全程持有，无法利用多核。
    """
    model.eval()
    embeddings = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, N_SAMPLES, BATCH_SIZE):
            chunk = raw_data[i:i+BATCH_SIZE]
            # 逐样本预处理后 stack 成 batch —— Python 循环，GIL 持有
            batch = torch.stack([preprocess_one(x) for x in chunk])
            embeddings.append(model(batch))
    return time.perf_counter() - t0, torch.cat(embeddings)


# ──────────────────────────────────────────────
# 策略 2：多线程预处理 + 串行推理
# ──────────────────────────────────────────────

def extract_threaded(model: nn.Module, raw_data: np.ndarray):
    """
    多线程并行预处理所有 batch，然后主线程串行推理。
    预处理是 Python/NumPy 混合，GIL 限制了真正的并行度。
    """
    model.eval()
    n_batches = N_SAMPLES // BATCH_SIZE
    processed = [None] * n_batches

    def preprocess_batch(idx):
        start = idx * BATCH_SIZE
        chunk = raw_data[start:start+BATCH_SIZE]
        processed[idx] = torch.stack([preprocess_one(x) for x in chunk])

    t0 = time.perf_counter()
    threads = [threading.Thread(target=preprocess_batch, args=(i,)) for i in range(n_batches)]
    for t in threads: t.start()
    for t in threads: t.join()

    embeddings = []
    with torch.no_grad():
        for batch in processed:
            embeddings.append(model(batch))
    return time.perf_counter() - t0, torch.cat(embeddings)


# ──────────────────────────────────────────────
# 策略 3：多进程预处理（ProcessPoolExecutor）
# ──────────────────────────────────────────────

def _preprocess_chunk_proc(args):
    """
    子进程执行的预处理函数。
    每个 chunk 是一组样本的 numpy array，在独立进程中处理，无 GIL 竞争。
    返回 numpy array（可以被 pickle 序列化传回主进程）。
    """
    chunk_data, _ = args
    results = []
    for raw in chunk_data:
        feat = raw.astype(np.float32)
        norm = np.linalg.norm(feat) + 1e-8
        feat = feat / norm
        mask = (np.random.rand(len(feat)) > 0.1).astype(np.float32)
        feat = feat * mask
        feat = np.clip(feat, -5.0, 5.0)
        results.append(feat)
    return np.stack(results)


def extract_multiprocess(model: nn.Module, raw_data: np.ndarray):
    """
    多进程并行预处理，主进程批量推理。
    预处理完全绕开 GIL；代价是进程间需要 pickle 序列化 numpy 数组。
    """
    model.eval()
    chunks = [(raw_data[i:i+BATCH_SIZE], i) for i in range(0, N_SAMPLES, BATCH_SIZE)]

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as executor:
        processed_chunks = list(executor.map(_preprocess_chunk_proc, chunks))

    embeddings = []
    with torch.no_grad():
        for chunk_np in processed_chunks:
            batch = torch.from_numpy(chunk_np)
            embeddings.append(model(batch))
    return time.perf_counter() - t0, torch.cat(embeddings)


# ──────────────────────────────────────────────
# 策略 4：NumPy 向量化批量预处理（最优）
# ──────────────────────────────────────────────

def extract_vectorized(model: nn.Module, raw_data: np.ndarray):
    """
    关键思路：将 preprocess_one 的所有操作改写为对整个数组的矩阵运算。

    串行版本：
        for x in raw_data:          # Python 循环，N_SAMPLES 次
            feat = x / norm(x)      # 每次操作一个向量

    向量化版本：
        feat = raw_data / norm(raw_data, axis=1, keepdims=True)  # 一次操作整个矩阵

    NumPy 的 /、* 等广播操作在 C 层执行，GIL 释放，无 Python 循环。
    对于 50,000 × 2048 的矩阵，这个差距非常显著。
    """
    model.eval()
    t0 = time.perf_counter()

    # 整个数组一次性向量化预处理（无任何 Python 循环）
    feat = raw_data.astype(np.float32)

    # L2 归一化（axis=1 广播，操作整个矩阵）
    norms = np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8
    feat = feat / norms

    # 向量化 feature dropout（一次生成整个 mask 矩阵）
    mask = (np.random.rand(N_SAMPLES, INPUT_DIM) > 0.1).astype(np.float32)
    feat = feat * mask

    # clip
    feat = np.clip(feat, -5.0, 5.0)

    # 转为 tensor，分批推理
    all_tensors = torch.from_numpy(feat)
    embeddings = []
    with torch.no_grad():
        for i in range(0, N_SAMPLES, BATCH_SIZE):
            embeddings.append(model(all_tensors[i:i+BATCH_SIZE]))

    return time.perf_counter() - t0, torch.cat(embeddings)


def main():
    print(f"任务：对 {N_SAMPLES:,} 个样本（dim={INPUT_DIM}）提取 {EMBED_DIM}d embedding")
    print(f"      batch_size={BATCH_SIZE}，共 {N_SAMPLES//BATCH_SIZE} 个 batch\n")

    raw_data = np.random.randint(0, 256, (N_SAMPLES, INPUT_DIM), dtype=np.uint8)
    model = Encoder(INPUT_DIM, embed_dim=EMBED_DIM)

    t1, _ = extract_serial(model, raw_data)
    print(f"  串行逐样本预处理（基准）：{t1:.2f}s")

    t2, _ = extract_threaded(model, raw_data)
    print(f"  多线程预处理           ：{t2:.2f}s  加速比 {t1/t2:.2f}x  ← GIL 限制 Python 循环，提升有限")

    t3, _ = extract_multiprocess(model, raw_data)
    print(f"  多进程预处理           ：{t3:.2f}s  加速比 {t1/t3:.2f}x  ← 绕开 GIL，但 IPC 传数组有开销")

    t4, _ = extract_vectorized(model, raw_data)
    print(f"  NumPy 向量化批量       ：{t4:.2f}s  加速比 {t1/t4:.2f}x  ← 最优：消除 Python 循环 + GIL 在 C 层释放")

    print()
    print("向量化 vs 串行加速比拆解：")
    print(f"  预处理：Python 循环 {N_SAMPLES} 次 → NumPy 矩阵广播 1 次，差距在 10~100x 量级")
    print(f"  推理  ：两者都是 batch PyTorch forward，速度相同")
    print(f"  总加速：{t1/t4:.1f}x")


if __name__ == "__main__":
    main()
