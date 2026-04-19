"""
实验 5（深度学习）：CPU 推理的并行策略对比
==========================================
在没有 GPU 的部署环境（或 GPU 资源紧张时），模型推理跑在 CPU 上。
此时如果用多线程做批量推理，GIL 会成为瓶颈。

本实验对比三种策略：
  1. 多线程（受 GIL 限制）
  2. 多进程（ProcessPoolExecutor，绕开 GIL）
  3. 单进程批量推理（利用 PyTorch 自身的向量化，GIL 在 C++ 层释放）

依赖：
    pip install torch

运行方式：
    python 02_inference_parallelism.py
"""

import time
import threading
import concurrent.futures
import numpy as np
import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# 定义一个轻量 MLP 模型，用于 CPU 推理测试
# ──────────────────────────────────────────────

class SimpleMLP(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


INPUT_DIM  = 512
BATCH_SIZE = 32     # 每次推理的 batch size
N_BATCHES  = 40     # 总共推理的 batch 数量
WORKERS    = 4


# ──────────────────────────────────────────────
# 单次推理函数（子进程/线程中调用）
# ──────────────────────────────────────────────

def infer_one_batch(_):
    """
    对单个 batch 做推理。
    注意：在多进程场景中，模型需要在子进程内重新初始化，
    不能直接传递 nn.Module 对象（pickle 代价大且不安全）。
    """
    model = SimpleMLP()
    model.eval()
    x = torch.randn(BATCH_SIZE, INPUT_DIM)
    with torch.no_grad():
        return model(x).numpy()


# ──────────────────────────────────────────────
# 策略 1：多线程推理
# ──────────────────────────────────────────────

def run_threaded(model: nn.Module) -> float:
    """
    每个线程调用 model.forward()。
    PyTorch 的 C++ 算子在执行时会释放 GIL（与 NumPy 类似），
    但线程间共享模型权重存在竞争，且线程调度本身也有开销。
    """
    model.eval()

    def infer():
        x = torch.randn(BATCH_SIZE, INPUT_DIM)
        with torch.no_grad():
            model(x)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=infer) for _ in range(N_BATCHES)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 策略 2：多进程推理（ProcessPoolExecutor）
# ──────────────────────────────────────────────

def run_multiprocess() -> float:
    """
    每个子进程独立初始化模型并推理，完全绕开 GIL。
    代价：进程启动开销 + 模型在每个进程内各占一份内存。
    适合：无状态推理服务、批量离线推理。
    """
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as executor:
        list(executor.map(infer_one_batch, range(N_BATCHES)))
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 策略 3：单进程大 batch 推理
# ──────────────────────────────────────────────

def run_single_large_batch(model: nn.Module) -> float:
    """
    将所有 batch 合并成一个大 batch，一次性推理。
    PyTorch 内部用 BLAS/MKL 做矩阵乘法，天然多线程，GIL 在 C++ 层释放。
    在 CPU 推理场景下，这通常是最优方案。
    """
    model.eval()
    x = torch.randn(BATCH_SIZE * N_BATCHES, INPUT_DIM)
    t0 = time.perf_counter()
    with torch.no_grad():
        model(x)
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 策略 0：单线程串行基准
# ──────────────────────────────────────────────

def run_single_serial(model: nn.Module) -> float:
    model.eval()
    t0 = time.perf_counter()
    for _ in range(N_BATCHES):
        x = torch.randn(BATCH_SIZE, INPUT_DIM)
        with torch.no_grad():
            model(x)
    return time.perf_counter() - t0


def main():
    print(f"任务：对 {N_BATCHES} 个 batch（每 batch {BATCH_SIZE} 条，维度 {INPUT_DIM}）做 MLP 推理\n")

    model = SimpleMLP()

    t0 = run_single_serial(model)
    print(f"  单线程串行（基准）：{t0:.3f}s")

    t1 = run_threaded(model)
    print(f"  多线程（{N_BATCHES} 线程）：{t1:.3f}s，加速比：{t0/t1:.2f}x")

    t2 = run_multiprocess()
    print(f"  多进程（ProcessPoolExecutor，{WORKERS} workers）：{t2:.3f}s，加速比：{t0/t2:.2f}x")

    t3 = run_single_large_batch(model)
    print(f"  单进程大 batch：{t3:.3f}s，加速比：{t0/t3:.2f}x")

    print()
    print("结论：")
    print("  - 多线程在 PyTorch CPU 推理上效果有限（GIL + 内存竞争）")
    print("  - 多进程可以绕开 GIL，但有进程启动和内存开销")
    print("  - 单进程大 batch 往往是 CPU 推理最优解（充分利用 BLAS 内部多线程）")


if __name__ == "__main__":
    main()
