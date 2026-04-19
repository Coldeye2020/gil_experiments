"""
实验 5（深度学习）：CPU 推理的并行策略对比
==========================================
在没有 GPU 的部署环境，批量推理跑在 CPU 上。
本实验对比四种策略在**小规模**和**大规模**任务下的表现：
  - 单线程串行（基准）
  - 多线程（PyTorch 算子在 C++ 层释放 GIL）
  - 多进程（ProcessPoolExecutor，绕开 GIL，但有启动开销）
  - 单进程大 batch（BLAS 内部多线程，通常最优）

关键结论提前说明：
  - 小规模任务（<100ms）：多进程启动开销 >> 任务本身，多进程反而最慢
  - 大规模任务（>1s）  ：进程启动开销可忽略，多进程才能发挥优势
  - 单进程大 batch 在两种场景下都是最优或次优，且代码最简单

依赖：
    pip install torch

运行方式：
    python 05_inference_parallelism.py
"""

import time
import threading
import concurrent.futures
import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# 模型定义
# ──────────────────────────────────────────────

class SmallMLP(nn.Module):
    """小模型：用于演示任务规模太小时多进程的开销问题。"""
    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class LargeMLP(nn.Module):
    """大模型：更宽更深，单次推理耗时更长，体现多进程的真实收益。"""
    def __init__(self, input_dim=1024, hidden_dim=4096, output_dim=512, n_layers=6):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


WORKERS = 4


# ──────────────────────────────────────────────
# 多进程的子进程推理函数（必须在模块顶层定义）
# ──────────────────────────────────────────────

# 小模型参数
_SMALL_INPUT  = 512
_SMALL_HIDDEN = 1024
_SMALL_OUTPUT = 10
_SMALL_BATCH  = 32

# 大模型参数
_LARGE_INPUT  = 1024
_LARGE_HIDDEN = 4096
_LARGE_OUTPUT = 512
_LARGE_BATCH  = 64
_LARGE_LAYERS = 6


def infer_small_batch(_):
    """子进程中重建小模型并推理一个 batch。"""
    model = SmallMLP(_SMALL_INPUT, _SMALL_HIDDEN, _SMALL_OUTPUT)
    model.eval()
    x = torch.randn(_SMALL_BATCH, _SMALL_INPUT)
    with torch.no_grad():
        return model(x).numpy()


def infer_large_batch(_):
    """子进程中重建大模型并推理一个 batch。"""
    model = LargeMLP(_LARGE_INPUT, _LARGE_HIDDEN, _LARGE_OUTPUT, _LARGE_LAYERS)
    model.eval()
    x = torch.randn(_LARGE_BATCH, _LARGE_INPUT)
    with torch.no_grad():
        return model(x).numpy()


# ──────────────────────────────────────────────
# 通用计时函数
# ──────────────────────────────────────────────

def run_serial(model, batch_size, input_dim, n_batches):
    model.eval()
    t0 = time.perf_counter()
    for _ in range(n_batches):
        x = torch.randn(batch_size, input_dim)
        with torch.no_grad():
            model(x)
    return time.perf_counter() - t0


def run_threaded(model, batch_size, input_dim, n_batches):
    model.eval()

    def infer():
        x = torch.randn(batch_size, input_dim)
        with torch.no_grad():
            model(x)

    threads = [threading.Thread(target=infer) for _ in range(n_batches)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return time.perf_counter() - t0


def run_multiprocess(infer_fn, n_batches):
    """
    多进程推理：每个子进程独立初始化模型并推理。
    注意：子进程每次都要重新 import torch + 初始化模型，
    这是主要的固定开销（约 0.5~2s，取决于机器）。
    """
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as executor:
        list(executor.map(infer_fn, range(n_batches)))
    return time.perf_counter() - t0


def run_large_batch(model, batch_size, input_dim, n_batches):
    """
    合并成单个大 batch 推理。
    PyTorch/BLAS 内部多线程，GIL 在 C++ 层释放，通常是最优方案。
    """
    model.eval()
    x = torch.randn(batch_size * n_batches, input_dim)
    t0 = time.perf_counter()
    with torch.no_grad():
        model(x)
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 实验 A：小规模任务（小模型 + 少量 batch）
# 目的：演示进程启动开销 >> 任务本身时多进程反而最慢
# ──────────────────────────────────────────────

def run_small_scale():
    N_BATCHES = 40
    print(f"【小规模】SmallMLP，{N_BATCHES} 个 batch（每 batch {_SMALL_BATCH} 条，dim={_SMALL_INPUT}）")
    model = SmallMLP(_SMALL_INPUT, _SMALL_HIDDEN, _SMALL_OUTPUT)

    t0 = run_serial(model, _SMALL_BATCH, _SMALL_INPUT, N_BATCHES)
    t1 = run_threaded(model, _SMALL_BATCH, _SMALL_INPUT, N_BATCHES)
    t2 = run_multiprocess(infer_small_batch, N_BATCHES)
    t3 = run_large_batch(model, _SMALL_BATCH, _SMALL_INPUT, N_BATCHES)

    print(f"  单线程串行：{t0:.3f}s  （基准）")
    print(f"  多线程    ：{t1:.3f}s  加速比 {t0/t1:.2f}x")
    print(f"  多进程    ：{t2:.3f}s  加速比 {t0/t2:.2f}x  ← 进程启动开销 >> 任务本身，反而最慢")
    print(f"  大 batch  ：{t3:.3f}s  加速比 {t0/t3:.2f}x")
    print()
    return t0, t1, t2, t3


# ──────────────────────────────────────────────
# 实验 B：大规模任务（大模型 + 大量 batch）
# 目的：进程启动开销可摊薄时，多进程才能体现真实收益
# ──────────────────────────────────────────────

def run_large_scale():
    N_BATCHES = 200
    print(f"【大规模】LargeMLP，{N_BATCHES} 个 batch（每 batch {_LARGE_BATCH} 条，dim={_LARGE_INPUT}，{_LARGE_LAYERS} 层 hidden={_LARGE_HIDDEN}）")
    model = LargeMLP(_LARGE_INPUT, _LARGE_HIDDEN, _LARGE_OUTPUT, _LARGE_LAYERS)

    t0 = run_serial(model, _LARGE_BATCH, _LARGE_INPUT, N_BATCHES)
    t1 = run_threaded(model, _LARGE_BATCH, _LARGE_INPUT, N_BATCHES)
    t2 = run_multiprocess(infer_large_batch, N_BATCHES)
    t3 = run_large_batch(model, _LARGE_BATCH, _LARGE_INPUT, N_BATCHES)

    print(f"  单线程串行：{t0:.3f}s  （基准）")
    print(f"  多线程    ：{t1:.3f}s  加速比 {t0/t1:.2f}x")
    print(f"  多进程    ：{t2:.3f}s  加速比 {t0/t2:.2f}x  ← 任务足够重，进程开销被摊薄")
    print(f"  大 batch  ：{t3:.3f}s  加速比 {t0/t3:.2f}x")
    print()
    return t0, t1, t2, t3


def main():
    print("=" * 60)
    print("实验目标：多进程推理在什么情况下才真正有效？")
    print("=" * 60)
    print()

    small = run_small_scale()
    large = run_large_scale()

    print("=" * 60)
    print("核心结论：")
    print(f"  小规模任务 - 多进程加速比：{small[0]/small[2]:.2f}x（进程启动开销淹没收益）")
    print(f"  大规模任务 - 多进程加速比：{large[0]/large[2]:.2f}x（开销被摊薄，真正并行）")
    print()
    print("  - 多进程有固定启动开销（~0.5~2s），任务总时间需远超此值才有意义")
    print("  - 大 batch 单进程推理在两种场景下都是最优或次优，且代码最简单")
    print("  - 多线程介于两者之间：PyTorch 算子释放 GIL 后有一定加速，但受内存带宽竞争限制")
    print("=" * 60)


if __name__ == "__main__":
    main()
