"""
实验 2：向量化——让计算逃离 GIL
================================
Python 循环 vs NumPy 向量化，在多线程场景下的性能差异。
核心原因：NumPy 内置运算在 C 层执行时会调用 Py_BEGIN_ALLOW_THREADS 释放 GIL，
         多个线程可以真正并行地跑 C 代码。

运行方式：
    python 02_vectorization.py
"""

import threading
import time
import numpy as np


N = 5_000_000   # 数组大小
THREADS = 4     # 并发线程数


# ──────────────────────────────────────────────
# 任务定义
# ──────────────────────────────────────────────

def python_sum(arr: list) -> float:
    """用纯 Python 循环累加，每一步都在执行 Python 字节码，GIL 全程持有。"""
    total = 0.0
    for x in arr:
        total += x
    return total


def numpy_sum(arr: np.ndarray) -> float:
    """调用 np.sum()，计算在 C 层执行，进入时释放 GIL，多线程可并行。"""
    return np.sum(arr)


# ──────────────────────────────────────────────
# 通用计时工具
# ──────────────────────────────────────────────

def run_single(func, arg):
    """顺序执行 THREADS 次，模拟单线程工作量。"""
    t0 = time.perf_counter()
    for _ in range(THREADS):
        func(arg)
    return time.perf_counter() - t0


def run_multi(func, arg):
    """用 THREADS 个线程并发执行，总工作量与单线程相同。"""
    threads = [threading.Thread(target=func, args=(arg,)) for _ in range(THREADS)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 实验
# ──────────────────────────────────────────────

def main():
    # 准备数据：Python list 给 python_sum，numpy array 给 numpy_sum
    py_data = list(range(N))
    np_data = np.arange(N, dtype=np.float64)

    print(f"数组大小：{N:,}，线程数：{THREADS}\n")

    # --- Python 循环 ---
    py_single = run_single(python_sum, py_data)
    py_multi  = run_multi(python_sum, py_data)
    print("=== 纯 Python 循环（sum）===")
    print(f"  单线程：{py_single:.2f}s")
    print(f"  多线程：{py_multi:.2f}s")
    print(f"  加速比：{py_single / py_multi:.2f}x  ← 接近 1x，GIL 使多线程无效")
    print()

    # --- NumPy 向量化 ---
    np_single = run_single(numpy_sum, np_data)
    np_multi  = run_multi(numpy_sum, np_data)
    print("=== NumPy 向量化（np.sum）===")
    print(f"  单线程：{np_single:.2f}s")
    print(f"  多线程：{np_multi:.2f}s")
    print(f"  加速比：{np_single / np_multi:.2f}x  ← 接近 {THREADS}x，GIL 已释放，真正并行")
    print()

    print("结论：NumPy 向量化不只是"更快的循环"，它让计算逃离了 GIL 的管辖范围。")


if __name__ == "__main__":
    main()
