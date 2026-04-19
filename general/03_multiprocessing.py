"""
实验 3：multiprocessing —— 绕开而非打破 GIL
============================================
每个子进程拥有独立的 Python 解释器和独立的 GIL，
进程之间不共享内存，因此 CPU 密集型任务可以真正并行。

本实验对比：
  - 多线程（受 GIL 限制，无加速）
  - 多进程（每进程独立 GIL，接近线性加速）

运行方式：
    python 03_multiprocessing.py
"""

import threading
import multiprocessing
import time


# ──────────────────────────────────────────────
# CPU 密集型任务：计算 Collatz 序列的最大步数
# Collatz 猜想：n 为偶数则除以 2，奇数则乘 3 加 1，直到等于 1。
# 纯 Python 数值运算，GIL 全程持有。
# ──────────────────────────────────────────────

def max_collatz_steps(limit: int) -> int:
    """计算 [1, limit) 中 Collatz 序列最长的步数。"""
    def steps(n):
        count = 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            count += 1
        return count

    return max(steps(n) for n in range(1, limit))


LIMIT = 200_000   # 每个任务的规模
WORKERS = 4       # 并发数量


def run_threads():
    threads = [threading.Thread(target=max_collatz_steps, args=(LIMIT,))
               for _ in range(WORKERS)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


def run_processes():
    # multiprocessing.Pool 会为每个任务 fork 一个子进程，
    # 子进程有独立的 GIL，可在独立的 CPU 核上并行运行。
    with multiprocessing.Pool(processes=WORKERS) as pool:
        t0 = time.perf_counter()
        # starmap 传入参数列表，每个子进程跑一个任务
        pool.starmap(max_collatz_steps, [(LIMIT,)] * WORKERS)
        elapsed = time.perf_counter() - t0
    return elapsed


def run_single():
    t0 = time.perf_counter()
    for _ in range(WORKERS):
        max_collatz_steps(LIMIT)
    return time.perf_counter() - t0


if __name__ == "__main__":
    # multiprocessing 在 Windows/macOS 上需要 if __name__ == "__main__" 保护，
    # 否则子进程 import 主模块时会递归启动新进程。

    print(f"任务规模：计算 [1, {LIMIT:,}) 的 Collatz 最大步数，重复 {WORKERS} 次\n")

    print("单线程（基准）...")
    t_single = run_single()
    print(f"  耗时：{t_single:.2f}s\n")

    print("多线程...")
    t_thread = run_threads()
    print(f"  耗时：{t_thread:.2f}s，加速比：{t_single/t_thread:.2f}x  ← GIL 拖累，几乎无加速\n")

    print("多进程...")
    t_proc = run_processes()
    print(f"  耗时：{t_proc:.2f}s，加速比：{t_single/t_proc:.2f}x  ← 接近 {WORKERS}x 线性加速\n")

    print("注意事项：")
    print("  1. 多进程有启动开销（fork + import），任务太小时反而更慢")
    print("  2. 进程间传递数据需要 pickle 序列化，大数据对象有额外代价")
    print("  3. 子进程不能直接共享内存中的 Python 对象（需要用 Manager 或 shared_memory）")
