"""
实验 1：用数据证明 GIL 的存在
==============================
对比 CPU 密集型 vs IO 密集型任务在多线程下的表现，
直观展示 GIL 对 CPU 任务的拖累，以及 IO 任务为何不受影响。

运行方式：
    python 01_proof_of_gil.py
"""

import threading
import time
import urllib.request


# ──────────────────────────────────────────────
# Part 1：CPU 密集型任务 —— 计算质数
# ──────────────────────────────────────────────

def count_primes(n: int) -> int:
    """暴力判断 [2, n) 内有多少个质数，纯 Python 循环，受 GIL 严格限制。"""
    count = 0
    for num in range(2, n):
        is_prime = True
        for divisor in range(2, int(num**0.5) + 1):
            if num % divisor == 0:
                is_prime = False
                break
        if is_prime:
            count += 1
    return count


def run_cpu_experiment():
    N = 50_000      # 每次任务的规模
    REPEAT = 4      # 重复次数（模拟 4 个独立任务）

    # 单线程：顺序执行 4 次
    t0 = time.perf_counter()
    for _ in range(REPEAT):
        count_primes(N)
    single_time = time.perf_counter() - t0

    # 多线程：4 个线程同时执行
    threads = [threading.Thread(target=count_primes, args=(N,)) for _ in range(REPEAT)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    multi_time = time.perf_counter() - t0

    print("=== CPU 密集型任务（质数计算）===")
    print(f"  单线程耗时：{single_time:.2f}s")
    print(f"  多线程耗时：{multi_time:.2f}s  （{REPEAT} 个线程）")
    print(f"  加速比：{single_time / multi_time:.2f}x  ← 理想应为 {REPEAT}x，实际接近 1x")
    print()


# ──────────────────────────────────────────────
# Part 2：IO 密集型任务 —— 网络请求
# 使用 httpbin.org/delay/1，每次请求会在服务端等待 1 秒后返回。
# 等待期间线程释放 GIL，所以多线程可以真正并发。
# ──────────────────────────────────────────────

def fetch_url(url: str):
    """发起一次 HTTP GET 请求，等待返回。IO 等待期间 GIL 会被释放。"""
    with urllib.request.urlopen(url, timeout=10) as resp:
        resp.read()


def run_io_experiment():
    # 使用 httpbin 的延迟接口，每次约耗时 1 秒
    URL = "https://httpbin.org/delay/1"
    REPEAT = 4

    # 单线程：顺序发 4 次请求，约 4 秒
    t0 = time.perf_counter()
    for _ in range(REPEAT):
        fetch_url(URL)
    single_time = time.perf_counter() - t0

    # 多线程：4 个线程并发发请求，约 1 秒
    threads = [threading.Thread(target=fetch_url, args=(URL,)) for _ in range(REPEAT)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    multi_time = time.perf_counter() - t0

    print("=== IO 密集型任务（HTTP 请求，每次约 1 秒）===")
    print(f"  单线程耗时：{single_time:.2f}s")
    print(f"  多线程耗时：{multi_time:.2f}s  （{REPEAT} 个线程）")
    print(f"  加速比：{single_time / multi_time:.2f}x  ← 接近 {REPEAT}x，GIL 无影响")
    print()


if __name__ == "__main__":
    run_cpu_experiment()

    print("（IO 实验需要网络连接，依赖 httpbin.org，约 8 秒）")
    answer = input("是否运行 IO 实验？[y/N] ").strip().lower()
    if answer == "y":
        run_io_experiment()
