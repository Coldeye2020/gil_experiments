"""
实验 13（自定义算子）：四种方案横向对比
========================================
统一在同一脚本中对比所有方案的单线程性能：
  - 纯 Python 循环
  - Numba JIT（nogil=True）
  - Cython（with nogil）
  - pybind11 C++（gil_scoped_release）

注意：运行此脚本前需先完成 Cython 和 pybind11 的编译：
    python setup_cython.py build_ext --inplace
    python 12_pybind11_ema.py  （会自动编译 pybind11 部分）

运行方式：
    python 13_comparison.py
"""

import os
import sys
import time
import threading
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
sys.path.insert(0, script_dir)

N = 1_000_000
PERIOD = 20
THREADS = 4


# ──────────────────────────────────────────────
# 加载各模块
# ──────────────────────────────────────────────

# Numba
try:
    from numba import jit

    @jit(nopython=True, nogil=True)
    def ema_numba(close, period):
        a = 2.0 / (period + 1)
        result = np.empty(len(close))
        result[0] = close[0]
        for i in range(1, len(close)):
            result[i] = a * close[i] + (1 - a) * result[i - 1]
        return result

    NUMBA_OK = True
except ImportError:
    NUMBA_OK = False

# Cython
try:
    import ema_cython
    CYTHON_OK = True
except ImportError:
    CYTHON_OK = False

# pybind11
try:
    import ema_cpp
    PYBIND11_OK = True
except ImportError:
    PYBIND11_OK = False


# ──────────────────────────────────────────────
# Python 基准
# ──────────────────────────────────────────────

def ema_python(close: np.ndarray, period: int) -> np.ndarray:
    a = 2.0 / (period + 1)
    result = np.empty(len(close))
    result[0] = close[0]
    for i in range(1, len(close)):
        result[i] = a * close[i] + (1 - a) * result[i - 1]
    return result


def bench(func, data, period, repeat=5):
    """多次运行取最小值，减少系统噪声。"""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        func(data, period)
        times.append(time.perf_counter() - t0)
    return min(times)


def bench_multi(func, data, period, n_threads=THREADS):
    threads = [threading.Thread(target=func, args=(data, period))
               for _ in range(n_threads)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return time.perf_counter() - t0


def main():
    close = np.random.rand(N).astype(np.float64) * 100 + 50

    print(f"EMA(period={PERIOD}) 递推，数组长度 {N:,}")
    print(f"单线程：每种方案运行 5 次取最小值")
    print(f"多线程：{THREADS} 个线程同时执行\n")

    results = {}

    # Python
    t_py = bench(ema_python, close, PERIOD)
    t_py_m = bench_multi(ema_python, close, PERIOD)
    results["Python"] = (t_py, t_py_m)

    # Numba（预热）
    if NUMBA_OK:
        ema_numba(close[:100], PERIOD)   # 触发编译
        t_nb = bench(ema_numba, close, PERIOD)
        t_nb_m = bench_multi(ema_numba, close, PERIOD)
        results["Numba (nogil=True)"] = (t_nb, t_nb_m)

    # Cython
    if CYTHON_OK:
        t_cy = bench(ema_cython.fast_ema_nogil, close, PERIOD)
        t_cy_m = bench_multi(ema_cython.fast_ema_nogil, close, PERIOD)
        results["Cython (with nogil)"] = (t_cy, t_cy_m)

    # pybind11
    if PYBIND11_OK:
        t_pb = bench(ema_cpp.fast_ema_nogil, close, PERIOD)
        t_pb_m = bench_multi(ema_cpp.fast_ema_nogil, close, PERIOD)
        results["pybind11 (gil_scoped_release)"] = (t_pb, t_pb_m)

    # ── 打印汇总表 ──
    py_single = results["Python"][0]

    print(f"{'方案':<35} {'单线程(s)':>10} {'vs Python':>10} {'多线程(s)':>10} {'多线程加速':>10}")
    print("-" * 80)
    for name, (t_s, t_m) in results.items():
        speedup_vs_py = py_single / t_s
        multi_speedup = t_s * THREADS / t_m   # 理想多线程加速比
        print(f"{name:<35} {t_s:>10.4f} {speedup_vs_py:>9.1f}x {t_m:>10.4f} {multi_speedup:>9.1f}x")

    print()
    if not NUMBA_OK:
        print("⚠  Numba 未安装（pip install numba）")
    if not CYTHON_OK:
        print("⚠  Cython 未编译（python setup_cython.py build_ext --inplace）")
    if not PYBIND11_OK:
        print("⚠  pybind11 未编译（python 12_pybind11_ema.py）")


if __name__ == "__main__":
    main()
