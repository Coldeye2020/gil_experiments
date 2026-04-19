"""
实验 11（自定义算子）：Cython 加速
=====================================
Cython 是 pandas、scipy、scikit-learn 内部大量使用的性能优化方案。
它是 Python 的超集，通过添加静态类型注解（cdef）将 Python 代码编译为 C 扩展。

与 Numba（运行时 JIT）不同，Cython 在运行前编译，无首次调用延迟，
更适合作为库发布（用户无需安装 Numba）。

本实验用 EMA 递推对比：
  1. 纯 Python 循环（基准）
  2. Cython 编译版（cdef 静态类型）
  3. Cython + nogil 版（显式释放 GIL，多线程可真并行）

编译步骤（需提前运行）：
    pip install cython numpy
    python setup_cython.py build_ext --inplace

运行方式：
    python 11_cython_ema.py
"""

import threading
import time
import os
import sys
import numpy as np

# ──────────────────────────────────────────────
# 尝试导入编译好的 Cython 模块
# ──────────────────────────────────────────────

CYTHON_AVAILABLE = False

# 切换到脚本所在目录，确保能找到编译产物
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
sys.path.insert(0, script_dir)

try:
    import ema_cython
    CYTHON_AVAILABLE = True
    print("Cython 模块加载成功\n")
except ImportError:
    print("=" * 60)
    print("未找到编译好的 Cython 模块。")
    print("请先运行以下命令编译：")
    print("  cd", script_dir)
    print("  pip install cython numpy")
    print("  python setup_cython.py build_ext --inplace")
    print("=" * 60)
    print("\n仅运行 Python 基准部分\n")


N = 1_000_000
PERIOD = 20
THREADS = 4
alpha = 2.0 / (PERIOD + 1)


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


# ──────────────────────────────────────────────
# 计时工具
# ──────────────────────────────────────────────

def run_single(func, data, period, repeat=THREADS):
    t0 = time.perf_counter()
    for _ in range(repeat):
        func(data, period)
    return time.perf_counter() - t0


def run_multi(func, data, period, n_threads=THREADS):
    threads = [threading.Thread(target=func, args=(data, period))
               for _ in range(n_threads)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


def main():
    close = np.random.rand(N).astype(np.float64) * 100 + 50
    print(f"任务：EMA(period={PERIOD}) 递推，数组长度 {N:,}，重复 {THREADS} 次\n")

    # --- Python 基准 ---
    t_py_s = run_single(ema_python, close, PERIOD)
    t_py_m = run_multi(ema_python, close, PERIOD)
    print("纯 Python 循环")
    print(f"  单线程：{t_py_s:.3f}s  |  多线程：{t_py_m:.3f}s  |  多线程加速比：{t_py_s/t_py_m:.2f}x")
    print()

    if not CYTHON_AVAILABLE:
        return

    # --- Cython（有 GIL）---
    t_cy_s = run_single(ema_cython.fast_ema, close, PERIOD)
    t_cy_m = run_multi(ema_cython.fast_ema, close, PERIOD)
    print("Cython（cdef 静态类型，默认持有 GIL）")
    print(f"  单线程：{t_cy_s:.3f}s  |  多线程：{t_cy_m:.3f}s  |  多线程加速比：{t_cy_s/t_cy_m:.2f}x")
    print(f"  vs Python 单线程：{t_py_s/t_cy_s:.1f}x 加速")
    print()

    # --- Cython + nogil ---
    t_ng_s = run_single(ema_cython.fast_ema_nogil, close, PERIOD)
    t_ng_m = run_multi(ema_cython.fast_ema_nogil, close, PERIOD)
    print("Cython（with nogil 块，释放 GIL）")
    print(f"  单线程：{t_ng_s:.3f}s  |  多线程：{t_ng_m:.3f}s  |  多线程加速比：{t_ng_s/t_ng_m:.2f}x")
    print(f"  vs Python 单线程：{t_py_s/t_ng_s:.1f}x 加速（单线程）")
    print()

    print("结论：")
    print(f"  - Cython cdef 单线程已比 Python 快约 {t_py_s/t_cy_s:.0f}x（消除 Python 对象操作）")
    print(f"  - 默认 Cython 多线程加速比 {t_cy_s/t_cy_m:.2f}x（函数内部隐式持有 GIL）")
    print(f"  - with nogil 显式释放 GIL 后，多线程加速比 {t_ng_s/t_ng_m:.2f}x（真正并行）")
    print(f"  - Cython 是零运行时依赖的方案：编译为 .so 文件，用户无需安装额外库")


if __name__ == "__main__":
    main()
