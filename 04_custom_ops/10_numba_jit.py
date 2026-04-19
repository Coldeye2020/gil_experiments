"""
实验 10（自定义算子）：Numba JIT 加速
======================================
EMA（指数加权移动平均）是量化金融中最常见的递推计算：

    EMA[i] = alpha * x[i] + (1 - alpha) * EMA[i-1]

由于每一步依赖前一步的结果，无法直接用 NumPy 广播向量化，
是典型的"受 GIL 影响的 Python 循环"场景。

Numba 的 @jit 装饰器将 Python 函数编译为 LLVM 机器码：
  - 单线程下速度接近 C
  - nogil=True 参数使编译后的函数在执行时释放 GIL，
    多线程可真正并行

本实验对比：
  1. 纯 Python 循环（基准）
  2. Numba JIT 单线程
  3. Numba JIT 多线程（nogil=True）

依赖：
    pip install numba numpy

运行方式：
    python 10_numba_jit.py
"""

import threading
import time
import numpy as np

try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("警告：未安装 numba，请运行 pip install numba")
    print("仅运行 Python 基准部分\n")


N = 1_000_000   # 数组长度
PERIOD = 20     # EMA 周期
THREADS = 4     # 多线程数量

alpha = 2.0 / (PERIOD + 1)


# ──────────────────────────────────────────────
# 版本 1：纯 Python 循环（基准）
# 每次迭代都执行 Python 字节码，GIL 全程持有
# ──────────────────────────────────────────────

def ema_python(close: np.ndarray, alpha: float) -> np.ndarray:
    """纯 Python 递推，每步都是 Python 字节码，受 GIL 严格限制。"""
    result = np.empty(len(close))
    result[0] = close[0]
    for i in range(1, len(close)):
        result[i] = alpha * close[i] + (1 - alpha) * result[i - 1]
    return result


# ──────────────────────────────────────────────
# 版本 2：Numba JIT 编译（nogil=False，默认持有 GIL）
# ──────────────────────────────────────────────

if NUMBA_AVAILABLE:
    @jit(nopython=True, nogil=False)
    def ema_numba(close: np.ndarray, alpha: float) -> np.ndarray:
        """
        @jit(nopython=True)：完全在 LLVM 编译的机器码中执行，无 Python 对象操作。
        nogil=False（默认）：执行期间仍持有 GIL，单线程性能极快，但多线程无法并行。
        """
        result = np.empty(len(close))
        result[0] = close[0]
        for i in range(1, len(close)):
            result[i] = alpha * close[i] + (1 - alpha) * result[i - 1]
        return result


# ──────────────────────────────────────────────
# 版本 3：Numba JIT 编译（nogil=True，释放 GIL）
# ──────────────────────────────────────────────

if NUMBA_AVAILABLE:
    @jit(nopython=True, nogil=True)
    def ema_numba_nogil(close: np.ndarray, alpha: float) -> np.ndarray:
        """
        nogil=True：函数执行期间释放 GIL。
        因为 nopython=True 保证函数内部不操作任何 Python 对象，
        释放 GIL 是安全的，多个线程可以真正并行地各自执行此函数。
        """
        result = np.empty(len(close))
        result[0] = close[0]
        for i in range(1, len(close)):
            result[i] = alpha * close[i] + (1 - alpha) * result[i - 1]
        return result


# ──────────────────────────────────────────────
# 计时工具
# ──────────────────────────────────────────────

def run_single(func, data, repeat=THREADS):
    """串行执行 repeat 次，作为基准。"""
    t0 = time.perf_counter()
    for _ in range(repeat):
        func(data, alpha)
    return time.perf_counter() - t0


def run_multi(func, data, n_threads=THREADS):
    """n_threads 个线程同时执行，总工作量与串行相同。"""
    threads = [threading.Thread(target=func, args=(data, alpha))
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
    t_py_s = run_single(ema_python, close)
    t_py_m = run_multi(ema_python, close)
    print(f"纯 Python 循环")
    print(f"  单线程：{t_py_s:.3f}s  |  多线程：{t_py_m:.3f}s  |  加速比：{t_py_s/t_py_m:.2f}x")
    print()

    if not NUMBA_AVAILABLE:
        return

    # 首次调用触发 JIT 编译（预热，不计入计时）
    print("Numba 预热编译中...")
    ema_numba(close[:100], alpha)
    ema_numba_nogil(close[:100], alpha)
    print("编译完成\n")

    # --- Numba（持有 GIL）---
    t_nb_s = run_single(ema_numba, close)
    t_nb_m = run_multi(ema_numba, close)
    print(f"Numba JIT（nogil=False）")
    print(f"  单线程：{t_nb_s:.3f}s  |  多线程：{t_nb_m:.3f}s  |  加速比：{t_nb_s/t_nb_m:.2f}x")
    print(f"  vs Python 单线程：{t_py_s/t_nb_s:.1f}x 加速")
    print()

    # --- Numba（释放 GIL）---
    t_ng_s = run_single(ema_numba_nogil, close)
    t_ng_m = run_multi(ema_numba_nogil, close)
    print(f"Numba JIT（nogil=True）")
    print(f"  单线程：{t_ng_s:.3f}s  |  多线程：{t_ng_m:.3f}s  |  加速比：{t_ng_s/t_ng_m:.2f}x")
    print(f"  vs Python 单线程：{t_py_s/t_ng_s:.1f}x 加速（单线程）")
    print()

    print("结论：")
    print(f"  - Numba 单线程已比 Python 快约 {t_py_s/t_nb_s:.0f}x（LLVM 机器码 vs 字节码解释）")
    print(f"  - nogil=False 多线程加速比 {t_nb_s/t_nb_m:.2f}x（GIL 仍阻止并行）")
    print(f"  - nogil=True  多线程加速比 {t_ng_s/t_ng_m:.2f}x（真正并行，GIL 已释放）")
    print(f"  - 关键：nopython=True 确保函数内无 Python 对象，nogil=True 才安全")


if __name__ == "__main__":
    main()
