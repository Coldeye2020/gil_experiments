"""
实验 12（自定义算子）：pybind11 C++ 扩展
==========================================
pybind11 是连接 Python 和 C++11 的现代桥接库，
比手写 CPython C API（PyArg_ParseTuple 等）简洁得多。

适用场景：
  - 需要对接已有 C/C++ 库（如交易所 SDK、数值计算库）
  - 极致性能优化（Numba/Cython 仍不够时）
  - 需要精确控制内存布局（直接操作 NumPy buffer）

GIL 控制方式：
  - py::gil_scoped_release release;  ← 释放 GIL（RAII）
  - py::gil_scoped_acquire acquire;  ← 重新获取 GIL
  块结束时自动恢复，安全可靠。

本实验对比：
  1. 纯 Python 循环（基准）
  2. pybind11 C++（持有 GIL）
  3. pybind11 C++（释放 GIL，多线程并行）

编译步骤（脚本自动处理，也可手动）：
    pip install pybind11 numpy
    # 脚本会自动调用 c++ 编译 ema_cpp.cpp → ema_cpp.so

运行方式：
    python 12_pybind11_ema.py
"""

import os
import sys
import subprocess
import threading
import time
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
sys.path.insert(0, script_dir)


# ──────────────────────────────────────────────
# 自动编译 C++ 扩展
# ──────────────────────────────────────────────

def try_compile() -> bool:
    """尝试编译 ema_cpp.cpp，返回是否成功。"""
    try:
        import pybind11
    except ImportError:
        print("未安装 pybind11，请运行：pip install pybind11")
        return False

    # 获取编译所需的 include 路径
    pybind11_includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"]
    ).decode().strip()

    python_ext_suffix = subprocess.check_output(
        [sys.executable, "-c",
         "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"]
    ).decode().strip()

    python_includes = subprocess.check_output(
        [sys.executable, "-c",
         "import sysconfig; print(sysconfig.get_path('include'))"]
    ).decode().strip()

    output = f"ema_cpp{python_ext_suffix}"

    cmd = (
        f"c++ -O3 -Wall -shared -fPIC "
        f"-I{python_includes} {pybind11_includes} "
        f"ema_cpp.cpp -o {output} "
        f"-undefined dynamic_lookup"   # macOS 链接选项
    )

    print(f"编译命令：{cmd}\n")
    ret = os.system(cmd)
    return ret == 0


# ──────────────────────────────────────────────
# 导入编译产物
# ──────────────────────────────────────────────

PYBIND11_AVAILABLE = False

# 先找已存在的 .so
import glob
existing = glob.glob(os.path.join(script_dir, "ema_cpp*.so")) + \
           glob.glob(os.path.join(script_dir, "ema_cpp*.pyd"))

if existing:
    try:
        import ema_cpp
        PYBIND11_AVAILABLE = True
        print(f"pybind11 模块加载成功：{existing[0]}\n")
    except ImportError as e:
        print(f"找到 .so 但导入失败：{e}")
else:
    print("未找到编译产物，尝试自动编译...\n")
    if try_compile():
        try:
            import ema_cpp
            PYBIND11_AVAILABLE = True
            print("\npybind11 模块编译并加载成功\n")
        except ImportError as e:
            print(f"编译成功但导入失败：{e}")
    else:
        print("\n编译失败，仅运行 Python 基准部分")
        print("请确认已安装：pip install pybind11，且系统有 c++ 编译器\n")


N = 1_000_000
PERIOD = 20
THREADS = 4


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

    if not PYBIND11_AVAILABLE:
        return

    # --- pybind11（持有 GIL）---
    t_pb_s = run_single(ema_cpp.fast_ema, close, PERIOD)
    t_pb_m = run_multi(ema_cpp.fast_ema, close, PERIOD)
    print("pybind11 C++（持有 GIL）")
    print(f"  单线程：{t_pb_s:.3f}s  |  多线程：{t_pb_m:.3f}s  |  多线程加速比：{t_pb_s/t_pb_m:.2f}x")
    print(f"  vs Python 单线程：{t_py_s/t_pb_s:.1f}x 加速")
    print()

    # --- pybind11（释放 GIL）---
    t_ng_s = run_single(ema_cpp.fast_ema_nogil, close, PERIOD)
    t_ng_m = run_multi(ema_cpp.fast_ema_nogil, close, PERIOD)
    print("pybind11 C++（gil_scoped_release，释放 GIL）")
    print(f"  单线程：{t_ng_s:.3f}s  |  多线程：{t_ng_m:.3f}s  |  多线程加速比：{t_ng_s/t_ng_m:.2f}x")
    print(f"  vs Python 单线程：{t_py_s/t_ng_s:.1f}x 加速（单线程）")
    print()

    print("结论：")
    print(f"  - pybind11 单线程比 Python 快约 {t_py_s/t_pb_s:.0f}x（直接操作 C buffer，无 Python 对象）")
    print(f"  - 持有 GIL 版本多线程加速比 {t_pb_s/t_pb_m:.2f}x（GIL 串行化线程）")
    print(f"  - gil_scoped_release 版本多线程加速比 {t_ng_s/t_ng_m:.2f}x（真正并行）")
    print(f"  - 与 Cython/Numba 性能相近，优势在于可对接已有 C++ 代码库")


if __name__ == "__main__":
    main()
