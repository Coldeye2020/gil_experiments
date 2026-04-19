"""
实验 7（量化金融）：Alpha 因子并行计算
======================================
量化研究中，通常需要对多支股票同时计算几十上百个技术指标（因子），
这些计算彼此独立，是天然的并行场景。

本实验模拟对 500 支股票计算 10 个技术因子（动量、波动率、均线等），
对比：
  1. 串行（基准）
  2. 多线程（受 GIL 影响）
  3. 多进程（joblib.Parallel，绕开 GIL）
  4. NumPy 向量化（矩阵化计算所有股票，最优）

依赖：
    pip install numpy pandas joblib

运行方式：
    python 01_factor_calculation.py
"""

import time
import threading
import numpy as np
import pandas as pd
from joblib import Parallel, delayed


# ──────────────────────────────────────────────
# 模拟股价数据
# ──────────────────────────────────────────────

N_STOCKS   = 500    # 股票数量
N_DAYS     = 252    # 历史数据天数（约一年）
WORKERS    = 4


def generate_price_data(n_stocks=N_STOCKS, n_days=N_DAYS) -> np.ndarray:
    """生成模拟的每日收盘价，shape = (n_stocks, n_days)。"""
    # 用几何布朗运动生成模拟股价
    returns = np.random.normal(0.0005, 0.02, (n_stocks, n_days))
    prices = 100 * np.exp(np.cumsum(returns, axis=1))
    return prices


# ──────────────────────────────────────────────
# 单支股票的因子计算（Python 循环实现）
# 故意不使用向量化，以凸显 GIL 的影响
# ──────────────────────────────────────────────

def compute_factors_for_one_stock(prices: np.ndarray) -> dict:
    """
    对单支股票的价格序列计算 10 个因子。
    全部使用 Python 循环实现，每一步都在 Python 字节码层执行，受 GIL 严格限制。
    """
    n = len(prices)

    # 因子 1：20 日动量（当前价格 / 20日前价格 - 1）
    mom_20 = []
    for i in range(20, n):
        mom_20.append(prices[i] / prices[i - 20] - 1)

    # 因子 2：60 日动量
    mom_60 = []
    for i in range(60, n):
        mom_60.append(prices[i] / prices[i - 60] - 1)

    # 因子 3：20 日历史波动率（日收益率标准差）
    returns = []
    for i in range(1, n):
        returns.append(prices[i] / prices[i-1] - 1)

    vol_20 = []
    for i in range(20, len(returns)):
        window = returns[i-20:i]
        mean = sum(window) / 20
        variance = sum((x - mean) ** 2 for x in window) / 20
        vol_20.append(variance ** 0.5)

    # 因子 4：5 日均线 / 20 日均线（均线金叉信号强度）
    ma5_over_ma20 = []
    for i in range(20, n):
        ma5  = sum(prices[i-5:i])  / 5
        ma20 = sum(prices[i-20:i]) / 20
        ma5_over_ma20.append(ma5 / ma20 - 1)

    # 因子 5：RSI（14 日）
    rsi_14 = []
    for i in range(14, len(returns)):
        window = returns[i-14:i]
        gains  = sum(r for r in window if r > 0)
        losses = sum(-r for r in window if r < 0)
        rs = gains / (losses + 1e-9)
        rsi_14.append(100 - 100 / (1 + rs))

    return {
        "mom_20":        np.mean(mom_20)        if mom_20        else 0,
        "mom_60":        np.mean(mom_60)        if mom_60        else 0,
        "vol_20":        np.mean(vol_20)        if vol_20        else 0,
        "ma5_over_ma20": np.mean(ma5_over_ma20) if ma5_over_ma20 else 0,
        "rsi_14":        np.mean(rsi_14)        if rsi_14        else 0,
    }


# ──────────────────────────────────────────────
# 策略 1：串行
# ──────────────────────────────────────────────

def run_serial(prices: np.ndarray) -> float:
    t0 = time.perf_counter()
    results = [compute_factors_for_one_stock(prices[i]) for i in range(N_STOCKS)]
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 策略 2：多线程
# ──────────────────────────────────────────────

def run_threaded(prices: np.ndarray) -> float:
    results = [None] * N_STOCKS

    def worker(i):
        results[i] = compute_factors_for_one_stock(prices[i])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_STOCKS)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 策略 3：joblib 多进程
# ──────────────────────────────────────────────

def run_joblib(prices: np.ndarray) -> float:
    """
    joblib.Parallel 默认使用 loky 后端（进程池），每个进程独立 GIL。
    delayed() 将函数调用包装为延迟执行的对象，传给 Parallel 调度。
    n_jobs=-1 表示使用所有可用 CPU 核心。
    """
    t0 = time.perf_counter()
    results = Parallel(n_jobs=WORKERS)(
        delayed(compute_factors_for_one_stock)(prices[i])
        for i in range(N_STOCKS)
    )
    return time.perf_counter() - t0


# ──────────────────────────────────────────────
# 策略 4：NumPy 向量化（矩阵化计算所有股票）
# ──────────────────────────────────────────────

def run_vectorized(prices: np.ndarray) -> float:
    """
    用 NumPy 广播一次性计算所有股票的所有因子，无 Python 循环。
    prices shape: (N_STOCKS, N_DAYS)
    """
    t0 = time.perf_counter()

    # 日收益率，shape: (N_STOCKS, N_DAYS-1)
    returns = prices[:, 1:] / prices[:, :-1] - 1

    # 20 日动量：用 np.lib.stride_tricks 或直接切片
    mom_20 = (prices[:, 20:] / prices[:, :-20] - 1).mean(axis=1)

    # 60 日动量
    mom_60 = (prices[:, 60:] / prices[:, :-60] - 1).mean(axis=1)

    # 20 日波动率：滚动标准差用 pandas rolling（底层 C，GIL 释放）
    # 转为 DataFrame 方便 rolling 操作
    df_returns = pd.DataFrame(returns.T)   # shape: (N_DAYS-1, N_STOCKS)
    vol_20 = df_returns.rolling(20).std().mean().values

    # MA5 / MA20
    df_prices = pd.DataFrame(prices.T)    # shape: (N_DAYS, N_STOCKS)
    ma5  = df_prices.rolling(5).mean()
    ma20 = df_prices.rolling(20).mean()
    ma_ratio = ((ma5 / ma20) - 1).mean().values

    elapsed = time.perf_counter() - t0
    return elapsed


def main():
    print(f"任务：对 {N_STOCKS} 支股票计算 5 个技术因子，历史数据 {N_DAYS} 天\n")

    prices = generate_price_data()

    t1 = run_serial(prices)
    print(f"  串行（基准）：{t1:.2f}s")

    t2 = run_threaded(prices)
    print(f"  多线程：{t2:.2f}s，加速比：{t1/t2:.2f}x  ← GIL 限制，Python 循环无法并行")

    t3 = run_joblib(prices)
    print(f"  joblib 多进程（{WORKERS} workers）：{t3:.2f}s，加速比：{t1/t3:.2f}x  ← 绕开 GIL")

    t4 = run_vectorized(prices)
    print(f"  NumPy 向量化：{t4:.2f}s，加速比：{t1/t4:.2f}x  ← 最优，消除所有 Python 循环")

    print()
    print("结论：")
    print("  - 因子计算是量化研究中最典型的 GIL 受害场景（大量 Python 循环）")
    print("  - joblib 多进程是'不改算法'前提下最简单的加速手段")
    print("  - NumPy 向量化从根本上消除了 Python 循环，是生产环境首选")


if __name__ == "__main__":
    main()
