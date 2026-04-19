"""
实验 9（量化金融）：向量化回测 vs 事件驱动回测
===============================================
回测是量化研究的核心工作之一。
"事件驱动"回测逐根 K 线遍历并执行信号逻辑，是纯 Python 循环，深受 GIL 影响。
"向量化"回测将信号计算改写为 NumPy/Pandas 矩阵操作，在 C 层执行，GIL 自动释放。

本实验模拟一个简单的双均线策略（MA5 上穿 MA20 做多，下穿平仓）：
  1. 事件驱动（Python 循环逐 K 线）
  2. 向量化（NumPy/Pandas，无 Python 循环）

并在多线程场景中分别测试，展示 GIL 的差异化影响。

依赖：
    pip install numpy pandas

运行方式：
    python 03_vectorized_backtesting.py
"""

import time
import threading
import concurrent.futures
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────
# 模拟数据
# ──────────────────────────────────────────────

N_DAYS    = 5000   # 每支股票的历史 K 线数
N_STOCKS  = 100    # 同时回测的股票数量
THREADS   = 4


def generate_ohlcv(n_days=N_DAYS) -> pd.DataFrame:
    """生成模拟 OHLCV 数据。"""
    returns = np.random.normal(0.0002, 0.015, n_days)
    close   = 100 * np.exp(np.cumsum(returns))
    volume  = np.random.randint(1000, 100000, n_days)
    return pd.DataFrame({
        "close":  close,
        "volume": volume,
    })


# ──────────────────────────────────────────────
# 策略 1：事件驱动回测（Python 循环）
# ──────────────────────────────────────────────

def event_driven_backtest(df: pd.DataFrame) -> dict:
    """
    逐根 K 线执行双均线策略，纯 Python 循环。
    - MA5 > MA20 且前一根 MA5 <= MA20：买入
    - MA5 < MA20 且前一根 MA5 >= MA20：卖出
    每次循环都在执行 Python 字节码，GIL 全程持有。
    """
    close   = df["close"].values
    n       = len(close)
    cash    = 10000.0
    shares  = 0
    nav     = []    # 净值曲线

    for i in range(20, n):
        # 每根 K 线重新计算均线（故意低效，凸显 Python 循环开销）
        ma5  = sum(close[i-5:i])  / 5
        ma20 = sum(close[i-20:i]) / 20
        prev_ma5  = sum(close[i-6:i-1])  / 5
        prev_ma20 = sum(close[i-21:i-1]) / 20

        price = close[i]

        # 金叉买入
        if ma5 > ma20 and prev_ma5 <= prev_ma20 and cash >= price:
            shares_to_buy = int(cash / price)
            shares += shares_to_buy
            cash   -= shares_to_buy * price

        # 死叉卖出
        elif ma5 < ma20 and prev_ma5 >= prev_ma20 and shares > 0:
            cash   += shares * price
            shares  = 0

        nav.append(cash + shares * price)

    total_return = nav[-1] / 10000.0 - 1 if nav else 0
    return {"total_return": total_return, "final_nav": nav[-1] if nav else 10000}


# ──────────────────────────────────────────────
# 策略 2：向量化回测（NumPy/Pandas）
# ──────────────────────────────────────────────

def vectorized_backtest(df: pd.DataFrame) -> dict:
    """
    用 Pandas rolling 一次性计算所有均线，用 NumPy 生成信号序列，
    完全消除 Python 循环。底层由 Cython/C 执行，GIL 在计算时释放。
    """
    close = df["close"]

    # 一次性计算所有均线（rolling 底层是 Cython）
    ma5  = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()

    # 向量化生成信号（0=空仓, 1=持仓）
    # 金叉：当日 MA5 > MA20，且昨日 MA5 <= MA20
    cross_up   = (ma5 > ma20) & (ma5.shift(1) <= ma20.shift(1))
    cross_down = (ma5 < ma20) & (ma5.shift(1) >= ma20.shift(1))

    # 生成持仓信号：用 ffill 在金叉后保持持仓，直到死叉
    signal = pd.Series(np.nan, index=df.index)
    signal[cross_up]   = 1
    signal[cross_down] = 0
    signal = signal.ffill().fillna(0)

    # 计算策略收益（持仓时享有当日收益）
    daily_return = close.pct_change()
    strategy_return = (signal.shift(1) * daily_return).fillna(0)

    total_return = (1 + strategy_return).prod() - 1
    final_nav    = 10000 * (1 + total_return)

    return {"total_return": float(total_return), "final_nav": float(final_nav)}


# ──────────────────────────────────────────────
# 多线程运行 N_STOCKS 支股票的回测
# ──────────────────────────────────────────────

def run_all_serial(backtest_fn, all_data):
    t0 = time.perf_counter()
    results = [backtest_fn(df) for df in all_data]
    return time.perf_counter() - t0, results


def run_all_threaded(backtest_fn, all_data):
    """
    使用 ThreadPoolExecutor（THREADS 个 worker）并行回测所有股票。
    限制并发数为 THREADS，避免 100 线程同时竞争 CPU 资源。
    """
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as executor:
        results = list(executor.map(backtest_fn, all_data))
    return time.perf_counter() - t0, results


def main():
    print(f"任务：对 {N_STOCKS} 支股票运行双均线策略回测，每支 {N_DAYS} 根 K 线\n")

    # 生成所有股票的模拟数据
    all_data = [generate_ohlcv() for _ in range(N_STOCKS)]

    # --- 事件驱动回测 ---
    t1s, _ = run_all_serial(event_driven_backtest, all_data)
    t1m, _ = run_all_threaded(event_driven_backtest, all_data)
    print("=== 事件驱动回测（Python 循环）===")
    print(f"  串行：{t1s:.2f}s")
    print(f"  多线程（{THREADS} workers）：{t1m:.2f}s，加速比：{t1s/t1m:.2f}x  ← GIL 限制，几乎无加速")
    print()

    # --- 向量化回测 ---
    t2s, _ = run_all_serial(vectorized_backtest, all_data)
    t2m, _ = run_all_threaded(vectorized_backtest, all_data)
    print("=== 向量化回测（Pandas rolling + NumPy）===")
    print(f"  串行：{t2s:.2f}s")
    print(f"  多线程（{THREADS} workers）：{t2m:.2f}s，加速比：{t2s/t2m:.2f}x  ← 单股 ~0.001s，任务太轻，线程调度开销 > 并行收益")
    print()

    print(f"向量化 vs 事件驱动（串行）：{t1s/t2s:.1f}x 加速")
    print(f"向量化 vs 事件驱动（多线程）：{t1m/t2m:.1f}x 加速")
    print()
    print("结论：")
    print("  - 向量化串行 vs 事件驱动串行：~20x 加速，消除 Python 循环是核心")
    print("  - 向量化多线程无收益：每支股票只需 ~0.001s，线程池调度开销反超计算本身")
    print("  - 多线程适合「单任务重（>10ms）」的场景；此处正确做法是向量化后一次性处理所有股票")
    print("  - 事件驱动的优势在于逻辑灵活（复杂仓位管理、滑点模型），不是性能")


if __name__ == "__main__":
    main()
