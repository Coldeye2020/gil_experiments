"""
实验 8（量化金融）：蒙特卡洛期权定价
=====================================
蒙特卡洛方法通过模拟大量股价路径来估算期权价格，
每条路径的模拟彼此独立，是天然的并行场景。

标的资产价格遵循几何布朗运动（GBM）：
    dS = μ·S·dt + σ·S·dW

对欧式看涨期权的定价：
    C = e^(-rT) · E[max(S_T - K, 0)]

本实验对比：
  1. 串行（Python 循环逐条路径，基准）
  2. 多进程（ProcessPoolExecutor，绕开 GIL）
  3. NumPy 向量化（一次生成所有路径，最优）

依赖：
    pip install numpy

运行方式：
    python 02_monte_carlo_pricing.py
"""

import time
import math
import concurrent.futures
import numpy as np


# ──────────────────────────────────────────────
# 期权参数
# ──────────────────────────────────────────────

S0    = 100.0   # 当前股价
K     = 105.0   # 行权价
T     = 1.0     # 到期时间（年）
r     = 0.05    # 无风险利率
sigma = 0.2     # 波动率
N     = 252     # 时间步数（每个交易日一步）
M     = 100_000 # 模拟路径总数
WORKERS = 4


# ──────────────────────────────────────────────
# Black-Scholes 解析解（用于验证蒙特卡洛结果）
# ──────────────────────────────────────────────

def bs_call_price(S, K, T, r, sigma) -> float:
    from math import log, sqrt, exp
    from statistics import NormalDist
    nd = NormalDist()
    d1 = (log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    return S * nd.cdf(d1) - K * exp(-r*T) * nd.cdf(d2)


# ──────────────────────────────────────────────
# 单条路径模拟（Python 循环，受 GIL 限制）
# ──────────────────────────────────────────────

def simulate_one_path_python(seed: int) -> float:
    """
    用 Python 循环模拟一条 GBM 路径，返回到期日股价 S_T。
    每一步都在 Python 字节码层执行，GIL 全程持有。
    """
    rng = np.random.default_rng(seed)
    dt = T / N
    S = S0
    for _ in range(N):
        z = rng.standard_normal()
        S *= math.exp((r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z)
    return S


def payoff(S_T: float) -> float:
    return max(S_T - K, 0.0)


# ──────────────────────────────────────────────
# 策略 1：串行模拟（基准）
# ──────────────────────────────────────────────

def run_serial() -> tuple[float, float]:
    t0 = time.perf_counter()
    payoffs = [payoff(simulate_one_path_python(i)) for i in range(M)]
    price = math.exp(-r * T) * sum(payoffs) / M
    return time.perf_counter() - t0, price


# ──────────────────────────────────────────────
# 策略 2：多进程模拟（ProcessPoolExecutor）
# ──────────────────────────────────────────────

def simulate_chunk(args) -> float:
    """子进程中模拟一批路径，返回 payoff 之和（减少进程间通信量）。"""
    start_seed, chunk_size = args
    total_payoff = 0.0
    for i in range(chunk_size):
        S_T = simulate_one_path_python(start_seed + i)
        total_payoff += payoff(S_T)
    return total_payoff


def run_multiprocess() -> tuple[float, float]:
    chunk_size = M // WORKERS
    args_list = [(i * chunk_size, chunk_size) for i in range(WORKERS)]

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as executor:
        chunk_payoffs = list(executor.map(simulate_chunk, args_list))
    total_payoff = sum(chunk_payoffs)
    price = math.exp(-r * T) * total_payoff / M
    return time.perf_counter() - t0, price


# ──────────────────────────────────────────────
# 策略 3：NumPy 向量化（最优）
# ──────────────────────────────────────────────

def run_vectorized() -> tuple[float, float]:
    """
    一次性生成所有路径的所有随机数（shape: M × N），
    用 NumPy 广播计算每条路径的终价，无任何 Python 循环。

    GBM 的精确解（无离散化误差）：
        S_T = S0 * exp((r - 0.5*σ²)*T + σ*√T*Z),  Z ~ N(0,1)

    也可以逐步模拟（M × N 矩阵），下面同时展示两种方式。
    """
    t0 = time.perf_counter()

    # 方式 A：精确终价公式（最快，无离散化误差）
    Z = np.random.standard_normal(M)
    S_T = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * Z)
    payoffs = np.maximum(S_T - K, 0.0)
    price = math.exp(-r * T) * payoffs.mean()

    elapsed_a = time.perf_counter() - t0

    # 方式 B：逐步路径模拟（shape: M × N）
    t0 = time.perf_counter()
    dt = T / N
    Z_all = np.random.standard_normal((M, N))   # 一次生成全部随机数
    # 每步的对数增量
    log_increments = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Z_all
    # 累加对数增量得到终价
    log_S_T = math.log(S0) + log_increments.sum(axis=1)
    S_T_b = np.exp(log_S_T)
    payoffs_b = np.maximum(S_T_b - K, 0.0)
    price_b = math.exp(-r * T) * payoffs_b.mean()
    elapsed_b = time.perf_counter() - t0

    return elapsed_a, elapsed_b, price, price_b


def main():
    bs_price = bs_call_price(S0, K, T, r, sigma)
    print(f"欧式看涨期权参数：S0={S0}, K={K}, T={T}y, r={r}, σ={sigma}")
    print(f"Black-Scholes 解析价格：{bs_price:.4f}")
    print(f"蒙特卡洛路径数：{M:,}\n")

    t1, p1 = run_serial()
    print(f"  串行（Python 循环）：{t1:.2f}s，期权价格={p1:.4f}")

    t2, p2 = run_multiprocess()
    print(f"  多进程（{WORKERS} workers）：{t2:.2f}s，期权价格={p2:.4f}，加速比：{t1/t2:.2f}x")

    t3a, t3b, p3a, p3b = run_vectorized()
    print(f"  NumPy 向量化（精确终价公式）：{t3a:.2f}s，期权价格={p3a:.4f}，加速比：{t1/t3a:.2f}x")
    print(f"  NumPy 向量化（逐步路径 M×N）：{t3b:.2f}s，期权价格={p3b:.4f}，加速比：{t1/t3b:.2f}x")

    print()
    print("结论：")
    print("  - 蒙特卡洛路径间完全独立，是多进程并行的理想场景")
    print("  - NumPy 向量化比多进程更快，且代码更简洁（消除了 Python 循环 + 无进程开销）")
    print("  - 精确终价公式（方式 A）比逐步模拟（方式 B）更快，且对欧式期权无误差")
    print("  - 三种方法的期权价格都应接近 BS 解析解，验证了正确性")


if __name__ == "__main__":
    main()
