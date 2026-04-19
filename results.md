# 实验结果记录

## 实验环境
- CPU：Apple M3 Pro
- Python 版本：3.11.13
- 关键库版本：numpy 2.2.3, pandas 2.3.3, torch 2.11.0

---

## 通用案例（01_general/）

### 实验1：用数据证明 GIL 的存在（01_proof_of_gil.py）

**原始输出：**
```
=== CPU 密集型任务（质数计算）===
  单线程耗时：0.09s
  多线程耗时：0.08s  （4 个线程）
  加速比：1.01x  ← 理想应为 4x，实际接近 1x
```

**分析：**
4 个线程执行 CPU 密集型任务，加速比仅 1.01x，远低于理想 4x。直接证明了 GIL 的存在：多线程在同一时刻只有一个线程能持有 GIL 执行字节码，CPU 密集型多线程本质上是串行的。

---

### 实验2：Python 循环 vs NumPy 向量化（02_vectorization.py）

**原始输出：**
```
数组大小：5,000,000，线程数：4

=== 纯 Python 循环（sum）===
  单线程：0.29s
  多线程：0.27s
  加速比：1.07x  ← 接近 1x，GIL 使多线程无效

=== NumPy 向量化（np.sum）===
  单线程：0.01s
  多线程：0.00s
  加速比：4.94x  ← 接近 4x，GIL 已释放，真正并行
```

**分析：**
纯 Python 循环多线程加速比 1.07x（GIL 限制），NumPy `np.sum` 多线程达到 4.94x（接近理想 4x）。NumPy C 扩展在执行密集计算前调用 `Py_BEGIN_ALLOW_THREADS` 主动释放 GIL，使多核真正并行。单线程性能差距约 29 倍（0.29s vs 0.01s）。

---

### 实验3：多线程 vs 多进程（03_multiprocessing.py）

**原始输出：**
```
任务规模：计算 [1, 200,000) 的 Collatz 最大步数，重复 4 次

单线程（基准）：3.03s
多线程：2.93s，加速比：1.03x  ← GIL 拖累，几乎无加速
多进程：1.02s，加速比：2.97x  ← 接近 4x 线性加速
```

**分析：**
多线程加速比 1.03x，多进程加速比 2.97x（接近理论 4x）。每个进程有独立 GIL，CPU 密集型任务必须用多进程或向量化才能利用多核。

---

## 深度学习场景（02_deep_learning/）

### 实验4：DataLoader num_workers 对比（04_dataloader_workers.py）

> 数据集存储在磁盘（.npy 文件），模拟真实图像读取场景。

**原始输出：**
```
生成 1000 张 128×128 图像并写入磁盘
写入完成，耗时 0.2s

数据集：1000 张 128×128 图像（从磁盘读取），batch_size=32

  num_workers=0：1.38s  （主进程串行，受 GIL 限制）
  num_workers=1：0.82s  （1 个 worker 子进程，独立 GIL）
  num_workers=2：0.48s  （2 个 worker 子进程，独立 GIL）
  num_workers=4：0.41s  （4 个 worker 子进程，独立 GIL）

加速比（相对 num_workers=0）：
  num_workers=1：1.68x
  num_workers=2：2.87x
  num_workers=4：3.36x
```

**分析：**
数据在磁盘时，num_workers 真正发挥作用：worker 子进程并行执行「读盘 → 解码 → 增强」，主进程 forward 时已在预取下一批。加速比从 num_workers=2 到 4 趋于平缓（2.87x→3.36x），磁盘 IO 成为新瓶颈。注意：若数据全在内存（旧版实验），IPC 开销反而导致 num_workers=4 比 num_workers=0 慢 4 倍（27.29s vs 6.83s）。

---

### 实验6：大规模特征提取向量化（06_feature_extraction.py）

> 50,000 个样本，dim=2048（模拟 ResNet 特征），3 层 MLP，提取 256d embedding。

**原始输出：**
```
任务：对 50,000 个样本（dim=2048）提取 256d embedding
      batch_size=256，共 195 个 batch

  串行逐样本预处理（基准）：46.58s
  多线程预处理           ：19.79s  加速比 2.35x  ← GIL 限制 Python 循环，提升有限
  多进程预处理           ：8.79s   加速比 5.30x  ← 绕开 GIL，但 IPC 传数组有开销
  NumPy 向量化批量       ：3.28s   加速比 14.19x ← 最优：消除 Python 循环 + GIL 在 C 层释放

向量化 vs 串行加速比拆解：
  预处理：Python 循环 50000 次 → NumPy 矩阵广播 1 次，差距在 10~100x 量级
  推理  ：两者都是 batch PyTorch forward，速度相同
  总加速：14.2x
```

**分析：**
向量化以 14.19x 加速比大幅领先。关键在于将 50,000 次 `preprocess_one()` Python 调用（L2 归一化 + dropout + clip）替换为对整个 50000×2048 矩阵的一次广播运算，完全在 NumPy C 层执行。多进程 5.30x 但需序列化大型 numpy 数组；多线程 2.35x 受 GIL 限制。

---

## 量化金融场景（03_quant_finance/）

### 实验7：Alpha 因子并行计算（07_factor_calculation.py）

**原始输出：**
```
任务：对 500 支股票计算 5 个技术因子，历史数据 252 天

  串行（基准）：0.72s
  多线程：0.72s，加速比：1.00x  ← GIL 限制
  joblib 多进程（4 workers）：0.39s，加速比：1.86x
  NumPy 向量化：0.03s，加速比：28.28x
```

**分析：**
NumPy 向量化（28.28x）远超其他方案：将"遍历每支股票"的 Python 循环改写为 `(500, 252)` 矩阵运算。joblib 多进程 1.86x，是不改算法前提下最简单的加速手段。多线程 1.00x，完全被 GIL 限制。

---

### 实验8：蒙特卡洛期权定价（08_monte_carlo_pricing.py）

**原始输出：**
```
欧式看涨期权：S0=100, K=105, T=1y, r=0.05, σ=0.2
Black-Scholes 解析价格：8.0214
路径数：100,000

  串行（Python 循环）：7.03s，价格=8.0756
  多进程（4 workers）：1.88s，价格=8.0756，加速比：3.74x
  NumPy 向量化（精确终价）：<0.01s，价格=7.9821，加速比：3430x
  NumPy 向量化（逐步路径）：0.32s，价格=7.9756，加速比：22.30x
```

**分析：**
精确终价公式利用 GBM 解析解 $S_T = S_0 e^{(r-\frac{\sigma^2}{2})T + \sigma\sqrt{T}Z}$，一次生成 10 万个终价，3430x 加速碾压其他方案。四种方法价格均接近解析解 8.0214，验证正确性。

---

### 实验9：向量化回测 vs 事件驱动回测（09_vectorized_backtesting.py）

**原始输出：**
```
任务：对 100 支股票运行双均线策略回测，每支 5000 根 K 线

=== 事件驱动回测（Python 循环）===
  串行：1.70s
  多线程（4 workers）：1.67s，加速比：1.02x  ← GIL 限制，几乎无加速

=== 向量化回测（Pandas rolling + NumPy）===
  串行：0.08s
  多线程（4 workers）：0.10s，加速比：0.82x  ← 单股 ~0.001s，任务太轻，线程调度开销 > 并行收益

向量化 vs 事件驱动（串行）：~20x 加速
```

**分析：**
向量化串行（0.08s）比事件驱动多线程（1.67s）快约 20x。向量化后每支股票只需 ~0.001s，此时线程池调度开销反超计算本身，多线程 0.82x 反而更慢。结论：算法优化（20x）远优于并发方案；并行加速要求单任务足够重（>10ms）。

---

## 自定义算子加速（04_custom_ops/）

统一任务：EMA(period=20) 递推，数组长度 100 万，重复 4 次，4 线程并发。

### 实验10：Numba JIT（10_numba_jit.py）

**原始输出：**
```
任务：EMA(period=20) 递推，数组长度 1,000,000，重复 4 次

纯 Python 循环
  单线程：0.702s  |  多线程：0.681s  |  加速比：1.03x

Numba 预热编译中...编译完成

Numba JIT（nogil=False）
  单线程：0.009s  |  多线程：0.010s  |  加速比：0.96x
  vs Python 单线程：76.5x 加速

Numba JIT（nogil=True）
  单线程：0.009s  |  多线程：0.003s  |  加速比：2.98x
  vs Python 单线程：77.4x 加速（单线程）

结论：
  - Numba 单线程已比 Python 快约 77x（LLVM 机器码 vs 字节码解释）
  - nogil=False 多线程加速比 0.96x（GIL 仍阻止并行）
  - nogil=True  多线程加速比 2.98x（真正并行，GIL 已释放）
  - 关键：nopython=True 确保函数内无 Python 对象，nogil=True 才安全
```

**分析：**
单线程 77x 加速来自 LLVM 编译。`nogil=False` 多线程仅 0.96x——GIL 依然把线程串行化。`nogil=True` 多线程 2.98x（接近理论 4x，差距来自线程启动和内存带宽竞争）。注意首次调用有 JIT 编译延迟（0.5~2s）。

---

### 实验11：Cython 编译加速（11_cython_ema.py）

**原始输出：**
```
Cython 模块加载成功

任务：EMA(period=20) 递推，数组长度 1,000,000，重复 4 次

纯 Python 循环
  单线程：0.679s  |  多线程：0.698s  |  多线程加速比：0.97x

Cython（cdef 静态类型，默认持有 GIL）
  单线程：0.015s  |  多线程：0.015s  |  多线程加速比：0.94x
  vs Python 单线程：46.8x 加速

Cython（with nogil 块，释放 GIL）
  单线程：0.015s  |  多线程：0.005s  |  多线程加速比：3.22x
  vs Python 单线程：45.5x 加速（单线程）

结论：
  - Cython cdef 单线程已比 Python 快约 47x（消除 Python 对象操作）
  - 默认 Cython 多线程加速比 0.94x（函数内部隐式持有 GIL）
  - with nogil 显式释放 GIL 后，多线程加速比 3.22x（真正并行）
  - Cython 是零运行时依赖的方案：编译为 .so 文件，用户无需安装额外库
```

**分析：**
Cython `cdef` 单线程 47x，默认多线程 0.94x（`cdef` 消除了 Python 对象但 GIL 仍由调用方持有），`with nogil` 后多线程 3.22x。编译产物为标准 `.so`，无运行时依赖，是 pandas/scipy 的选择。

---

### 实验12：pybind11 C++ 扩展（12_pybind11_ema.py）

**原始输出：**
```
pybind11 模块加载成功

任务：EMA(period=20) 递推，数组长度 1,000,000，重复 4 次

纯 Python 循环
  单线程：0.684s  |  多线程：0.676s  |  多线程加速比：1.01x

pybind11 C++（持有 GIL）
  单线程：0.010s  |  多线程：0.010s  |  多线程加速比：0.99x
  vs Python 单线程：69.1x 加速

pybind11 C++（gil_scoped_release，释放 GIL）
  单线程：0.010s  |  多线程：0.003s  |  多线程加速比：3.11x
  vs Python 单线程：70.6x 加速（单线程）

结论：
  - pybind11 单线程比 Python 快约 70x（直接操作 C buffer，无 Python 对象）
  - 持有 GIL 版本多线程加速比 0.99x（GIL 串行化线程）
  - gil_scoped_release 版本多线程加速比 3.11x（真正并行）
  - 与 Cython/Numba 性能相近，优势在于可对接已有 C++ 代码库
```

**分析：**
pybind11 C++ 单线程 70x，持有 GIL 时多线程 0.99x，`gil_scoped_release` 后多线程 3.11x。性能与 Numba/Cython 处于同一量级，核心优势在于可无缝对接已有 C++ 库（交易所 SDK、数值计算库）。

---

### 实验13：三种方案汇总对比（13_comparison.py）

| 方案 | 单线程耗时 | vs Python | 多线程耗时 | 多线程加速比 |
|---|---|---|---|---|
| 纯 Python | ~0.70s | 1x | ~0.68s | ~1x |
| Numba `nogil=True` | ~0.009s | **~77x** | ~0.003s | **~3.0x** |
| Cython `with nogil` | ~0.015s | **~47x** | ~0.005s | **~3.2x** |
| pybind11 `gil_scoped_release` | ~0.010s | **~70x** | ~0.003s | **~3.1x** |

三种方案性能接近（均约 50~77x 单线程加速，~3x 多线程加速），选型看场景：
- **Numba**：最便捷，纯 Python 装饰器，无编译步骤；首次调用有 JIT 延迟
- **Cython**：零运行时依赖，编译为 `.so` 直接分发；需维护 `.pyx` 和编译流程
- **pybind11**：最适合对接已有 C++ 代码库；需要 C++ 编译器
