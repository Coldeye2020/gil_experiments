# Python GIL 实验代码

配套博客文章的实验复现代码，涵盖四大场景：通用案例、深度学习、量化金融、自定义算子加速。

## 环境准备

```bash
pip install -r requirements.txt
```

> PyTorch 安装建议参考官网 https://pytorch.org, 根据 CUDA 版本选择合适的命令。

自定义算子部分需要额外依赖（可选）：

```bash
# 实验10：Numba JIT
pip install numba

# 实验11：Cython（需先编译）
pip install cython
cd 04_custom_ops && python setup_cython.py build_ext --inplace

# 实验12：pybind11（需要 c++ 编译器，脚本自动编译）
pip install pybind11
python 04_custom_ops/12_pybind11_ema.py  # 首次运行时自动编译
```

## 目录结构

```
gil_experiments/
├── 01_general/                          # 通用案例
│   ├── 01_proof_of_gil.py               # 实验1：用数据证明 GIL 的存在
│   ├── 02_vectorization.py              # 实验2：向量化——让计算逃离 GIL
│   └── 03_multiprocessing.py            # 实验3：multiprocessing 绕开 GIL
│
├── 02_deep_learning/                    # 深度学习案例
│   ├── 04_dataloader_workers.py         # 实验4：DataLoader num_workers 对比
│   └── 06_feature_extraction.py        # 实验6：大规模特征提取向量化
│
├── 03_quant_finance/                    # 量化金融案例
│   ├── 07_factor_calculation.py         # 实验7：Alpha 因子并行计算
│   ├── 08_monte_carlo_pricing.py        # 实验8：蒙特卡洛期权定价
│   └── 09_vectorized_backtesting.py     # 实验9：向量化 vs 事件驱动回测
│
└── 04_custom_ops/                       # 自定义算子加速（统一用 EMA 递推对比）
    ├── 10_numba_jit.py                  # 实验10：Numba JIT（@jit nogil=True）
    ├── 11_cython_ema.py                 # 实验11：Cython（cdef + with nogil）
    ├── ema_cython.pyx                   # Cython 源文件
    ├── setup_cython.py                  # Cython 编译脚本
    ├── 12_pybind11_ema.py               # 实验12：pybind11 C++ 扩展
    ├── ema_cpp.cpp                      # pybind11 C++ 源文件
    └── 13_comparison.py                 # 实验13：四种方案横向汇总对比
```

## 实验说明

### 通用案例

| 文件 | 核心对比 | 关键结论 |
|------|----------|----------|
| `01_proof_of_gil.py` | CPU 任务多线程 vs 单线程；IO 任务多线程 vs 单线程 | GIL 对 CPU 任务无加速，对 IO 任务无影响 |
| `02_vectorization.py` | Python 循环 vs NumPy `np.sum`，单线程与多线程各跑一次 | NumPy 调用 C 扩展时释放 GIL，多线程可真正并行 |
| `03_multiprocessing.py` | 单线程 vs 多线程 vs 多进程跑质数/Collatz 任务 | 多进程每个进程有独立 GIL，CPU 任务可线性加速 |

### 深度学习案例

| 文件 | 核心对比 | 关键结论 |
|------|----------|----------|
| `04_dataloader_workers.py` | `num_workers=0/1/2/4` 的数据加载速度（磁盘数据集） | `num_workers` 本质是多进程，数据在磁盘时预处理真正并行；数据在内存时反而更慢 |
| `06_feature_extraction.py` | 串行逐样本 vs 多线程 vs 多进程 vs NumPy 向量化预处理（50K 样本，dim=2048） | 向量化消除 Python 循环，14x 加速；多进程 5x 但有 IPC 开销；多线程 GIL 限制仅 2x |

### 量化金融案例

| 文件 | 核心对比 | 关键结论 |
|------|----------|----------|
| `07_factor_calculation.py` | 串行 vs 多线程 vs joblib vs NumPy 向量化因子计算 | NumPy 向量化是因子计算最优方案，joblib 是改动最小的加速手段 |
| `08_monte_carlo_pricing.py` | 串行路径模拟 vs 多进程 vs NumPy 向量化 | NumPy 向量化蒙特卡洛速度提升 100x+ |
| `09_vectorized_backtesting.py` | 事件驱动 vs 向量化回测，串行与多线程各跑一次 | 向量化 ~20x 加速；向量化后每股 ~0.001s，任务太轻多线程反而无收益 |

### 自定义算子加速案例

统一任务：EMA（指数加权移动平均）递推，数组长度 100 万。此类有前后依赖的递推无法用 NumPy 直接广播，是 GIL 受害的典型代表；解法是将循环下沉到 C/C++ 层并主动释放 GIL。

| 文件 | 核心对比 | 关键结论 |
|------|----------|----------|
| `10_numba_jit.py` | Python vs `@jit(nogil=False)` vs `@jit(nogil=True)` 多线程 | 单线程 ~77x；`nogil=True` 多线程 ~3x；首次调用有 JIT 编译延迟 |
| `11_cython_ema.py` | Python vs Cython `cdef` vs Cython `with nogil` 多线程 | 单线程 ~47x；`with nogil` 多线程 ~3.2x；编译期 GIL 安全检查，零运行时依赖 |
| `12_pybind11_ema.py` | Python vs pybind11 持有 GIL vs `gil_scoped_release` 多线程 | 单线程 ~70x；`gil_scoped_release` 多线程 ~3.1x；适合对接已有 C++ 代码库 |
| `13_comparison.py` | 三种方案单线程 + 多线程统一汇总对比 | 性能接近，选型看场景：有 C++ 依赖选 pybind11，纯 Python 加速选 Numba/Cython |

## 参考资料

- [CPython 源码：GIL 实现](https://github.com/python/cpython/blob/main/Python/ceval_gil.c)
- [NumPy 源码：`Py_BEGIN_ALLOW_THREADS`](https://github.com/numpy/numpy)
- [PEP 703：Making the GIL Optional](https://peps.python.org/pep-0703/)
- [PyTorch DataLoader 文档](https://pytorch.org/docs/stable/data.html)
