# Python GIL 实验代码

配套博客文章的实验复现代码，涵盖三大场景：通用案例、深度学习、量化金融。

## 环境准备

```bash
pip install -r requirements.txt
```

> PyTorch 安装建议参考官网 https://pytorch.org，根据 CUDA 版本选择合适的命令。

## 目录结构

```
gil_experiments/
├── general/                       # 通用案例
│   ├── 01_proof_of_gil.py         # 实验1：用数据证明 GIL 的存在
│   ├── 02_vectorization.py        # 实验2：向量化——让计算逃离 GIL
│   └── 03_multiprocessing.py      # 实验3：multiprocessing 绕开 GIL
│
├── deep_learning/                 # 深度学习案例
│   ├── 01_dataloader_workers.py   # 实验4：DataLoader num_workers 对比
│   ├── 02_inference_parallelism.py # 实验5：CPU 推理并行策略对比
│   └── 03_feature_extraction.py   # 实验6：大规模特征提取策略对比
│
└── quant_finance/                 # 量化金融案例
    ├── 01_factor_calculation.py   # 实验7：Alpha 因子并行计算
    ├── 02_monte_carlo_pricing.py  # 实验8：蒙特卡洛期权定价
    └── 03_vectorized_backtesting.py # 实验9：向量化 vs 事件驱动回测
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
| `01_dataloader_workers.py` | `num_workers=0/1/2/4` 的数据加载速度 | `num_workers` 本质是多进程，预处理真正并行 |
| `02_inference_parallelism.py` | 串行 vs 多线程 vs 多进程 vs 大 batch 推理 | CPU 推理首选大 batch，让 BLAS 内部多线程发挥 |
| `03_feature_extraction.py` | 串行 vs 多线程预处理 vs 多进程 vs 向量化预处理 | 向量化消除 Python 循环，是特征提取的最优方案 |

### 量化金融案例

| 文件 | 核心对比 | 关键结论 |
|------|----------|----------|
| `01_factor_calculation.py` | 串行 vs 多线程 vs joblib vs NumPy 向量化因子计算 | NumPy 向量化是因子计算最优方案，joblib 是改动最小的加速手段 |
| `02_monte_carlo_pricing.py` | 串行路径模拟 vs 多进程 vs NumPy 向量化 | NumPy 向量化蒙特卡洛速度提升 100x+ |
| `03_vectorized_backtesting.py` | 事件驱动 vs 向量化回测，串行与多线程各跑一次 | 向量化双重获益：自身更快 + 多线程可并行 |

## 参考资料

- [CPython 源码：GIL 实现](https://github.com/python/cpython/blob/main/Python/ceval_gil.c)
- [NumPy 源码：`Py_BEGIN_ALLOW_THREADS`](https://github.com/numpy/numpy)
- [PEP 703：Making the GIL Optional](https://peps.python.org/pep-0703/)
- [PyTorch DataLoader 文档](https://pytorch.org/docs/stable/data.html)
