# ema_cython.pyx
# Cython 实现的 EMA 递推
#
# 编译方式：
#   python setup_cython.py build_ext --inplace
#
# Cython 的核心优化手段：
#   1. cdef 声明 C 类型变量，消除 Python 对象操作
#   2. np.ndarray[double, ndim=1] 类型注解让 Cython 直接访问 C buffer
#   3. 整个函数在 C 层执行，等价于手写 C 扩展
#   4. 添加 with nogil: 块可以显式释放 GIL，允许多线程并行

import numpy as np
cimport numpy as np

# 告诉 Cython：np.ndarray 的元素是 C double，可以直接访问内存
# 这是 pandas/scipy 内部实现 rolling 窗口的核心技术

def fast_ema(np.ndarray[double, ndim=1] close, int period):
    """
    Cython 实现的 EMA 递推。

    关键点：
    - `cdef double alpha`：声明为 C double，无 Python 对象开销
    - `cdef double[:] result`：typed memoryview，直接操作 C 内存布局
    - `cdef int i`：循环变量是 C int，比 Python int 快得多
    - 整个循环在 C 层执行，无 GIL 持有（只要不操作 Python 对象）
    """
    cdef double alpha = 2.0 / (period + 1)
    cdef double[:] result = np.empty(len(close), dtype=np.float64)
    cdef int i
    cdef int n = len(close)

    result[0] = close[0]
    for i in range(1, n):
        result[i] = alpha * close[i] + (1 - alpha) * result[i - 1]

    return np.asarray(result)


def fast_ema_nogil(np.ndarray[double, ndim=1] close, int period):
    """
    在 with nogil: 块中执行递推，显式释放 GIL。
    多线程场景下，多个线程可以同时执行此函数。

    注意：with nogil 块内不能有任何 Python 对象操作，
    否则 Cython 编译时会报错，这是一个编译期安全检查。
    """
    cdef double alpha = 2.0 / (period + 1)
    cdef double[:] result = np.empty(len(close), dtype=np.float64)
    cdef double[:] c = close   # 先拿到 memoryview，避免 nogil 块内访问 Python 对象
    cdef int i
    cdef int n = len(close)

    result[0] = c[0]

    # with nogil 块：释放 GIL，允许其他 Python 线程运行
    # 块内只能操作 C 变量和 memoryview，不能有任何 Python 对象
    with nogil:
        for i in range(1, n):
            result[i] = alpha * c[i] + (1 - alpha) * result[i - 1]

    return np.asarray(result)
