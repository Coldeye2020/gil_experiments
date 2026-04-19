"""
编译 Cython 扩展：
    python setup_cython.py build_ext --inplace

依赖：
    pip install cython numpy
"""

from setuptools import setup
from Cython.Build import cythonize
import numpy as np

setup(
    ext_modules=cythonize(
        "ema_cython.pyx",
        compiler_directives={
            "language_level": "3",
            # boundscheck=False：关闭数组越界检查，提升性能（生产环境慎用）
            "boundscheck": False,
            # wraparound=False：关闭负索引支持，提升性能
            "wraparound": False,
        },
    ),
    include_dirs=[np.get_include()],
)
