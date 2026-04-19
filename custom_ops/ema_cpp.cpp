// ema_cpp.cpp
// pybind11 C++ 实现的 EMA 递推
//
// 编译方式（自动，由 12_pybind11_ema.py 调用）：
//   c++ -O3 -Wall -shared -fPIC \
//       $(python3 -m pybind11 --includes) \
//       $(python3-config --includes --ldflags) \
//       ema_cpp.cpp -o ema_cpp$(python3-config --extension-suffix)
//
// 手动编译（macOS）：
//   c++ -O3 -Wall -shared -fPIC \
//       $(python3 -m pybind11 --includes) \
//       ema_cpp.cpp -o ema_cpp.so \
//       -undefined dynamic_lookup

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// ──────────────────────────────────────────────
// 版本 1：持有 GIL（默认行为）
// ──────────────────────────────────────────────

py::array_t<double> fast_ema(py::array_t<double> close, int period) {
    // request() 获取底层 C buffer 信息，无拷贝
    auto buf = close.request();
    if (buf.ndim != 1)
        throw std::runtime_error("Input must be 1-D");

    double* ptr = static_cast<double*>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);
    double alpha = 2.0 / (period + 1);

    // 分配输出数组（直接操作 C 内存，无 Python 对象开销）
    py::array_t<double> result(n);
    auto res_buf = result.request();
    double* res = static_cast<double*>(res_buf.ptr);

    res[0] = ptr[0];
    for (int i = 1; i < n; ++i) {
        res[i] = alpha * ptr[i] + (1.0 - alpha) * res[i - 1];
    }

    return result;
}

// ──────────────────────────────────────────────
// 版本 2：释放 GIL（多线程可并行）
// ──────────────────────────────────────────────

py::array_t<double> fast_ema_nogil(py::array_t<double> close, int period) {
    auto buf = close.request();
    double* ptr = static_cast<double*>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);
    double alpha = 2.0 / (period + 1);

    py::array_t<double> result(n);
    auto res_buf = result.request();
    double* res = static_cast<double*>(res_buf.ptr);

    // 在释放 GIL 之前，确保所有 Python 对象操作已完成
    // gil_scoped_release：RAII 风格，构造时释放 GIL，析构时重新获取
    {
        py::gil_scoped_release release;

        // GIL 已释放：这里只操作原始 C 指针，不涉及任何 Python 对象
        // 多个线程可以同时执行到这里，真正并行
        res[0] = ptr[0];
        for (int i = 1; i < n; ++i) {
            res[i] = alpha * ptr[i] + (1.0 - alpha) * res[i - 1];
        }

    }   // GIL 在这里自动重新获取

    return result;
}

// ──────────────────────────────────────────────
// 注册模块
// ──────────────────────────────────────────────

PYBIND11_MODULE(ema_cpp, m) {
    m.doc() = "pybind11 实现的 EMA 递推";

    m.def("fast_ema", &fast_ema,
          py::arg("close"), py::arg("period"),
          "EMA 递推（持有 GIL，单线程安全）");

    m.def("fast_ema_nogil", &fast_ema_nogil,
          py::arg("close"), py::arg("period"),
          "EMA 递推（释放 GIL，多线程可并行）");
}
