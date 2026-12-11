Building and using the CUDA backend {#tutorial_triton_cuda_first_use}
===================================

Build and install the CUDA backend for C++ GpuMat applications. Choose a CUDA
toolkit and driver that support the actual device. A cache miss also needs a
compatible Triton compiler. PyTorch is not required. See
@ref triton_runtime_toolchain for compiler selection,
ABI, cache and resource-location rules.

@anchor tutorial_triton_h20_first_use

A configuration example is Linux x86_64, NVIDIA H20 (`sm_90`), CUDA Toolkit 12.8
and Triton 3.6.0. These values describe a build configuration, not a test result
for every machine or source revision. Follow the
[OpenCV Linux installation guide](https://docs.opencv.org/5.x/d7/d9f/tutorial_linux_install.html)
for general prerequisites. Record the actual driver and loaded libraries when
validating a build.

Quick build
-----------

Choose matching OpenCV and contrib sources. Keep build and install directories
outside the source tree. Select a Python interpreter that imports Triton 3.6.0
for JIT compilation. The developer build below also enables OpenCV's Python
bindings, which have their own interpreter setting.

```sh
cmake -S <opencv> -B <build> -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=<install> \
  -DOPENCV_EXTRA_MODULES_PATH=<opencv_contrib>/modules \
  -DBUILD_LIST=core,imgproc,cudev,triton \
  -DBUILD_opencv_triton=ON -DTRITON_BACKEND=cuda -DWITH_CUDA=ON \
  -DCUDA_TOOLKIT_ROOT_DIR=<cuda-toolkit> \
  -DCUDA_ARCH_BIN=<compute-capability> -DCUDA_ARCH_PTX= \
  -DTRITON_PYTHON_EXECUTABLE=<compiler-python> \
  -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF
cmake --build <build> --parallel
cmake --install <build>
```

For the H20 example, use CUDA 12.8 and `CUDA_ARCH_BIN=9.0`.
Check the CMake summary for the selected CUDA toolkit, device architecture and
module list. `TRITON_PYTHONPATH` is optional if the compiler interpreter already
imports the intended Triton package. Kernels are compiled on first use, rather
than during the OpenCV build. For deployment with precompiled artifacts, see
@ref triton_runtime_toolchain for runtime-only configuration and cache identity.

Developer build
---------------

Reconfigure the quick build to add Python bindings, samples, tests and native CUDA comparisons:

Select a Python environment with NumPy, matching development headers and Triton
3.6.0. Set `PYTHON3_EXECUTABLE` to the binding interpreter and
`TRITON_PYTHON_EXECUTABLE` to the compiler interpreter.

```sh
cmake -S <opencv> -B <build> \
  -DBUILD_LIST=core,imgproc,imgcodecs,cudev,triton,python3,python_bindings_generator,ts,cudawarping,cudaimgproc \
  -DPYTHON3_EXECUTABLE=<binding-python> \
  -DTRITON_PYTHON_EXECUTABLE=<compiler-python> \
  -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON -DBUILD_PERF_TESTS=ON \
  -DINSTALL_TESTS=ON -DTRITON_PERF_WITH_NATIVE_BASELINE=ON
cmake --build <build> --parallel
cmake --install <build>
```

Native comparisons use `cudawarping` and `cudaimgproc` as performance dependencies.
`TRITON_PERF_WITH_NATIVE_BASELINE` defaults to `OFF`. Select the accuracy and
performance cases using the [validation guide][validation].

`cudev` is required by OpenCV's CUDA build. It provides CUDA template support
and is unrelated to cuBLAS or cuFFT. `BUILD_LIST` is an allowlist: setting
`BUILD_opencv_cudawarping=ON` or `BUILD_opencv_cudaimgproc=ON` alone does not
select a module excluded from that list. Confirm the final `To be built` list
and the registered native perf tests before claiming a comparison.

For a minimal toolkit without cuBLAS/cuFFT development headers, these three
operations and their CUDA timing comparisons can be built with
`-DWITH_CUBLAS=OFF -DWITH_CUFFT=OFF`. Keep `cudev` enabled. These switches disable
BLAS/FFT functionality elsewhere; they do not disable NPP or Triton.

If the Python summary has `Libraries: NO`, no NumPy path, or `python3` is absent
from `To be built`, stop before building. Install matching Python development
files, or pass the selected interpreter's paths explicitly:

```sh
<venv>/bin/python -c 'import sysconfig, numpy; print(sysconfig.get_path("include")); print(sysconfig.get_config_var("LIBDIR") + "/" + sysconfig.get_config_var("LDLIBRARY")); print(numpy.get_include())'
```

Reconfigure with `-DPYTHON3_INCLUDE_DIR=<include>`,
`-DPYTHON3_LIBRARY=<library>` and `-DPYTHON3_NUMPY_INCLUDE_DIRS=<numpy-include>`.
If Python detection was cached before its dependencies were installed, clear
only those cached results using `cmake -U 'PYTHON3*' -S OPENCV_SOURCE -B BUILD_DIR`
**together with all the Python selection arguments above**, then inspect the
summary again. Do not substitute another installation's `cv2` for missing bindings.

Use the installed module
------------------------

Select the installed OpenCV library and Python paths for the local installation
layout. For the layout shown by CMake above, for example:

```sh
export CUDA_VISIBLE_DEVICES=<available-physical-device>
export LD_LIBRARY_PATH=<install>/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=<install>/lib/python3.12/site-packages:${PYTHONPATH:-}
export OPENCV_TRITON_CACHE_DIR=<writable-cache>
```

Use your interpreter's actual `python3.X` directory, not another Python version.
Repeat these exports in a new terminal. For an installation check, leave
`OPENCV_TRITON_RESOURCES` unset and use the installed `cv2`. Check
`cv2.__file__`, the loaded native extension path and
`cv2.getBuildInformation()` to avoid importing another OpenCV installation.
When using OpenCV's package loader, `cv2._native.__file__` identifies the native
extension as well as `cv2.__file__` identifying the loader.

The developer build provides samples using public GpuMat calls and explicit streams:

```sh
<build>/bin/example_triton_resize
<build>/bin/example_triton_cvtcolor
<build>/bin/example_triton_warpaffine
```

A Python pipeline can use the same operations:

```python
import cv2 as cv
import numpy as np

assert hasattr(cv, "triton"), "Select an OpenCV installation with Triton bindings"
assert cv.triton.backendName() == "cuda-jit", "This example requires the CUDA backend"
stream = cv.cuda_Stream()
image = np.random.default_rng(7).integers(0, 256, (96, 128, 3), dtype=np.uint8)
src = cv.cuda_GpuMat()
src.upload(image, stream)
small = cv.triton.resize(src, (64, 48), interpolation=cv.INTER_LINEAR, stream=stream)
gray = cv.triton.cvtColor(small, cv.COLOR_BGR2GRAY, stream=stream)
matrix = np.eye(2, 3, dtype=np.float64)
warped = cv.triton.warpAffine(gray, matrix, (64, 48),
                             flags=cv.INTER_NEAREST, stream=stream)
stream.waitForCompletion()
result = warped.download()
```

Retain inputs and outputs until stream completion. Captured images must remain
valid throughout every later replay that uses them. For transparent borders,
initialize the destination before calling warpAffine. See
@ref tutorial_triton_warpaffine for reference arithmetic and accuracy bounds.

Tests and performance
---------------------

The developer build provides CUDA Python bindings, samples, `opencv_test_triton`
and `opencv_perf_triton`. Set `PYTHON3_EXECUTABLE` and
`TRITON_PYTHON_EXECUTABLE` to the selected binding/compiler interpreters. Use the
[validation guide][validation] for test discovery, filters, extended cases and
performance timing. Python tests use OpenCV's test helpers under
`<opencv>/modules/python/test`.

Installation and cache checks
-----------------------------

Use the installed headers in an independent C++ consumer. Check the selected
Python extension and loaded libraries after moving an installation prefix.

Follow @ref triton_runtime_toolchain for separate empty-cache, persisted-cache
without compiler, and empty-cache without compiler checks. See
@ref tutorial_triton_validation for accuracy/performance scope and evidence
requirements. Save results with the actual machine, device, driver, toolkit,
compiler and source/artifact identities; this tutorial does not certify them.

For example, save the following as `consumer/main.cpp`:

```cpp
#include <opencv2/triton.hpp>
#include <opencv2/core.hpp>
#include <iostream>

int main()
{
    if (!cv::triton::haveBackend()) return 1;
    cv::Mat host(96, 128, CV_8UC3, cv::Scalar(64, 128, 192));
    cv::cuda::GpuMat src(host), dst;
    cv::cuda::Stream stream;  // Optional: omit the argument to use the default stream.
    cv::triton::resize(src, dst, cv::Size(64, 48), 0, 0,
                       cv::INTER_LINEAR, stream);
    stream.waitForCompletion();
    cv::Mat result;
    dst.download(result);
    std::cout << result.size() << "\n";
    return result.size() == cv::Size(64, 48) ? 0 : 2;
}
```

Save this as `consumer/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.16)
project(triton_consumer LANGUAGES CXX)
find_package(OpenCV REQUIRED COMPONENTS core imgproc triton)
add_executable(triton_consumer main.cpp)
target_include_directories(triton_consumer PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(triton_consumer PRIVATE ${OpenCV_LIBS})
```

Build against the installed package, with the environment exports above:

```sh
cmake -S consumer -B consumer-build -G Ninja \
  -DOpenCV_DIR=<install>/lib/cmake/opencv5
cmake --build consumer-build --parallel
OPENCV_TRITON_CACHE_DIR=<new-empty-cache> consumer-build/triton_consumer
OPENCV_TRITON_CACHE_DIR=<new-empty-cache> \
  OPENCV_TRITON_PYTHON=/nonexistent/triton-python consumer-build/triton_consumer
```

The second command uses the same persisted cache in a new process and must
succeed without the compiler interpreter. Repeat with a **different** empty
cache and the nonexistent interpreter to verify a visible `toolchain_unavailable`
exception. That last command is expected to exit with an error, not succeed or
silently fall back. These checks exercise the module artifact cache; they do not
measure a fully cold compiler cache.

<!--
@cond
-->
[validation]: ../doc/validation.markdown
<!--
@endcond
[validation]: @ref tutorial_triton_validation
@cond
-->
<!-- @endcond -->
