.. _building_from_source:
.. include:: ./ext_links.txt

=========================
Building dpnp from Source
=========================

This guide covers building a Conda package, installing an editable build for
development, and enabling non-Intel SYCL targets. For a released package, see
the :doc:`quick start guide <quick_start_guide>`.

Prerequisites
=============

Use a supported Python version (3.11 through 3.15) and an Intel oneAPI DPC++
compiler. The default build targets Intel devices. Install the appropriate
device drivers for the hardware you want to use. The source build also needs a
compatible ``dpctl`` build; the Conda environments below install the development
build from ``dppy/label/dev``.

For DPC++ setup and device-driver details, see the `dpctl build guide
<https://intelpython.github.io/dpctl/latest/contributor_guides/building.html>`_.

Build a Conda package
=====================

Create an environment with ``conda-build``:

.. code-block:: bash

    conda create -n build-env conda-build
    conda activate build-env

Build ``dpnp`` from the source tree, using the development build of ``dpctl``:

.. code-block:: bash

    conda-build conda-recipe -c dppy/label/dev -c conda-forge --override-channels --python 3.14

Install the package produced in the local Conda channel:

.. code-block:: bash

    conda install dpnp -c local -c dppy/label/dev -c conda-forge --override-channels

Install an editable build
=========================

The build backend is ``scikit-build-core``, so ``pip`` builds and installs
``dpnp``, and an editable install is one flag away. Create the environment for
your operating system.

Linux
-----

.. code-block:: bash

    conda create -n build-env dpctl cython cython-cmake dpcpp_linux-64 mkl-devel-dpcpp tbb-devel \
          cmake scikit-build-core setuptools-scm ninja pytest ocl-icd-system                     \
          -c dppy/label/dev -c conda-forge --override-channels
    conda activate build-env

Windows
-------

.. code-block:: bat

    conda create -n build-env dpctl cython cython-cmake dpcpp_win-64 mkl-devel-dpcpp tbb-devel   ^
          cmake scikit-build-core setuptools-scm ninja pytest khronos-opencl-icd-loader          ^
          -c dppy/label/dev -c conda-forge --override-channels
    conda activate build-env

Build and install on Linux:

.. code-block:: bash

    CC=icx CXX=icpx python -m pip install --no-build-isolation -e .

Build and install on Windows. The activation of the Conda environment sets up
the Visual Studio build environment, which the build needs, and selects a
Visual Studio generator, which the commands replace with Ninja:

.. code-block:: bat

    set CMAKE_GENERATOR=Ninja
    set CMAKE_GENERATOR_PLATFORM=
    set CMAKE_GENERATOR_TOOLSET=
    set CC=icx
    set CXX=icx
    python -m pip install --no-build-isolation -e .

Without ``-e``, the same command makes a regular install. The build is kept in
``build/``, so running the same command again after a change of the C++ or
Cython sources rebuilds only what the change affects.

For either operating system, the project also provides a build script:

.. code-block:: bash

    python scripts/build_locally.py

Build for custom SYCL targets
=============================

The default build supports Intel devices. NVIDIA and AMD targets use the
open-source Intel LLVM SYCL compiler; its nightly builds include CUDA support,
while the HIP backend requires a source build. Build ``dpctl`` with support for the
same target. See the ``dpctl`` documentation for `building from source
<https://intelpython.github.io/dpctl/latest/contributor_guides/building.html>`_
and `building for custom SYCL targets
<https://intelpython.github.io/dpctl/latest/beginners_guides/installation.html#building-for-custom-sycl-targets>`_.

Run the examples from the repository root. Set ``SYCL_ROOT`` to the directory
containing the open-source compiler's ``bin`` directory. Select that compiler
explicitly to override the default ``icx`` and ``icpx``.

CUDA
----

Use ``--target-cuda`` to build for NVIDIA GPUs. To target a specific
architecture, such as ``sm_80``, pass it explicitly:

.. code-block:: bash

    python scripts/build_locally.py --c-compiler=clang --cxx-compiler=clang++ \
        --compiler-root="$SYCL_ROOT/bin" \
        --cmake-opts="-DIntelSYCL_DIR=$PWD/dpnp/backend/cmake/Modules" \
        --target-cuda=sm_80

Without an architecture, the build uses ``sm_50``. That target supports a wider
range of NVIDIA GPUs but cannot use newer CUDA features. See NVIDIA's
`compute capability table <https://developer.nvidia.com/cuda-gpus>`_ to map a
GPU model to its architecture.

AMD
---

Use ``--target-hip=<arch>`` to build for AMD GPUs. The build takes
one architecture at a time. To find the architecture name for an
installed GPU, run:

.. code-block:: bash

    rocminfo | grep 'Name: *gfx.*'

Then pass one of the reported names, such as ``gfx90a``:

.. code-block:: bash

    python scripts/build_locally.py --c-compiler=clang --cxx-compiler=clang++ \
        --compiler-root="$SYCL_ROOT/bin" \
        --cmake-opts="-DIntelSYCL_DIR=$PWD/dpnp/backend/cmake/Modules" \
        --target-hip=gfx90a

Multiple targets
----------------

The build script can enable CUDA and AMD targets together:

.. code-block:: bash

    python scripts/build_locally.py --c-compiler=clang --cxx-compiler=clang++ \
        --compiler-root="$SYCL_ROOT/bin" \
        --cmake-opts="-DIntelSYCL_DIR=$PWD/dpnp/backend/cmake/Modules" \
        --target-cuda --target-hip=gfx90a

Either custom target enables oneMath. You can also pass ``--onemath`` to
enable its interfaces for an Intel-target build. By default, CMake fetches the
version pinned by dpnp (oneMath v0.9); pass ``--onemath-dir=<path>`` to use a
local oneMath checkout instead. CUDA builds enable cuBLAS, cuSOLVER, cuFFT,
and cuSPARSE. HIP builds enable rocBLAS, rocSOLVER, and rocFFT.

For test commands, see the :doc:`quick start guide <quick_start_guide>`.
