Build Guide
===========

This guide describes how to build ``dpnp`` from source and customize common build configurations.

Prerequisites
-------------

- Intel® oneAPI DPC++/C++ Compiler (``icx`` / ``icpx``)
- Intel® oneAPI Math Kernel Library (oneMKL)
- CMake (3.22+) and Ninja
- Python 3.10+ with ``cython``, ``scikit-build-core``, ``numpy``, and ``dpctl``

Standard Editable Build
-----------------------

Activate your oneAPI and Python environments, then run:

.. code-block:: bash

   pip install --no-build-isolation --no-deps -e .

Common CMake / Build Options
----------------------------

You can pass CMake arguments via ``CMAKE_ARGS`` or ``--config-settings``:

- **Debug build**:

  .. code-block:: bash

     CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Debug" pip install --no-build-isolation --no-deps -e .

- **Custom oneMKL root**:

  .. code-block:: bash

     MKLROOT=/path/to/mkl pip install --no-build-isolation --no-deps -e .

- **Running tests after build**:

  .. code-block:: bash

     pytest tests/