.. _quick_start_guide:
.. include:: ./ext_links.txt

.. |copy| unicode:: U+000A9

.. |trade| unicode:: U+2122

=================
Quick Start Guide
=================

Installation
============

Install Package from conda-forge or PyPI
----------------------------------------

You will need one of the commands below:

Conda:

.. code-block:: bash

    conda install dpnp -c conda-forge --override-channels

Pip:

.. code-block:: bash

    python -m pip install dpnp

These commands install dpnp package along with its dependencies, including
``dpctl`` package with `Data Parallel Control Library`_ and all required
compiler runtimes and OneMKL.

.. warning::
    Packages from the **conda-forge** channel might not work correctly when used in an environment where packages from the
    ``anaconda`` default channel have been installed. It is
    advisable to use the `miniforge <https://github.com/conda-forge/miniforge>`__ installer for ``conda``/``mamba``, as it comes with
    ``conda-forge`` as the only default channel.

.. note::
   Before installing with conda or pip it is strongly advised to update ``conda`` and ``pip`` to latest versions


Build from source
-----------------

For Conda package builds, local development installs, and custom SYCL targets,
see the :doc:`guide to building dpnp from source <building_from_source>`.


Examples
========

The examples below demonstrates a simple usage of the Data Parallel Extension for NumPy*

.. literalinclude:: ../examples/example_sum.py
  :linenos:
  :language: python
  :lines: 37-
  :caption: How to create an array and to sum the elements

.. literalinclude:: ../examples/example_cfd.py
  :linenos:
  :language: python
  :lines: 36-
  :caption: How to create an array on the specific device type and how the next computations follow it

More examples on how to use ``dpnp`` can be found in ``dpnp/examples``.


Requirements
============

Device Drivers
--------------

To start programming data parallel devices beyond CPU, you will need
an appropriate hardware. The Data Parallel Extension for NumPy* works fine
on Intel |copy| laptops with integrated graphics. In majority of cases,
your Windows*-based laptop already has all necessary device drivers installed.
But if you want the most up-to-date driver, you can always
`update it to the latest one <https://www.intel.com/content/www/us/en/download-center/home.html>`_.
Follow device driver installation instructions to complete the step.


Python Interpreter
------------------

You will need Python 3.11, 3.12, 3.13, 3.14 or 3.15 installed on your system.
If you do not have one yet the easiest way to do that is to install
`Intel Distribution for Python*`_. It installs all essential Python numerical
and machine learning packages optimized for the Intel hardware, including
Data Parallel Extension for NumPy*.
If you have Python installation from another vendor, it is fine too. All you
need is to install Data Parallel Extension for NumPy* manually as shown
in the Installation section above.


Command-Line Interface
======================

The ``python -m dpnp`` command provides options to query the include paths
needed when building C++ extensions with dpnp:

.. code-block:: bash

    python -m dpnp --includes            # print -I flag for dpnp include directory
    python -m dpnp --include-dir         # print path to dpnp include directory
    python -m dpnp --tensor-includes     # print -I flag for libtensor include directory
    python -m dpnp --tensor-include-dir  # print path to libtensor include directory

These options are useful when building pybind11 extensions that use
``dpnp4pybind11.hpp`` or libtensor kernel headers. Such extensions must be
compiled as C++20 or later.


Testing
=======

To run the test suite from the source tree, after building the package as
described in the :doc:`build guide <building_from_source>`, run:

.. code-block:: bash

    python -m pytest dpnp/tests

To run the tests of an installed ``dpnp`` package, run:

.. code-block:: bash

    python -m pytest --pyargs dpnp.tests
