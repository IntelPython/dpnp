# *****************************************************************************
# Copyright (c) 2026, Intel Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# - Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# - Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# - Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
# THE POSSIBILITY OF SUCH DAMAGE.
# *****************************************************************************

import argparse
import importlib.util
import os
import os.path
import sys


def _dpnp_dir() -> str:
    # Not dpnp's own directory: an editable install keeps the Python files in
    # the source tree, and the headers and CMake files next to the compiled
    # modules, in site-packages
    origin = importlib.util.find_spec("dpnp.libtensor._tensor_impl").origin
    return os.path.dirname(os.path.dirname(os.path.abspath(origin)))


def get_include_dir() -> str:
    """Returns path to dpnp include directory containing dpnp4pybind11.hpp"""
    return os.path.join(_dpnp_dir(), "include")


def print_include_flags() -> None:
    """Prints include flags for dpnp headers"""
    print("-I " + get_include_dir())


def get_tensor_include_dir() -> str:
    """Returns path to dpnp libtensor include directory"""
    libtensor_dir = os.path.join(_dpnp_dir(), "libtensor", "include")
    return libtensor_dir


def print_tensor_include_flags() -> None:
    """Prints include flags for dpnp tensor library"""
    libtensor_dir = get_tensor_include_dir()
    print("-I " + libtensor_dir)


def print_cmake_dir() -> None:
    """Prints directory with dpnp-config.cmake"""
    dpnp_dir = _dpnp_dir()
    cmake_dir = os.path.join(dpnp_dir, "resources", "cmake")
    print(cmake_dir)


def main() -> None:
    """Main entry-point."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--includes",
        action="store_true",
        help="Include flags for dpnp headers.",
    )
    parser.add_argument(
        "--include-dir",
        action="store_true",
        help="Path to dpnp include directory.",
    )
    parser.add_argument(
        "--tensor-includes",
        action="store_true",
        help="Include flags for dpnp libtensor headers.",
    )
    parser.add_argument(
        "--tensor-include-dir",
        action="store_true",
        help="Path to dpnp libtensor include directory.",
    )
    parser.add_argument(
        "--cmakedir",
        action="store_true",
        help="CMake module directory, ideal for setting -DDpnp_ROOT in CMake.",
    )
    args = parser.parse_args()
    if not sys.argv[1:]:
        parser.print_help()
    if args.includes:
        print_include_flags()
    if args.include_dir:
        print(get_include_dir())
    if args.tensor_includes:
        print_tensor_include_flags()
    if args.tensor_include_dir:
        print(get_tensor_include_dir())
    if args.cmakedir:
        print_cmake_dir()


if __name__ == "__main__":
    main()
