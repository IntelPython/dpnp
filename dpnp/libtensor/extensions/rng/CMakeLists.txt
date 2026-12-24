# -*- coding: utf-8 -*-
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

set(python_module_name _rng_impl)
set(_module_src
    # normal.cpp first: oneMKL's Philox helpers are static inline (internal
    # MKLD-20589), and the device link takes the inline engine helpers from the
    # first source, so later sources' kernels carry two engine copies (slow on
    # the OpenCL CPU with oneMKL 2026.2)
    ${CMAKE_CURRENT_SOURCE_DIR}/normal.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rng_py.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/sample.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/uniform.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exponential.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/gamma.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/binomial.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/discrete.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/noncentral.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/poisson.cpp
)

# a launch takes one work-item per 8 elements, which can exceed INT_MAX
build_dpnp_pybind11_ext(
    ${python_module_name}
    SOURCES ${_module_src}
    LARGE_RANGES
)

# the launches round their global size up to a multiple of 256, so the
# rounded-range copy DPC++ makes of every kernel would never run
target_compile_options(${python_module_name} PRIVATE -fsycl-range-rounding=disable)

# the samplers rely on IEEE rounding, which reassociation would change
if(WIN32)
    target_compile_options(${python_module_name} PRIVATE /clang:-fno-fast-math)
else()
    target_compile_options(${python_module_name} PRIVATE -fno-fast-math)
endif()

# the device RNG API is header-only, so no oneMKL or oneMath library is linked
if(_use_onemath)
    target_compile_options(${python_module_name} PRIVATE -DUSE_ONEMATH)
    target_include_directories(
        ${python_module_name}
        SYSTEM
        PRIVATE $<TARGET_PROPERTY:${ONEMATH_LIB},INTERFACE_INCLUDE_DIRECTORIES>
    )
else()
    target_include_directories(
        ${python_module_name}
        SYSTEM
        PRIVATE $<TARGET_PROPERTY:MKL::MKL_SYCL,INTERFACE_INCLUDE_DIRECTORIES>
    )
endif()
