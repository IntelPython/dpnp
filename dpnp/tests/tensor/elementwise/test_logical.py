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

import numpy as np
import pytest

import dpnp.tensor as dpt
from dpnp.tests.helper import zip_params

from ..helper import (
    get_queue_or_skip,
    skip_if_dtype_not_supported,
)
from .utils import (
    _all_dtypes,
    _compare_dtypes,
)

_logical_names = ["logical_and", "logical_or", "logical_xor"]


@pytest.mark.parametrize(
    "name, op1_dtype, op2_dtype",
    zip_params(
        _logical_names,
        _all_dtypes + _all_dtypes,
        _all_dtypes + _all_dtypes[1:] + _all_dtypes[:1],
    )
    + [
        (name, op1_dtype, "b1")
        for name in _logical_names
        for op1_dtype in ["i1", "u1", "i2", "u2", "u4", "u8", "f2"]
    ],
)
def test_logical_dtype_matrix(name, op1_dtype, op2_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op1_dtype, q)
    skip_if_dtype_not_supported(op2_dtype, q)
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    sz = 127
    rng = np.random.default_rng(42)
    ar1_np = rng.integers(0, 2, sz)
    ar1 = dpt.asarray(ar1_np, dtype=op1_dtype)
    ar2_np = rng.integers(0, 2, sz)
    ar2 = dpt.asarray(ar2_np, dtype=op2_dtype)

    r = dpt_fn(ar1, ar2)
    assert isinstance(r, dpt.usm_ndarray)

    expected = np_fn(ar1_np, ar2_np)
    assert _compare_dtypes(r.dtype, expected.dtype, sycl_queue=q)
    assert r.shape == ar1.shape
    assert (dpt.asnumpy(r) == expected).all()
    assert r.sycl_queue == ar1.sycl_queue

    r2 = dpt.empty_like(r, dtype=r.dtype)
    dpt_fn(ar1, ar2, out=r2)
    assert (dpt.asnumpy(r) == dpt.asnumpy(r2)).all()

    ar3 = dpt.zeros(sz, dtype=op1_dtype)
    ar4 = dpt.ones(2 * sz, dtype=op2_dtype)

    r = dpt_fn(ar3[::-1], ar4[::2])
    assert isinstance(r, dpt.usm_ndarray)
    expected = np_fn(np.zeros(1, dtype=op1_dtype), np.ones(1, dtype=op2_dtype))
    assert _compare_dtypes(r.dtype, expected.dtype, sycl_queue=q)
    assert r.shape == ar3.shape
    assert (dpt.asnumpy(r) == expected).all()

    r2 = dpt.empty_like(r, dtype=r.dtype)
    dpt_fn(ar3[::-1], ar4[::2], out=r2)
    assert (dpt.asnumpy(r) == dpt.asnumpy(r2)).all()


@pytest.mark.parametrize(
    "name, op_dtype",
    zip_params(_logical_names, ["c8", "c16"])
    + [("logical_or", "c8"), ("logical_xor", "c16")],
)
def test_logical_complex_matrix(name, op_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op_dtype, q)
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    sz = 127
    rng = np.random.default_rng(42)
    ar1_np = rng.integers(0, 2, sz) + 1j * rng.integers(0, 2, sz)
    ar1 = dpt.asarray(ar1_np, dtype=op_dtype)
    ar2_np = rng.integers(0, 2, sz) + 1j * rng.integers(0, 2, sz)
    ar2 = dpt.asarray(ar2_np, dtype=op_dtype)

    r = dpt_fn(ar1, ar2)
    expected = np_fn(ar1_np, ar2_np)
    assert _compare_dtypes(r.dtype, expected.dtype, sycl_queue=q)
    assert r.shape == expected.shape
    assert (dpt.asnumpy(r) == expected).all()

    r1 = dpt_fn(ar1[::-2], ar2[::2])
    expected1 = np_fn(ar1_np[::-2], ar2_np[::2])
    assert r1.shape == expected1.shape
    assert (dpt.asnumpy(r1) == expected1).all()

    ar3 = dpt.asarray(
        [
            2.0 + 0j,
            dpt.nan,
            dpt.nan * 1j,
            dpt.inf,
            dpt.inf * 1j,
            -dpt.inf,
            -dpt.inf * 1j,
        ],
        dtype=op_dtype,
    )
    ar4 = dpt.full(ar3.shape, fill_value=1.0 + 2j, dtype=op_dtype)
    ar3_np = dpt.asnumpy(ar3)
    ar4_np = dpt.asnumpy(ar4)

    with np.errstate(invalid="ignore"):
        assert (dpt.asnumpy(dpt_fn(ar3, ar4)) == np_fn(ar3_np, ar4_np)).all()
        assert (dpt.asnumpy(dpt_fn(ar4, ar4)) == np_fn(ar4_np, ar4_np)).all()


@pytest.mark.parametrize("name", _logical_names)
def test_logical_complex_float(name):
    get_queue_or_skip()
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    ar1 = dpt.asarray([1j, 1.0 + 9j, 2.0 + 0j, 2.0 + 1j], dtype="c8")
    ar2 = dpt.full(ar1.shape, 2, dtype="f4")
    ar1_np = dpt.asnumpy(ar1)
    ar2_np = dpt.asnumpy(ar2)

    assert (dpt.asnumpy(dpt_fn(ar1, ar2)) == np_fn(ar1_np, ar2_np)).all()
    assert (dpt.asnumpy(dpt_fn(ar2, ar1)) == np_fn(ar2_np, ar1_np)).all()
    with np.errstate(invalid="ignore"):
        for tp in [
            dpt.nan,
            dpt.nan * 1j,
            dpt.inf,
            dpt.inf * 1j,
            -dpt.inf,
            -dpt.inf * 1j,
        ]:
            ar3 = dpt.full(ar1.shape, tp)
            ar3_np = dpt.asnumpy(ar3)
            r2 = dpt.asnumpy(dpt_fn(ar1, ar3))
            assert (r2 == np_fn(ar1_np, ar3_np)).all()
            r3 = dpt.asnumpy(dpt_fn(ar3, ar1))
            assert (r3 == np_fn(ar3_np, ar1_np)).all()
