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

import operator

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

_cmp_funcs = {
    "equal": operator.eq,
    "not_equal": operator.ne,
    "greater": operator.gt,
    "greater_equal": operator.ge,
    "less": operator.lt,
    "less_equal": operator.le,
}
_cmp_names = list(_cmp_funcs)


@pytest.mark.parametrize(
    "name, op1_dtype, op2_dtype",
    zip_params(
        _cmp_names,
        _all_dtypes + _all_dtypes,
        _all_dtypes + _all_dtypes[1:] + _all_dtypes[:1],
    )
    + [
        ("greater_equal", "b1", "b1"),
        ("less", "b1", "b1"),
        ("not_equal", "b1", "b1"),
        ("not_equal", "f2", "b1"),
        ("less", "i1", "b1"),
        ("not_equal", "i1", "b1"),
        ("less", "i2", "b1"),
        ("not_equal", "i2", "b1"),
        ("not_equal", "u1", "b1"),
        ("not_equal", "u2", "b1"),
        ("not_equal", "u4", "b1"),
        ("not_equal", "u8", "u8"),
        ("not_equal", "c8", "u4"),
        ("greater", "u8", "c8"),
        ("not_equal", "f2", "c8"),
        ("equal", "u2", "c16"),
    ],
)
def test_comparison_dtype_matrix(name, op1_dtype, op2_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op1_dtype, q)
    skip_if_dtype_not_supported(op2_dtype, q)
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    sz = 128
    # alternating zeros and ones give both equal and unequal operands
    ar1_np = (np.arange(sz) % 2).astype(op1_dtype)
    ar2_np = np.ones(sz, dtype=op2_dtype)
    ar1 = dpt.asarray(ar1_np)
    ar2 = dpt.ones_like(ar1, dtype=op2_dtype)

    r = dpt_fn(ar1, ar2)
    assert isinstance(r, dpt.usm_ndarray)
    expected = np_fn(ar1_np, ar2_np)
    assert _compare_dtypes(r.dtype, expected.dtype, sycl_queue=q)
    assert r.shape == ar1.shape
    assert (dpt.asnumpy(r) == expected).all()
    assert r.sycl_queue == ar1.sycl_queue

    # random data, so a misread stride changes the result
    rng = np.random.default_rng(42)
    ar4_np = rng.integers(0, 2, 2 * sz).astype(op2_dtype)
    ar4 = dpt.asarray(ar4_np)

    r = dpt_fn(ar1[::-1], ar4[::2])
    assert isinstance(r, dpt.usm_ndarray)
    assert _compare_dtypes(r.dtype, expected.dtype, sycl_queue=q)
    assert r.shape == ar1.shape
    assert (dpt.asnumpy(r) == np_fn(ar1_np[::-1], ar4_np[::2])).all()


@pytest.mark.parametrize(
    "name, op_dtype",
    zip_params(_cmp_names, ["c8", "c16"]) + [("not_equal", "c8")],
)
def test_comparison_complex_matrix(name, op_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op_dtype, q)
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    sz = 127
    rng = np.random.default_rng(42)
    ar1_np = rng.integers(0, 10, sz) + 1j * rng.integers(0, 10, sz)
    ar2_np = rng.integers(0, 10, sz) + 1j * rng.integers(0, 10, sz)
    ar1 = dpt.asarray(ar1_np, dtype=op_dtype)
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

    ar3 = dpt.asarray([1.0 + 9j, 2.0 + 0j, 2.0 + 1j, 2.0 + 2j], dtype=op_dtype)
    ar4 = dpt.asarray([2.0 + 0j, dpt.nan, dpt.inf, -dpt.inf], dtype=op_dtype)
    ar3_np = dpt.asnumpy(ar3)
    ar4_np = dpt.asnumpy(ar4)

    with np.errstate(invalid="ignore"):
        assert (dpt.asnumpy(dpt_fn(ar3, ar4)) == np_fn(ar3_np, ar4_np)).all()
        assert (dpt.asnumpy(dpt_fn(ar4, ar4)) == np_fn(ar4_np, ar4_np)).all()


@pytest.mark.parametrize("name", _cmp_names)
def test_comparison_complex_float(name):
    get_queue_or_skip()
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    ar1 = dpt.asarray([1.0 + 9j, 2.0 + 0j, 2.0 + 1j, 2.0 + 2j], dtype="c8")
    ar2 = dpt.full((4,), 2, dtype="f4")
    ar1_np = dpt.asnumpy(ar1)
    ar2_np = dpt.asnumpy(ar2)

    assert (dpt.asnumpy(dpt_fn(ar1, ar2)) == np_fn(ar1_np, ar2_np)).all()
    assert (dpt.asnumpy(dpt_fn(ar2, ar1)) == np_fn(ar2_np, ar1_np)).all()
    with np.errstate(invalid="ignore"):
        for tp in [dpt.nan, dpt.inf, -dpt.inf]:
            ar3 = dpt.full((4,), tp)
            ar3_np = dpt.asnumpy(ar3)
            r2 = dpt.asnumpy(dpt_fn(ar1, ar3))
            assert (r2 == np_fn(ar1_np, ar3_np)).all()
            r3 = dpt.asnumpy(dpt_fn(ar3, ar1))
            assert (r3 == np_fn(ar3_np, ar1_np)).all()


@pytest.mark.parametrize("name", _cmp_names)
def test_comparison_mixed_integer_kinds(name):
    get_queue_or_skip()
    dpt_fn, py_op = getattr(dpt, name), _cmp_funcs[name]

    x1 = dpt.flip(dpt.arange(-9, 1, dtype="i8"))
    x2 = dpt.arange(10, dtype="u8")
    # Python ints compare exactly, unlike a cast to a common dtype
    v1 = [int(v) for v in dpt.asnumpy(x1)]
    v2 = [int(v) for v in dpt.asnumpy(x2)]

    # u8 - i8
    expected = [py_op(a, b) for a, b in zip(v2, v1)]
    assert dpt.asnumpy(dpt_fn(x2, x1)).tolist() == expected
    # i8 - u8
    expected = [py_op(a, b) for a, b in zip(v1, v2)]
    assert dpt.asnumpy(dpt_fn(x1, x2)).tolist() == expected

    # Python scalar
    expected = [py_op(a, -1) for a in v2]
    assert dpt.asnumpy(dpt_fn(x2, -1)).tolist() == expected
    expected = [py_op(-1, a) for a in v2]
    assert dpt.asnumpy(dpt_fn(-1, x2)).tolist() == expected


@pytest.mark.parametrize("name", _cmp_names)
def test_comparison_very_large_py_int(name):
    get_queue_or_skip()
    dpt_fn, py_op = getattr(dpt, name), _cmp_funcs[name]

    py_int = dpt.iinfo(dpt.int64).max + 10

    x = dpt.asarray(3, dtype="u8")
    assert bool(py_op(py_int, x)) == py_op(py_int, 3)
    assert bool(dpt_fn(x, py_int)) == py_op(3, py_int)

    x = dpt.asarray(py_int, dtype="u8")
    assert bool(py_op(x, -1)) == py_op(py_int, -1)
    assert bool(dpt_fn(-1, x)) == py_op(-1, py_int)


@pytest.mark.parametrize("name", _cmp_names)
@pytest.mark.parametrize("py_int", [-(2**63) - 1, 2**64])
def test_comparison_py_int_out_of_int_range(name, py_int):
    get_queue_or_skip()
    dpt_fn = getattr(dpt, name)

    x = dpt.asarray(3, dtype="i8")
    with pytest.raises(OverflowError):
        dpt_fn(x, py_int)
    with pytest.raises(OverflowError):
        dpt_fn(py_int, x)


@pytest.mark.parametrize("dtype", _all_dtypes)
def test_not_equal_alignment(dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)

    n = 256
    s = dpt.concat((dpt.zeros(n, dtype=dtype), dpt.ones(n, dtype=dtype)))

    mask = s[:-1] != s[1:]
    (pos,) = dpt.nonzero(mask)
    assert pos.shape == (1,) and int(pos[0]) == n - 1

    out_arr = dpt.zeros(2 * n, dtype=mask.dtype)
    dpt.not_equal(s[:-1], s[1:], out=out_arr[1:])
    (pos,) = dpt.nonzero(out_arr)
    assert pos.shape == (1,) and int(pos[0]) == n
