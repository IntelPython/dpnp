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
from dpnp.tensor._type_utils import _can_cast

from ..helper import (
    get_queue_or_skip,
    skip_if_dtype_not_supported,
)
from .utils import _integral_dtypes

_logic_ops = {
    "bitwise_and": operator.iand,
    "bitwise_or": operator.ior,
    "bitwise_xor": operator.ixor,
}
_shift_ops = {
    "bitwise_left_shift": operator.ilshift,
    "bitwise_right_shift": operator.irshift,
}
_np_names = {
    "bitwise_left_shift": "left_shift",
    "bitwise_right_shift": "right_shift",
}


def _np_fn(name):
    return getattr(np, _np_names.get(name, name))


def _signed_range(dt, sz, n):
    begin = -sz if dpt.iinfo(dt).min < 0 else 0
    return np.arange(begin, begin + n, dtype=dt)


@pytest.mark.parametrize("name", list(_logic_ops))
@pytest.mark.parametrize("op_dtype", _integral_dtypes)
def test_bitwise_logic(name, op_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op_dtype, q)
    dpt_fn, np_fn = getattr(dpt, name), _np_fn(name)

    # contiguous
    x1_np = _signed_range(op_dtype, 7, 14)
    x2_np = _signed_range(op_dtype, 7, 14)
    r = dpt_fn(dpt.asarray(x1_np), dpt.asarray(x2_np))
    assert isinstance(r, dpt.usm_ndarray)
    assert (dpt.asnumpy(r) == np_fn(x1_np, x2_np)).all()

    # strided
    x1_np = _signed_range(op_dtype, 11, 22)
    x2_np = _signed_range(op_dtype, 11 // 2, 22)
    x1 = dpt.asarray(x1_np)[::2]
    x2 = dpt.asarray(x2_np)[::-2]
    r = dpt_fn(x1, x2)
    assert isinstance(r, dpt.usm_ndarray)
    assert (dpt.asnumpy(r) == np_fn(x1_np[::2], x2_np[::-2])).all()


@pytest.mark.parametrize("name", list(_logic_ops))
def test_bitwise_logic_bool(name):
    get_queue_or_skip()

    x1 = dpt.asarray([True, False])
    x2 = dpt.asarray([False, True])

    r_bw = getattr(dpt, name)(x1[:, dpt.newaxis], x2[dpt.newaxis])
    r_lo = getattr(dpt, name.replace("bitwise", "logical"))(
        x1[:, dpt.newaxis], x2[dpt.newaxis]
    )
    assert dpt.all(dpt.equal(r_bw, r_lo))


# u8 and a signed integer have no common integer type
_shift_dtype_pairs = [
    (dt1, dt2)
    for dt1 in _integral_dtypes
    for dt2 in _integral_dtypes
    if dt1 == dt2 or "u8" not in (dt1, dt2)
]


@pytest.mark.parametrize("name", list(_shift_ops))
@pytest.mark.parametrize("op1_dtype, op2_dtype", _shift_dtype_pairs)
def test_bitwise_shift_dtype_matrix(name, op1_dtype, op2_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op1_dtype, q)
    skip_if_dtype_not_supported(op2_dtype, q)
    dpt_fn, np_fn = getattr(dpt, name), _np_fn(name)

    # contiguous
    x1_np = _signed_range(op1_dtype, 7, 14)
    x2_np = np.arange(0, 14, dtype=op2_dtype)
    x1, x2 = dpt.asarray(x1_np), dpt.asarray(x2_np)
    r = dpt_fn(x1, x2)
    assert isinstance(r, dpt.usm_ndarray)
    assert r.sycl_queue == x1.sycl_queue
    assert r.sycl_queue == x2.sycl_queue
    r_np = np_fn(x1_np, x2_np)
    assert r.dtype == r_np.dtype
    assert (dpt.asnumpy(r) == r_np).all()

    # strided
    full = _signed_range(op1_dtype, 11, 22)
    x1, x1_np = dpt.asarray(full)[::-2], full[::-2]
    x2 = dpt.arange(0, 22, dtype=op2_dtype)[::2]
    x2_np = np.arange(0, 22, dtype=op2_dtype)[::2]
    r = dpt_fn(x1, x2)
    assert isinstance(r, dpt.usm_ndarray)
    assert r.sycl_queue == x1.sycl_queue
    assert r.sycl_queue == x2.sycl_queue
    r_np = np_fn(x1_np, x2_np)
    assert r.dtype == r_np.dtype
    assert (dpt.asnumpy(r) == r_np).all()


@pytest.mark.parametrize("name", list(_shift_ops))
@pytest.mark.parametrize("op_dtype", _integral_dtypes)
def test_bitwise_shift_range(name, op_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op_dtype, q)

    x = dpt.ones(255, dtype=op_dtype)
    y = dpt.asarray(64, dtype=op_dtype)

    z = getattr(dpt, name)(x, y)
    assert dpt.all(dpt.equal(z, 0))


_inplace_cases = [
    (name, dt1, dt2)
    for name, dts in [(n, ["?"] + _integral_dtypes) for n in _logic_ops]
    + [(n, _integral_dtypes) for n in _shift_ops]
    for dt1 in dts
    for dt2 in dts
]


@pytest.mark.parametrize("name, op1_dtype, op2_dtype", _inplace_cases)
def test_bitwise_inplace_dtype_matrix(name, op1_dtype, op2_dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(op1_dtype, q)
    skip_if_dtype_not_supported(op2_dtype, q)
    dpt_fn = getattr(dpt, name)
    inplace_op = {**_logic_ops, **_shift_ops}[name]

    sz = 127
    # the value of ones op ones does not depend on the dtypes
    expected = _np_fn(name)(
        np.ones(1, dtype=op1_dtype), np.ones(1, dtype=op1_dtype)
    )[0]

    def _ones(dt, n=sz):
        return dpt.ones(n, dtype=dt, sycl_queue=q)

    dev = q.sycl_device
    _fp16 = dev.has_aspect_fp16
    _fp64 = dev.has_aspect_fp64

    # operators permit same kind style casting
    ar1, ar2 = _ones(op1_dtype), _ones(op2_dtype)
    if _can_cast(ar2.dtype, ar1.dtype, _fp16, _fp64, casting="same_kind"):
        inplace_op(ar1, ar2)
        assert dpt.all(ar1 == expected)

        ar3 = _ones(op1_dtype)[::-1]
        ar4 = _ones(op2_dtype, 2 * sz)[::2]
        inplace_op(ar3, ar4)
        assert dpt.all(ar3 == expected)
    else:
        with pytest.raises(ValueError):
            inplace_op(ar1, ar2)

    # out is the first argument: the in-place kernel
    ar1, ar2 = _ones(op1_dtype), _ones(op2_dtype)
    if _can_cast(ar2.dtype, ar1.dtype, _fp16, _fp64):
        dpt_fn(ar1, ar2, out=ar1)
        assert dpt.all(ar1 == expected)
    else:
        with pytest.raises(ValueError):
            dpt_fn(ar1, ar2, out=ar1)

    # out is the second argument
    ar1, ar2 = _ones(op1_dtype), _ones(op2_dtype)
    if _can_cast(ar1.dtype, ar2.dtype, _fp16, _fp64):
        dpt_fn(ar1, ar2, out=ar2)
        assert dpt.all(ar2 == expected)

        ar3 = _ones(op1_dtype)[::-1]
        ar4 = _ones(op2_dtype, 2 * sz)[::2]
        dpt_fn(ar3, ar4, out=ar4)
        assert dpt.all(ar4 == expected)
    else:
        with pytest.raises(ValueError):
            dpt_fn(ar1, ar2, out=ar2)
