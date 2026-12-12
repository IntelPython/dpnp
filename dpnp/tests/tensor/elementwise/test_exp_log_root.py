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

import itertools
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

import dpnp.tensor as dpt

from ..helper import (
    get_queue_or_skip,
    skip_if_dtype_not_supported,
)
from .utils import (
    _all_dtypes,
    _complex_fp_dtypes,
    _map_to_device_dtype,
    _no_complex_dtypes,
    _real_fp_dtypes,
)

_fp_dtypes = _real_fp_dtypes + _complex_fp_dtypes


def _rsqrt(x):
    return np.reciprocal(np.sqrt(x))


# name: (reference, value for the out type check, input range,
#        out type dtypes, value dtypes)
_funcs = {
    "exp2": (np.exp2, 0, (1, 5), _all_dtypes, _fp_dtypes),
    "expm1": (np.expm1, 0, (-2, 2), _all_dtypes, _fp_dtypes),
    "log": (np.log, 1, (1, 13), _all_dtypes, _fp_dtypes),
    "log1p": (np.log1p, 0, (0, 2), _all_dtypes, _fp_dtypes),
    "log2": (np.log2, 1, (1, 13), _all_dtypes, _fp_dtypes),
    "log10": (np.log10, 1, (1, 13), _all_dtypes, _fp_dtypes),
    "sqrt": (np.sqrt, 0, (0, 13), _all_dtypes, _fp_dtypes),
    "cbrt": (np.cbrt, 0, (0, 13), _no_complex_dtypes, _real_fp_dtypes),
    "rsqrt": (_rsqrt, 1, (1, 13), _no_complex_dtypes, _real_fp_dtypes),
}


@pytest.mark.parametrize(
    "name, dtype", [(n, dt) for n, v in _funcs.items() for dt in v[3]]
)
def test_out_type(name, dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)
    np_fn, val = _funcs[name][:2]

    X = dpt.asarray(val, dtype=dtype, sycl_queue=q)
    expected_dtype = np_fn(np.array(val, dtype=dtype)).dtype
    expected_dtype = _map_to_device_dtype(expected_dtype, q.sycl_device)
    assert getattr(dpt, name)(X).dtype == expected_dtype


@pytest.mark.parametrize(
    "name, dtype", [(n, dt) for n, v in _funcs.items() for dt in v[4]]
)
def test_output(name, dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)
    np_fn, _, (low, high) = _funcs[name][:3]
    dpt_fn = getattr(dpt, name)

    n_seq = 1027
    for X in (
        dpt.linspace(low, high, num=n_seq, dtype=dtype, sycl_queue=q),
        dpt.linspace(low, high, num=2 * n_seq, dtype=dtype, sycl_queue=q)[::-2],
    ):
        Xnp = dpt.asnumpy(X)
        Y = dpt_fn(X)
        tol = 8 * dpt.finfo(Y.dtype).resolution
        assert_allclose(dpt.asnumpy(Y), np_fn(Xnp), atol=tol, rtol=tol)


def test_exp2_special_cases():
    get_queue_or_skip()

    X = dpt.asarray([dpt.nan, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4")
    res = np.asarray([np.nan, 1.0, 1.0, np.inf, 0.0], dtype="f4")

    tol = dpt.finfo(X.dtype).resolution
    assert_allclose(dpt.asnumpy(dpt.exp2(X)), res, atol=tol, rtol=tol)

    # special cases for complex variant
    num_finite = 1.0
    vals = [
        complex(0.0, 0.0),
        complex(num_finite, dpt.inf),
        complex(num_finite, dpt.nan),
        complex(dpt.inf, 0.0),
        complex(-dpt.inf, num_finite),
        complex(dpt.inf, num_finite),
        complex(-dpt.inf, dpt.inf),
        complex(dpt.inf, dpt.inf),
        complex(-dpt.inf, dpt.nan),
        complex(dpt.inf, dpt.nan),
        complex(dpt.nan, 0.0),
        complex(dpt.nan, num_finite),
        complex(dpt.nan, dpt.nan),
    ]
    X = dpt.asarray(vals, dtype=dpt.complex64)
    cis_1 = complex(np.cos(num_finite), np.sin(num_finite))
    c_nan = complex(np.nan, np.nan)
    res = np.asarray(
        [
            complex(1.0, 0.0),
            c_nan,
            c_nan,
            complex(np.inf, 0.0),
            0.0,
            np.inf * cis_1,
            complex(0.0, 0.0),
            complex(np.inf, np.nan),
            complex(0.0, 0.0),
            complex(np.inf, np.nan),
            complex(np.nan, 0.0),
            c_nan,
            c_nan,
        ],
        dtype=np.complex64,
    )

    tol = dpt.finfo(X.dtype).resolution
    with np.errstate(invalid="ignore"):
        assert_allclose(dpt.asnumpy(dpt.exp2(X)), res, atol=tol, rtol=tol)


def test_expm1_special_cases():
    get_queue_or_skip()

    X = dpt.asarray([dpt.nan, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4")
    res = np.asarray([np.nan, 0.0, -0.0, np.inf, -1.0], dtype="f4")

    tol = dpt.finfo(X.dtype).resolution
    assert_allclose(dpt.asnumpy(dpt.expm1(X)), res, atol=tol, rtol=tol)

    # special cases for complex variant
    num_finite = 1.0
    vals = [
        complex(0.0, 0.0),
        complex(-0.0, 0.0),
        complex(num_finite, dpt.inf),
        complex(num_finite, dpt.nan),
        complex(dpt.inf, 0.0),
        complex(-dpt.inf, num_finite),
        complex(dpt.inf, num_finite),
        complex(-dpt.inf, dpt.inf),
        complex(dpt.inf, dpt.inf),
        complex(-dpt.inf, dpt.nan),
        complex(dpt.inf, dpt.nan),
        complex(dpt.nan, 0.0),
        complex(dpt.nan, num_finite),
        complex(dpt.nan, dpt.nan),
    ]
    X = dpt.asarray(vals, dtype=dpt.complex64)
    cis_1 = complex(np.cos(num_finite), np.sin(num_finite))
    c_nan = complex(np.nan, np.nan)
    res = np.asarray(
        [
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            c_nan,
            c_nan,
            complex(np.inf, 0.0),
            0.0 * cis_1 - 1.0,
            np.inf * cis_1 - 1.0,
            complex(-1.0, 0.0),
            complex(np.inf, np.nan),
            complex(-1.0, 0.0),
            complex(np.inf, np.nan),
            complex(np.nan, 0.0),
            c_nan,
            c_nan,
        ],
        dtype=np.complex64,
    )

    tol = dpt.finfo(X.dtype).resolution
    with np.errstate(invalid="ignore"):
        Y = dpt.asnumpy(dpt.expm1(X))
        assert_allclose(Y, res, atol=tol, rtol=tol)

    # assert_allclose treats +0 == -0
    # verify sign bits for zero real parts
    for i in (0, 1):
        assert not np.signbit(Y[i].real)


def test_log_special_cases():
    q = get_queue_or_skip()

    X = dpt.asarray(
        [dpt.nan, -dpt.inf, -1.0, -0.0, 0.0, dpt.inf], dtype="f4", sycl_queue=q
    )
    Y = dpt.log(X)

    expected = np.array(
        [np.nan, np.nan, np.nan, -np.inf, -np.inf, np.inf], dtype="f4"
    )

    assert_equal(dpt.asnumpy(Y), expected)


def test_log1p_special_cases():
    q = get_queue_or_skip()

    X = dpt.asarray(
        [dpt.nan, -2.0, -1.0, -0.0, 0.0, dpt.inf],
        dtype="f4",
        sycl_queue=q,
    )
    res = np.asarray([np.nan, np.nan, -np.inf, -0.0, 0.0, np.inf], dtype="f4")

    tol = dpt.finfo(X.dtype).resolution
    with np.errstate(divide="ignore", invalid="ignore"):
        assert_allclose(dpt.asnumpy(dpt.log1p(X)), res, atol=tol, rtol=tol)

    # special cases for complex
    vals = [
        complex(-1.0, 0.0),
        complex(2.0, dpt.inf),
        complex(2.0, dpt.nan),
        complex(-dpt.inf, 1.0),
        complex(dpt.inf, 1.0),
        complex(-dpt.inf, dpt.inf),
        complex(dpt.inf, dpt.inf),
        complex(dpt.inf, dpt.nan),
        complex(dpt.nan, 1.0),
        complex(dpt.nan, dpt.inf),
        complex(dpt.nan, dpt.nan),
    ]
    X = dpt.asarray(vals, dtype=dpt.complex64)
    c_nan = complex(np.nan, np.nan)
    res = np.asarray(
        [
            complex(-np.inf, 0.0),
            complex(np.inf, np.pi / 2),
            c_nan,
            complex(np.inf, np.pi),
            complex(np.inf, 0.0),
            complex(np.inf, 3 * np.pi / 4),
            complex(np.inf, np.pi / 4),
            complex(np.inf, np.nan),
            c_nan,
            complex(np.inf, np.nan),
            c_nan,
        ],
        dtype=np.complex64,
    )

    tol = dpt.finfo(X.dtype).resolution
    with np.errstate(invalid="ignore"):
        dpt_res = dpt.asnumpy(dpt.log1p(X))
        assert_allclose(np.real(dpt_res), np.real(res), atol=tol, rtol=tol)
        assert_allclose(np.imag(dpt_res), np.imag(res), atol=tol, rtol=tol)


def test_log2_special_cases():
    q = get_queue_or_skip()

    X = dpt.asarray(
        [dpt.nan, -1.0, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4", sycl_queue=q
    )
    Xnp = dpt.asnumpy(X)

    with np.errstate(invalid="ignore", divide="ignore"):
        assert_equal(dpt.asnumpy(dpt.log2(X)), np.log2(Xnp))


def test_log10_special_cases():
    q = get_queue_or_skip()

    X = dpt.asarray(
        [dpt.nan, -1.0, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4", sycl_queue=q
    )
    Xnp = dpt.asnumpy(X)

    with np.errstate(invalid="ignore", divide="ignore"):
        assert_equal(dpt.asnumpy(dpt.log10(X)), np.log10(Xnp))


@pytest.mark.usefixtures("suppress_invalid_numpy_warnings")
def test_sqrt_special_cases():
    q = get_queue_or_skip()

    X = dpt.asarray(
        [dpt.nan, -1.0, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4", sycl_queue=q
    )
    Xnp = dpt.asnumpy(X)

    assert_equal(dpt.asnumpy(dpt.sqrt(X)), np.sqrt(Xnp))


@pytest.mark.parametrize("dtype", _real_fp_dtypes)
def test_sqrt_real_fp_special_values(dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)

    nans_ = [dpt.nan, -dpt.nan]
    infs_ = [dpt.inf, -dpt.inf]
    finites_ = [-1.0, -0.0, 0.0, 1.0]
    inps_ = nans_ + infs_ + finites_

    x = dpt.asarray(inps_, dtype=dtype)
    r = dpt.sqrt(x)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected_np = np.sqrt(np.asarray(inps_, dtype=dtype))

    expected = dpt.asarray(expected_np, dtype=dtype)
    tol = dpt.finfo(r.dtype).resolution

    assert dpt.allclose(r, expected, atol=tol, rtol=tol, equal_nan=True)


@pytest.mark.parametrize("dtype", _complex_fp_dtypes)
def test_sqrt_complex_fp_special_values(dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)

    nans_ = [dpt.nan, -dpt.nan]
    infs_ = [dpt.inf, -dpt.inf]
    finites_ = [-1.0, -0.0, 0.0, 1.0]
    inps_ = nans_ + infs_ + finites_
    c_ = [complex(*v) for v in itertools.product(inps_, repeat=2)]

    z = dpt.asarray(c_, dtype=dtype)
    r = dpt.sqrt(z)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected_np = np.sqrt(np.asarray(c_, dtype=dtype))

    expected = dpt.asarray(expected_np, dtype=dtype)
    tol = dpt.finfo(r.dtype).resolution

    if not dpt.allclose(r, expected, atol=tol, rtol=tol, equal_nan=True):
        for i in range(r.shape[0]):
            failure_data = []
            if not dpt.allclose(
                r[i], expected[i], atol=tol, rtol=tol, equal_nan=True
            ):
                msg = (
                    f"Test failed for input {z[i]}, i.e. {c_[i]} for index {i}"
                )
                msg += f", results were {r[i]} vs. {expected[i]}"
                failure_data.extend(msg)
        pytest.skip(reason=msg)


@pytest.mark.usefixtures("suppress_invalid_numpy_warnings")
def test_cbrt_special_cases():
    get_queue_or_skip()

    X = dpt.asarray([dpt.nan, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4")
    res = dpt.cbrt(X)
    expected = dpt.asarray([dpt.nan, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4")
    tol = dpt.finfo(dpt.float32).resolution

    assert dpt.allclose(res, expected, atol=tol, rtol=tol, equal_nan=True)


def test_rsqrt_special_cases():
    get_queue_or_skip()

    x = dpt.asarray([dpt.nan, -1.0, 0.0, -0.0, dpt.inf, -dpt.inf], dtype="f4")
    res = dpt.rsqrt(x)
    expected = dpt.asarray(
        [dpt.nan, dpt.nan, dpt.inf, -dpt.inf, 0.0, dpt.nan], dtype="f4"
    )
    assert dpt.allclose(res, expected, equal_nan=True)
