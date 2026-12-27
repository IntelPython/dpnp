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
from .utils import _all_dtypes

_names = ["isfinite", "isinf", "isnan"]


@pytest.mark.parametrize("name, dtype", zip_params(_names, _all_dtypes))
def test_isfp_out_type(name, dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)

    X = dpt.asarray(0, dtype=dtype, sycl_queue=q)
    assert getattr(dpt, name)(X).dtype == dpt.bool


@pytest.mark.parametrize("name", _names)
def test_isfp_output(name):
    q = get_queue_or_skip()
    dpt_fn, np_fn = getattr(dpt, name), getattr(np, name)

    for v in [np.nan, np.inf]:
        X = dpt.asarray(v, sycl_queue=q)
        assert dpt.asnumpy(dpt_fn(X)) == np_fn(np.asarray(v))


def _check(dpt_fn, np_fn, Ynp, q):
    Y = dpt.asarray(Ynp, sycl_queue=q)
    assert np.array_equal(dpt.asnumpy(dpt_fn(Y)), np_fn(Ynp))

    r = dpt.empty_like(Y, dtype="bool")
    dpt_fn(Y, out=r)
    assert np.array_equal(dpt.asnumpy(r), np_fn(Ynp))


@pytest.mark.parametrize("name", _names)
@pytest.mark.parametrize("dtype", ["c8", "c16"])
def test_isfp_complex(name, dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)

    vals = [
        complex(np.nan, np.nan),
        complex(1, np.nan),
        complex(np.nan, 1),
        complex(np.inf, np.inf),
        complex(1, np.inf),
        complex(np.inf, 1),
        complex(np.inf, np.nan),
        complex(2, 1),
    ]
    Ynp = np.repeat(np.array(vals, dtype=dtype), 123)
    _check(getattr(dpt, name), getattr(np, name), Ynp, q)


@pytest.mark.parametrize("name, dtype", zip_params(_names, ["f2", "f4", "f8"]))
def test_isfp_floats(name, dtype):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dtype, q)

    vals = [np.nan, 1, np.inf, -np.inf]
    for mult in [123, 137, 255, 271, 272]:
        Ynp = np.repeat(np.array(vals, dtype=dtype), mult)
        _check(getattr(dpt, name), getattr(np, name), Ynp, q)
