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

import copy
import io
import pickle
from math import prod

import dpctl
import numpy as np
import pytest

import dpnp.tensor as dpt

from .elementwise.utils import _all_dtypes, _usm_types
from .helper import get_queue_or_skip, skip_if_dtype_not_supported

_copy_funcs = pytest.mark.parametrize(
    "func", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"]
)

_layouts = pytest.mark.parametrize(
    "view",
    [lambda x: x, lambda x: x.T, lambda x: x[:, ::2]],
    ids=["C", "F", "strided"],
)


@pytest.mark.parametrize("dt", _all_dtypes)
@pytest.mark.parametrize(
    "shape", [(), (0,), (5,), (2, 3)], ids=["()", "(0,)", "(5,)", "(2, 3)"]
)
def test_pickle(dt, shape):
    q = get_queue_or_skip()
    skip_if_dtype_not_supported(dt, q)

    a = np.arange(prod(shape)).astype(dt).reshape(shape)
    x = dpt.asarray(a, sycl_queue=q)

    y = pickle.loads(pickle.dumps(x))
    assert type(y) is dpt.usm_ndarray
    assert y.dtype == x.dtype
    assert y.shape == x.shape
    assert y.sycl_device == x.sycl_device
    assert np.array_equal(dpt.asnumpy(y), a)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_protocol(protocol):
    q = get_queue_or_skip()
    x = dpt.arange(6, dtype="i4", sycl_queue=q)

    y = pickle.loads(pickle.dumps(x, protocol=protocol))
    assert np.array_equal(dpt.asnumpy(y), np.arange(6, dtype="i4"))


@pytest.mark.parametrize("usm_type", _usm_types)
def test_pickle_usm_type(usm_type):
    q = get_queue_or_skip()
    x = dpt.arange(5, dtype="i4", usm_type=usm_type, sycl_queue=q)

    y = pickle.loads(pickle.dumps(x))
    assert y.usm_type == usm_type


@_layouts
def test_pickle_layout(view):
    q = get_queue_or_skip()
    a = np.arange(12, dtype="i4").reshape(3, 4)
    x = dpt.asarray(a, sycl_queue=q)

    expected = pickle.loads(pickle.dumps(view(a)))
    y = pickle.loads(pickle.dumps(view(x)))
    assert np.array_equal(dpt.asnumpy(y), expected)
    assert y.flags.c_contiguous == expected.flags.c_contiguous
    assert y.flags.f_contiguous == expected.flags.f_contiguous


def test_pickle_namespace():
    q = get_queue_or_skip()
    x = dpt.arange(3, dtype="i4", sycl_queue=q)
    x._set_namespace(np)

    # a module can't be pickled, so the namespace is not kept
    y = pickle.loads(pickle.dumps(x))
    assert y.__array_namespace__() is dpt


def test_pickle_non_default_context():
    q = get_queue_or_skip()
    q2 = dpctl.SyclQueue(dpctl.SyclContext([q.sycl_device]), q.sycl_device)
    # data over the 64 KiB pickle frame size goes to the file at once
    x = dpt.ones(2**17, dtype="u1", sycl_queue=q2)

    f = io.BytesIO()
    with pytest.raises(pickle.PicklingError, match="default context"):
        pickle.dump(x, f, protocol=5)
    assert f.tell() < x.nbytes  # failed before the data was written


def test_pickle_no_fp64():
    q = get_queue_or_skip()
    if q.sycl_device.has_aspect_fp64:
        pytest.skip("device supports fp64")

    # unpickling keeps the dtype instead of downcasting float64 data
    func, args = dpt.ones(3, dtype="f4", sycl_queue=q).__reduce__()
    args = (*args[:-1], np.ones(3, dtype="f8"))
    with pytest.raises(ValueError, match="double-precision"):
        func(*args)


@_copy_funcs
@pytest.mark.parametrize("usm_type", _usm_types)
def test_copy(func, usm_type):
    q = get_queue_or_skip()
    x = dpt.arange(6, dtype="i4", usm_type=usm_type, sycl_queue=q)

    y = func(x)
    assert type(y) is dpt.usm_ndarray
    assert y.usm_type == usm_type
    assert y.sycl_queue == x.sycl_queue
    assert y.usm_data._pointer != x.usm_data._pointer

    y[...] = 0
    assert np.array_equal(dpt.asnumpy(x), np.arange(6, dtype="i4"))


@_copy_funcs
@_layouts
def test_copy_layout(func, view):
    q = get_queue_or_skip()
    x = view(dpt.reshape(dpt.arange(12, dtype="i4", sycl_queue=q), (3, 4)))

    y = func(x)
    assert y.strides == dpt.copy(x, order="K").strides
    assert np.array_equal(dpt.asnumpy(y), dpt.asnumpy(x))
