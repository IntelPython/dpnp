import numpy
import pytest
from numpy.testing import assert_array_equal, assert_equal, assert_raises

import dpnp
import dpnp.tensor as dpt

from .helper import (
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_complex_dtypes,
    get_float_dtypes,
    zip_params,
)
from .third_party.cupy import testing

_STRIDED_SLICES = [
    (slice(None, None, None), slice(None, None, None), slice(0, 1, None)),
    (slice(None, None, None), slice(0, 1, None), slice(None, None, None)),
    (slice(None, None, 2), slice(None, None, 2), slice(None, None, 2)),
    (slice(1, None, 2), slice(1, None, 2), slice(1, None, 2)),
    (slice(None, None, 3), slice(None, None, 3), slice(None, None, 3)),
    (slice(1, None, 3), slice(1, None, 3), slice(1, None, 3)),
    (slice(None, None, -2), slice(None, None, -2), slice(None, None, -2)),
    (slice(None, None, -3), slice(None, None, -3), slice(None, None, -3)),
    (slice(1, None, -3), slice(1, None, -3), slice(1, None, -3)),
]


@pytest.mark.parametrize("func", ["argmax", "argmin"])
class TestArgmaxArgmin:
    @pytest.mark.parametrize(
        "dtype, keepdims, axis",
        [
            (dt, False, axis)
            for dt in (
                dpnp.bool,
                get_complex_dtypes()[-1],
                dpnp.int64,
            )
            for axis in (0, 1, None)
        ]
        + [
            (get_float_dtypes()[-1], False, 0),
            (dpnp.int32, False, None),
            (dpnp.float32, True, -1),
            (dpnp.complex64, True, 2),
            (dpnp.float32, True, -2),
        ],
    )
    def test_basic(self, func, axis, keepdims, dtype):
        a = generate_random_numpy_array((4, 4, 6, 8), dtype=dtype)
        ia = dpnp.array(a)

        expected = getattr(numpy, func)(a, axis=axis, keepdims=keepdims)
        result = getattr(dpnp, func)(ia, axis=axis, keepdims=keepdims)
        assert_array_equal(result, expected)

    def test_out(self, func):
        a = generate_random_numpy_array((2, 2, 3), dtype=numpy.float32)
        ia = dpnp.array(a)

        # out is dpnp_array
        expected = getattr(numpy, func)(a, axis=0)
        dpnp_out = dpnp.empty(expected.shape, dtype=expected.dtype)
        result = getattr(dpnp, func)(ia, axis=0, out=dpnp_out)
        assert dpnp_out is result
        assert_array_equal(result, expected)

        # out is usm_ndarray
        dpt_out = dpt.empty(expected.shape, dtype=expected.dtype)
        result = getattr(dpnp, func)(ia, axis=0, out=dpt_out)
        assert dpt_out is result.get_array()
        assert_array_equal(result, expected)

        # out is a numpy array -> TypeError
        result = numpy.empty_like(expected)
        with pytest.raises(TypeError):
            getattr(dpnp, func)(ia, axis=0, out=result)

        # out shape is incorrect -> ValueError
        result = dpnp.array(numpy.zeros((2, 2)), dtype=dpnp.intp)
        with pytest.raises(ValueError):
            getattr(dpnp, func)(ia, axis=0, out=result)

    @pytest.mark.parametrize(
        "out_dt, in_dt",
        [(dpnp.bool, in_dt) for in_dt in get_all_dtypes(no_none=True)]
        + zip_params(
            get_all_dtypes(no_none=True)[1:],
            get_all_dtypes(no_none=True)[:-1],
        ),
    )
    def test_out_dtype(self, func, in_dt, out_dt):
        a = generate_random_numpy_array((2, 2, 3), dtype=in_dt)
        out = numpy.zeros_like(a, shape=(2, 3), dtype=out_dt)
        ia, iout = dpnp.array(a), dpnp.array(out)

        if numpy.can_cast(out.dtype, numpy.intp, casting="safe"):
            result = getattr(dpnp, func)(ia, out=iout, axis=1)
            expected = getattr(numpy, func)(a, out=out, axis=1)
            assert_array_equal(result, expected)
            assert result is iout
        else:
            assert_raises(TypeError, getattr(numpy, func), a, out=out, axis=1)
            assert_raises(TypeError, getattr(dpnp, func), ia, out=iout, axis=1)

    @pytest.mark.parametrize(
        "dtype", get_float_complex_dtypes(no_float16=False)
    )
    @pytest.mark.parametrize("size", [4, 1000, 100_000, 5 * 2**20])
    @pytest.mark.parametrize("first", [0, 0.5, 1])
    def test_nan_first_occurrence(self, func, dtype, size, first):
        # many NaNs per work-item, and enough elements for several passes,
        # with several partial results per work-item in a later one
        k = int(first * (size - 1))
        a = numpy.zeros(size, dtype=dtype)
        a[k::3] = numpy.nan
        if numpy.issubdtype(dtype, numpy.complexfloating):
            a[k] = complex(0, numpy.nan)
        ia = dpnp.array(a)

        expected = getattr(numpy, func)(a)
        result = getattr(dpnp, func)(ia)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "dtype", get_float_complex_dtypes(no_float16=False)
    )
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_nan_first_occurrence_axis(self, func, dtype, axis, transpose):
        a = generate_random_numpy_array((6, 300), dtype=dtype)
        for i in range(a.shape[0]):
            a[i, 7 * i :: 5] = numpy.nan
        a[:, 290:] = numpy.nan
        if transpose:
            a = a.T
        ia = dpnp.array(a)

        expected = getattr(numpy, func)(a, axis=axis)
        result = getattr(dpnp, func)(ia, axis=axis)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "keepdims, axis",
        [(False, -1), (False, 1), (False, None), (True, 0)],
    )
    def test_ndarray(self, func, axis, keepdims):
        a = generate_random_numpy_array((4, 6, 8), dtype=numpy.float32)
        ia = dpnp.array(a)

        expected = getattr(a, func)(axis=axis, keepdims=keepdims)
        result = getattr(ia, func)(axis=axis, keepdims=keepdims)
        assert_array_equal(result, expected)


class TestArgwhere:
    @pytest.mark.parametrize("dt", get_all_dtypes(no_none=True))
    def test_basic(self, dt):
        a = numpy.array([4, 0, 2, 1, 3], dtype=dt)
        ia = dpnp.array(a)

        result = dpnp.argwhere(ia)
        expected = numpy.argwhere(a)
        assert_equal(result, expected)

    @pytest.mark.parametrize("ndim", [0, 1, 2])
    def test_ndim(self, ndim):
        # get an nd array with multiple elements in every dimension
        a = numpy.empty((2,) * ndim)

        # none
        a[...] = False
        ia = dpnp.array(a)

        result = dpnp.argwhere(ia)
        expected = numpy.argwhere(a)
        assert_equal(result, expected)

        # only one
        a[...] = False
        a.flat[0] = True
        ia = dpnp.array(a)

        result = dpnp.argwhere(ia)
        expected = numpy.argwhere(a)
        assert_equal(result, expected)

        # all but one
        a[...] = True
        a.flat[0] = False
        ia = dpnp.array(a)

        result = dpnp.argwhere(ia)
        expected = numpy.argwhere(a)
        assert_equal(result, expected)

        # all
        a[...] = True
        ia = dpnp.array(a)

        result = dpnp.argwhere(ia)
        expected = numpy.argwhere(a)
        assert_equal(result, expected)

    def test_2d(self):
        a = numpy.arange(6).reshape((2, 3))
        ia = dpnp.array(a)

        result = dpnp.argwhere(ia > 1)
        expected = numpy.argwhere(a > 1)
        assert_array_equal(result, expected)


class TestWhere:
    @pytest.mark.parametrize("dtype", get_all_dtypes(no_none=True))
    def test_basic(self, dtype):
        a = numpy.ones(53, dtype=bool)
        ia = dpnp.array(a)

        expected = numpy.where(a, dtype(0), dtype(1))
        result = dpnp.where(ia, dtype(0), dtype(1))
        assert_array_equal(result, expected)

        expected = numpy.where(~a, dtype(0), dtype(1))
        result = dpnp.where(~ia, dtype(0), dtype(1))
        assert_array_equal(result, expected)

        d = numpy.ones_like(a).astype(dtype)
        e = numpy.zeros_like(d)
        a[7] = False

        ia[7] = False
        id = dpnp.array(d)
        ie = dpnp.array(e)

        expected = numpy.where(a, e, e)
        result = dpnp.where(ia, ie, ie)
        assert_array_equal(result, expected)

        expected = numpy.where(a, d, e)
        result = dpnp.where(ia, id, ie)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "dtype, slice_a, slice_d, slice_e",
        [(dt, *_STRIDED_SLICES[-1]) for dt in get_all_dtypes(no_none=True)]
        + [(dpnp.bool, *sl) for sl in _STRIDED_SLICES[:-1]],
    )
    def test_strided(self, dtype, slice_a, slice_d, slice_e):
        a = numpy.ones(53, dtype=bool)
        a[7] = False
        d = numpy.ones_like(a).astype(dtype)
        e = numpy.zeros_like(d)

        ia = dpnp.array(a)
        id = dpnp.array(d)
        ie = dpnp.array(e)

        expected = numpy.where(a[slice_a], d[slice_d], e[slice_e])
        result = dpnp.where(ia[slice_a], id[slice_d], ie[slice_e])
        assert_array_equal(result, expected)

    def test_zero_sized(self):
        a = numpy.array([], dtype=bool).reshape(0, 3)
        b = numpy.array([], dtype=numpy.float32).reshape(0, 3)

        ia = dpnp.array(a)
        ib = dpnp.array(b)

        expected = numpy.where(a, 0, b)
        result = dpnp.where(ia, 0, ib)
        assert_array_equal(result, expected)

    def test_ndim(self):
        a = numpy.zeros((2, 25))
        b = numpy.ones((2, 25))
        c = numpy.array([True, False])

        ia = dpnp.array(a)
        ib = dpnp.array(b)
        ic = dpnp.array(c)

        expected = numpy.where(c[:, numpy.newaxis], a, b)
        result = dpnp.where(ic[:, dpnp.newaxis], ia, ib)
        assert_array_equal(result, expected)

        expected = numpy.where(c, a.T, b.T)
        result = dpnp.where(ic, ia.T, ib.T)
        assert_array_equal(result, expected)

    def test_dtype_mix(self):
        a = numpy.uint32(1)
        b = numpy.array(
            [5.0, 0.0, 3.0, 2.0, -1.0, -4.0, 0.0, -10.0, 10.0, 1.0, 0.0, 3.0],
            dtype=numpy.float32,
        )
        c = numpy.array(
            [
                False,
                True,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                True,
                False,
            ]
        )

        ia = dpnp.array(a)
        ib = dpnp.array(b)
        ic = dpnp.array(c)

        expected = numpy.where(c, a, b)
        result = dpnp.where(ic, ia, ib)
        assert_array_equal(result, expected)

        b = b.astype(numpy.int64)
        ib = dpnp.array(b)

        expected = numpy.where(c, a, b)
        result = dpnp.where(ic, ia, ib)
        assert_array_equal(result, expected)

        # non bool mask
        c = c.astype(int)
        c[c != 0] = 34242324
        ic = dpnp.array(c)

        expected = numpy.where(c, a, b)
        result = dpnp.where(ic, ia, ib)
        assert_array_equal(result, expected)

        # invert
        tmpmask = c != 0
        c[c == 0] = 41247212
        c[tmpmask] = 0
        ic = dpnp.array(c)

        expected = numpy.where(c, a, b)
        result = dpnp.where(ic, ia, ib)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_error(self, xp):
        c = xp.array([True, True])
        a = xp.ones((4, 5))
        b = xp.ones((5, 5))

        assert_raises(ValueError, xp.where, c, a, a)
        assert_raises(ValueError, xp.where, c[0], a, b)

    def test_empty_result(self):
        a = numpy.zeros((1, 1))
        ia = dpnp.array(a)

        np_res = numpy.where(a == 99.0)
        dp_res = dpnp.where(ia == 99.0)
        assert type(dp_res) is type(np_res) is tuple

        expected = numpy.vstack(np_res)
        result = dpnp.vstack(dp_res)
        assert_array_equal(result, expected)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_scalar_overflow(self, xp):
        a = xp.array([1], dtype=xp.uint8)
        b = 1000
        c = xp.array([True])
        assert_raises(OverflowError, xp.where, c, a, b)
        assert_raises(OverflowError, xp.where, c, b, a)

    @pytest.mark.parametrize(
        "x_dt, y_dt",
        zip_params(get_all_dtypes(no_none=True), get_all_dtypes(no_none=True))
        + zip_params(
            get_all_dtypes(no_none=True),
            get_all_dtypes(no_none=True)[1:] + get_all_dtypes(no_none=True)[:1],
        ),
    )
    def test_out(self, x_dt, y_dt):
        cond = numpy.random.rand(50).reshape((2, 25)).astype(dtype="?")
        x = numpy.random.rand(50).reshape((2, 25)).astype(dtype=x_dt)
        y = numpy.random.rand(50).reshape((2, 25)).astype(dtype=y_dt)
        out = numpy.zeros_like(cond, dtype=numpy.result_type(x, y))

        icond = dpnp.array(cond)
        ix = dpnp.array(x)
        iy = dpnp.array(y)
        iout = dpnp.array(out)

        result = dpnp.where(icond, ix, iy, out=iout)
        expected = numpy.where(cond, x, y)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("order", ["C", "F", "A", "K", None])
    def test_order(self, order):
        cond = numpy.array([True, False, True])
        x = numpy.array([2, 5, 3], order="F")
        y = numpy.array([-2, -5, -3], order="C")

        icond = dpnp.array(cond)
        ix = dpnp.array(x)
        iy = dpnp.array(y)

        result = dpnp.where(icond, ix, iy, order=order)
        expected = numpy.where(cond, x, y)
        assert_array_equal(result, expected)

        if order == "F":
            assert result.flags.f_contiguous
        else:
            assert result.flags.c_contiguous
