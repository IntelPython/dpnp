import operator

import dpctl
import numpy
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
)

import dpnp
from dpnp.exceptions import ExecutionPlacementError

from .helper import (
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_complex_dtypes,
    get_float_dtypes,
    get_integer_dtypes,
    get_integer_float_dtypes,
    numpy_version,
)
from .third_party.cupy import testing


@pytest.mark.parametrize("func", ["all", "any"])
class TestAllAny:
    @pytest.mark.parametrize("dtype", get_all_dtypes())
    @pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
    @pytest.mark.parametrize("keepdims", [True, False])
    def test_basic(self, func, dtype, axis, keepdims):
        dp_array = dpnp.array([[0, 1, 2], [3, 4, 0]], dtype=dtype)
        np_array = dpnp.asnumpy(dp_array)

        expected = getattr(numpy, func)(np_array, axis=axis, keepdims=keepdims)
        result = getattr(dpnp, func)(dp_array, axis=axis, keepdims=keepdims)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("a_dtype", get_all_dtypes(no_none=True))
    @pytest.mark.parametrize("out_dtype", get_all_dtypes(no_none=True))
    def test_out(self, func, a_dtype, out_dtype):
        dp_array = dpnp.array([[0, 1, 2], [3, 4, 0]], dtype=a_dtype)
        np_array = dpnp.asnumpy(dp_array)

        expected = getattr(numpy, func)(np_array)
        out = dpnp.empty(expected.shape, dtype=out_dtype)
        result = getattr(dpnp, func)(dp_array, out=out)
        assert out is result
        # out kwarg is not used with NumPy, dtype may differ
        assert_array_equal(result, expected, strict=False)

    @pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
    @pytest.mark.parametrize("shape", [(2, 3), (2, 0), (0, 3)])
    def test_empty(self, func, axis, shape):
        dp_array = dpnp.empty(shape, dtype=dpnp.int64)
        np_array = dpnp.asnumpy(dp_array)

        result = getattr(dpnp, func)(dp_array, axis=axis)
        expected = getattr(numpy, func)(np_array, axis=axis)
        assert_allclose(result, expected)

    def test_f_contig_full(self, func):
        dp_array = dpnp.array([[0, 1, 2], [3, 4, 0]], order="F")
        np_array = dpnp.asnumpy(dp_array)

        result = getattr(dpnp, func)(dp_array)
        expected = getattr(numpy, func)(np_array)
        assert_array_equal(result, expected)

    def test_scalar(self, func):
        dp_array = dpnp.array(0)
        np_array = dpnp.asnumpy(dp_array)

        result = getattr(dp_array, func)()
        expected = getattr(np_array, func)()
        assert_allclose(result, expected)

    @pytest.mark.parametrize("axis", [None, 0, 1])
    @pytest.mark.parametrize("keepdims", [True, False])
    def test_nan_inf(self, func, axis, keepdims):
        dp_array = dpnp.array([[dpnp.nan, 1, 2], [dpnp.inf, -dpnp.inf, 0]])
        np_array = dpnp.asnumpy(dp_array)

        expected = getattr(numpy, func)(np_array, axis=axis, keepdims=keepdims)
        result = getattr(dpnp, func)(dp_array, axis=axis, keepdims=keepdims)
        assert_allclose(result, expected)

    def test_error(self, func):
        def check_raises(func_name, exception, *args, **kwargs):
            assert_raises(
                exception, lambda: getattr(dpnp, func_name)(*args, **kwargs)
            )

        a = dpnp.arange(5)
        # unsupported where parameter
        check_raises(func, NotImplementedError, a, where=False)
        # unsupported type
        check_raises(func, TypeError, dpnp.asnumpy(a))
        check_raises(func, TypeError, [0, 1, 2, 3])


@pytest.mark.parametrize("dtype", get_integer_float_dtypes())
def test_allclose(dtype):
    a = numpy.random.rand(10)
    b = a + numpy.random.rand(10) * 1e-8

    dpnp_a = dpnp.array(a, dtype=dtype)
    dpnp_b = dpnp.array(b, dtype=dtype)

    np_res = numpy.allclose(a, b)
    dpnp_res = dpnp.allclose(dpnp_a, dpnp_b)
    assert_allclose(dpnp_res, np_res)

    a[0] = numpy.inf

    dpnp_a = dpnp.array(a)

    np_res = numpy.allclose(a, b)
    dpnp_res = dpnp.allclose(dpnp_a, dpnp_b)
    assert_allclose(dpnp_res, np_res)


class TestAllClose:
    @pytest.mark.parametrize("val", [1.0, 3, numpy.inf, -numpy.inf, numpy.nan])
    def test_input_0d(self, val):
        dp_arr = dpnp.array(val)
        np_arr = numpy.array(val)

        # array & scalar
        dp_res = dpnp.allclose(dp_arr, val)
        np_res = numpy.allclose(np_arr, val)
        assert_allclose(dp_res, np_res)

        # scalar & array
        dp_res = dpnp.allclose(val, dp_arr)
        np_res = numpy.allclose(val, np_arr)
        assert_allclose(dp_res, np_res)

        # two arrays
        dp_res = dpnp.allclose(dp_arr, dp_arr)
        np_res = numpy.allclose(np_arr, np_arr)
        assert_allclose(dp_res, np_res)

    @pytest.mark.parametrize("sh_a", [(10,), (10, 10)])
    @pytest.mark.parametrize("sh_b", [(1, 10), (1, 10, 1)])
    def test_broadcast(self, sh_a, sh_b):
        dp_a = dpnp.ones(sh_a)
        dp_b = dpnp.ones(sh_b)

        np_a = numpy.ones(sh_a)
        np_b = numpy.ones(sh_b)

        dp_res = dpnp.allclose(dp_a, dp_b)
        np_res = numpy.allclose(np_a, np_b)
        assert_allclose(dp_res, np_res)

    def test_input_as_scalars(self):
        with pytest.raises(TypeError):
            dpnp.allclose(1.0, 1.0)

    @pytest.mark.parametrize("val", [[1.0], (-3, 7), numpy.arange(5)])
    def test_wrong_input_arrays(self, val):
        with pytest.raises(TypeError):
            dpnp.allclose(val, val)

    @pytest.mark.parametrize("tol", [[0.001], (1.0e-6,), numpy.array([1.0e-5])])
    def test_wrong_tols(self, tol):
        a = dpnp.ones(10)
        b = dpnp.ones(10)

        for kw in [{"rtol": tol}, {"atol": tol}, {"rtol": tol, "atol": tol}]:
            with pytest.raises(TypeError):
                dpnp.allclose(a, b, **kw)


@pytest.mark.parametrize("type", get_all_dtypes())
@pytest.mark.parametrize(
    "shape",
    [(0,), (4,), (2, 3), (2, 2, 2)],
    ids=["(0,)", "(4,)", "(2,3)", "(2,2,2)"],
)
def test_any(type, shape):
    size = 1
    for i in range(len(shape)):
        size *= shape[i]

    for i in range(2**size):
        t = i

        a = numpy.empty(size, dtype=type)

        for j in range(size):
            a[j] = 0 if t % 2 == 0 else j + 1
            t = t >> 1

        a = a.reshape(shape)

        ia = dpnp.array(a)

        np_res = numpy.any(a)
        dpnp_res = dpnp.any(ia)
        assert_allclose(dpnp_res, np_res)

        np_res = a.any()
        dpnp_res = ia.any()
        assert_allclose(dpnp_res, np_res)


def test_equal():
    a = numpy.array([1, 2, 3, 4, 5, 6, 7, 8])
    ia = dpnp.array(a)
    for i in range(len(a)):
        np_res = a == i
        dpnp_res = ia == i
        assert_equal(dpnp_res, np_res)


def test_greater():
    a = numpy.array([1, 2, 3, 4, 5, 6, 7, 8])
    ia = dpnp.array(a)
    for i in range(len(a) + 1):
        np_res = a > i
        dpnp_res = ia > i
        assert_equal(dpnp_res, np_res)


def test_greater_equal():
    a = numpy.array([1, 2, 3, 4, 5, 6, 7, 8])
    ia = dpnp.array(a)
    for i in range(len(a) + 1):
        np_res = a >= i
        dpnp_res = ia >= i
        assert_equal(dpnp_res, np_res)


def test_less():
    a = numpy.array([1, 2, 3, 4, 5, 6, 7, 8])
    ia = dpnp.array(a)
    for i in range(len(a) + 1):
        np_res = a < i
        dpnp_res = ia < i
        assert_equal(dpnp_res, np_res)


def test_less_equal():
    a = numpy.array([1, 2, 3, 4, 5, 6, 7, 8])
    ia = dpnp.array(a)
    for i in range(len(a) + 1):
        np_res = a <= i
        dpnp_res = ia <= i
        assert_equal(dpnp_res, np_res)


def test_not_equal():
    a = numpy.array([1, 2, 3, 4, 5, 6, 7, 8])
    ia = dpnp.array(a)
    for i in range(len(a)):
        np_res = a != i
        dpnp_res = ia != i
        assert_equal(dpnp_res, np_res)


@pytest.mark.parametrize("dtype", get_all_dtypes(no_complex=True))
@pytest.mark.parametrize(
    "op",
    ["logical_and", "logical_or", "logical_xor"],
    ids=["logical_and", "logical_or", "logical_xor"],
)
def test_logic_comparison(op, dtype):
    a = numpy.array([0, 0, 3, 2], dtype=dtype)
    b = numpy.array([0, 4, 0, 2], dtype=dtype)

    # x1 OP x2
    np_res = getattr(numpy, op)(a, b)
    dpnp_res = getattr(dpnp, op)(dpnp.array(a), dpnp.array(b))
    assert_equal(dpnp_res, np_res)

    # x2 OP x1
    np_res = getattr(numpy, op)(b, a)
    dpnp_res = getattr(dpnp, op)(dpnp.array(b), dpnp.array(a))
    assert_equal(dpnp_res, np_res)

    # numpy.tile(x1, (10,)) OP numpy.tile(x2, (10,))
    a, b = numpy.tile(a, (10,)), numpy.tile(b, (10,))
    np_res = getattr(numpy, op)(a, b)
    dpnp_res = getattr(dpnp, op)(dpnp.array(a), dpnp.array(b))
    assert_equal(dpnp_res, np_res)

    # numpy.tile(x2, (10, 2)) OP numpy.tile(x1, (10, 2))
    a, b = numpy.tile(a, (10, 1)), numpy.tile(b, (10, 1))
    np_res = getattr(numpy, op)(b, a)
    dpnp_res = getattr(dpnp, op)(dpnp.array(b), dpnp.array(a))
    assert_equal(dpnp_res, np_res)


@pytest.mark.parametrize("dtype", get_all_dtypes(no_complex=True))
def test_logical_not(dtype):
    a = dpnp.array([0, 4, 0, 2], dtype=dtype)

    np_res = numpy.logical_not(a.asnumpy())
    dpnp_res = dpnp.logical_not(a)
    assert_equal(dpnp_res, np_res)

    dp_out = dpnp.empty(np_res.shape, dtype=dpnp.bool)
    dpnp_res = dpnp.logical_not(a, out=dp_out)
    assert dpnp_res is dp_out
    assert_equal(dpnp_res, np_res)


@pytest.mark.parametrize(
    "op",
    [
        "equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
        "not_equal",
    ],
    ids=[
        "equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
        "not_equal",
    ],
)
@pytest.mark.parametrize(
    "x1",
    [
        [3, 4, 5, 6],
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        [[1, 2, 5, 6], [3, 4, 7, 8], [1, 2, 7, 8]],
    ],
    ids=[
        "[3, 4, 5, 6]",
        "[[1, 2, 3, 4], [5, 6, 7, 8]]",
        "[[1, 2, 5, 6], [3, 4, 7, 8], [1, 2, 7, 8]]",
    ],
)
@pytest.mark.parametrize("x2", [5, [1, 2, 5, 6]], ids=["5", "[1, 2, 5, 6]"])
@pytest.mark.parametrize("dtype", get_all_dtypes(no_complex=True))
def test_elemwise_comparison(op, x1, x2, dtype):
    create_func = lambda xp, a: (
        xp.asarray(a, dtype=dtype)
        if not numpy.isscalar(a)
        else numpy.dtype(dtype=dtype).type(a)
    )

    np_x1, np_x2 = create_func(numpy, x1), create_func(numpy, x2)
    dp_x1, dp_x2 = create_func(dpnp, np_x1), create_func(dpnp, np_x2)

    # x1 OP x2
    np_res = getattr(numpy, op)(np_x1, np_x2)
    dpnp_res = getattr(dpnp, op)(dp_x1, dp_x2)
    assert_equal(dpnp_res, np_res)

    # x2 OP x1
    np_res = getattr(numpy, op)(np_x2, np_x1)
    dpnp_res = getattr(dpnp, op)(dp_x2, dp_x1)
    assert_equal(dpnp_res, np_res)

    # x1[::-1] OP x2
    np_res = getattr(numpy, op)(np_x1[::-1], np_x2)
    dpnp_res = getattr(dpnp, op)(dp_x1[::-1], dp_x2)
    assert_equal(dpnp_res, np_res)

    # out keyword
    np_res = getattr(numpy, op)(np_x1, np_x2)
    dp_out = dpnp.empty(np_res.shape, dtype=dpnp.bool)
    dpnp_res = getattr(dpnp, op)(dp_x1, dp_x2, out=dp_out)
    assert dp_out is dpnp_res
    assert_equal(dpnp_res, np_res)


@pytest.mark.parametrize(
    "op",
    [
        "equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
        "not_equal",
    ],
    ids=[
        "equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
        "not_equal",
    ],
)
@pytest.mark.parametrize(
    "sh1", [[10], [8, 4], [4, 1, 2]], ids=["(10,)", "(8, 4)", "(4, 1, 2)"]
)
@pytest.mark.parametrize(
    "sh2", [[12], [4, 8], [1, 8, 6]], ids=["(12,)", "(4, 8)", "(1, 8, 6)"]
)
def test_comparison_no_broadcast_with_shapes(op, sh1, sh2):
    x1_np = numpy.random.randn(*sh1)
    x2_np = numpy.random.randn(*sh2)
    x1 = dpnp.asarray(x1_np)
    x2 = dpnp.asarray(x2_np)

    # x1 OP x2
    with pytest.raises(ValueError):
        getattr(dpnp, op)(x1, x2)
        getattr(numpy, op)(x1_np, x2_np)


class TestPyIntScalar:
    COMPARISON_OPS = [
        "equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "not_equal",
    ]
    LOGICAL_OPS = ["logical_and", "logical_or", "logical_xor"]

    @pytest.mark.parametrize("op", COMPARISON_OPS)
    @pytest.mark.parametrize("val", [-(2**100), -(2**63) - 1, 2**64, 2**100])
    @pytest.mark.parametrize("dt", get_integer_dtypes(all_int_types=True))
    def test_comparison_out_of_range(self, op, val, dt):
        info = numpy.iinfo(dt)
        a = numpy.array([info.min, 0, info.max], dtype=dt)
        ia = dpnp.array(a)

        assert_equal(getattr(dpnp, op)(ia, val), getattr(numpy, op)(a, val))
        assert_equal(getattr(dpnp, op)(val, ia), getattr(numpy, op)(val, a))

    @pytest.mark.parametrize("op", COMPARISON_OPS)
    @pytest.mark.parametrize("val", [-(2**63) - 1, 2**64])
    def test_comparison_out_of_range_out_order(self, op, val):
        a = numpy.asfortranarray(
            numpy.arange(6, dtype=numpy.int16).reshape(2, 3)
        )
        ia = dpnp.array(a, order="F")

        for x1, x2, ix1, ix2 in [(a, val, ia, val), (val, a, val, ia)]:
            expected = getattr(numpy, op)(x1, x2)
            result = getattr(dpnp, op)(ix1, ix2)
            assert_equal(result, expected)
            assert result.flags.f_contiguous

            iout = dpnp.empty(expected.shape, dtype=dpnp.bool)
            result = getattr(dpnp, op)(ix1, ix2, out=iout)
            assert result is iout
            assert_equal(result, expected)

    @pytest.mark.parametrize(
        "op",
        [
            operator.eq,
            operator.ge,
            operator.gt,
            operator.le,
            operator.lt,
            operator.ne,
        ],
    )
    def test_comparison_out_of_range_operator(self, op):
        a = numpy.array([-1, 0, 1])
        ia = dpnp.array(a)
        assert_equal(op(ia, 2**64), op(a, 2**64))
        assert_equal(op(-(2**64), ia), op(-(2**64), a))

    @pytest.mark.parametrize("op", COMPARISON_OPS)
    def test_comparison_out_of_range_dtype(self, op):
        # with `dtype`, the integer is converted to it as any scalar operand
        ia = dpnp.array([1, 2, 3])
        assert_raises(OverflowError, getattr(dpnp, op), ia, 2**64, dtype="i8")

    @pytest.mark.parametrize("op", COMPARISON_OPS)
    @pytest.mark.parametrize("val", [-(2**64), 2**64])
    @pytest.mark.parametrize(
        "kwargs", [{"casting": "no"}, {"where": False}, {"subok": False}]
    )
    def test_comparison_out_of_range_unsupported_args(self, op, val, kwargs):
        ia = dpnp.array([1, 2, 3])
        msg = f"function={op} with"
        with pytest.raises(NotImplementedError, match=msg):
            getattr(dpnp, op)(ia, val, **kwargs)
        with pytest.raises(NotImplementedError, match=msg):
            getattr(dpnp, op)(val, ia, **kwargs)

    @pytest.mark.parametrize("op", COMPARISON_OPS)
    def test_comparison_out_of_range_dtype_none(self, op):
        a = numpy.array([1, 2, 3])
        ia = dpnp.array(a)
        expected = getattr(numpy, op)(a, 2**64)
        assert_equal(getattr(dpnp, op)(ia, 2**64, dtype=None), expected)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    @pytest.mark.parametrize("op", COMPARISON_OPS)
    def test_comparison_out_of_range_bool(self, xp, op):
        a = xp.array([True, False])
        assert_raises(OverflowError, getattr(xp, op), a, 2**64)
        assert_raises(OverflowError, getattr(xp, op), 2**64, a)

    @pytest.mark.parametrize("op", COMPARISON_OPS)
    @pytest.mark.parametrize("dt", get_float_dtypes())
    def test_comparison_out_of_range_float(self, op, dt):
        a = numpy.array([1.0, 2**64, numpy.inf], dtype=dt)
        ia = dpnp.array(a)
        assert_equal(getattr(dpnp, op)(ia, 2**64), getattr(numpy, op)(a, 2**64))
        assert_equal(getattr(dpnp, op)(2**64, ia), getattr(numpy, op)(2**64, a))

    @pytest.mark.parametrize("op", LOGICAL_OPS)
    @pytest.mark.parametrize("val", [0, 2**40, -(2**63), 2**63 - 1])
    @pytest.mark.parametrize("dt", get_all_dtypes(no_none=True))
    def test_logical(self, op, val, dt):
        a = numpy.array([0, 1, 0, 3], dtype=dt)
        ia = dpnp.array(a)

        assert_equal(getattr(dpnp, op)(ia, val), getattr(numpy, op)(a, val))
        assert_equal(getattr(dpnp, op)(val, ia), getattr(numpy, op)(val, a))

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    @pytest.mark.parametrize("op", LOGICAL_OPS)
    @pytest.mark.parametrize("val", [2**63, -(2**63) - 1])
    @pytest.mark.parametrize("dt", get_all_dtypes(no_none=True))
    @pytest.mark.parametrize("res_dt", [None, bool])
    def test_logical_out_of_int64_range(self, xp, op, val, dt, res_dt):
        a = xp.array([0, 1], dtype=dt)
        func = getattr(xp, op)
        assert_raises(OverflowError, func, a, val, dtype=res_dt)
        assert_raises(OverflowError, func, val, a, dtype=res_dt)


@pytest.mark.parametrize(
    "op", ["isfinite", "isinf", "isnan"], ids=["isfinite", "isinf", "isnan"]
)
@pytest.mark.parametrize(
    "data",
    [
        [dpnp.inf, -1, 0, 1, dpnp.nan],
        [[dpnp.inf, dpnp.nan], [dpnp.nan, 0], [1, dpnp.inf]],
    ],
    ids=[
        "[dpnp.inf, -1, 0, 1, dpnp.nan]",
        "[[dpnp.inf, dpnp.nan], [dpnp.nan, 0], [1, dpnp.inf]]",
    ],
)
@pytest.mark.parametrize("dtype", get_float_complex_dtypes())
def test_finite(op, data, dtype):
    x = dpnp.asarray(data, dtype=dtype)
    np_res = getattr(numpy, op)(x.asnumpy())
    dpnp_res = getattr(dpnp, op)(x)
    assert_equal(dpnp_res, np_res)

    dp_out = dpnp.empty(np_res.shape, dtype=dpnp.bool)
    dpnp_res = getattr(dpnp, op)(x, out=dp_out)
    assert dp_out is dpnp_res
    assert_equal(dpnp_res, np_res)


class TestIsFortran:
    @pytest.mark.parametrize(
        "array, expected",
        [
            (dpnp.ones((2, 4), order="C"), True),
            (dpnp.ones((2, 4), order="F"), False),
        ],
    )
    def test_isfortran_transpose(self, array, expected):
        with pytest.warns(DeprecationWarning, match="isfortran is deprecated"):
            assert dpnp.isfortran(array.T) == expected

    @pytest.mark.parametrize(
        "array, expected",
        [
            (dpnp.ones((2, 4), order="C"), False),
            (dpnp.ones((2, 4), order="F"), True),
        ],
    )
    def test_isfortran_usm_ndarray(self, array, expected):
        with pytest.warns(DeprecationWarning, match="isfortran is deprecated"):
            assert dpnp.isfortran(array.get_array()) == expected

    def test_isfortran_errors(self):
        # unsupported type
        a_np = numpy.ones((2, 3))
        with pytest.warns(DeprecationWarning, match="isfortran is deprecated"):
            assert_raises(TypeError, dpnp.isfortran, a_np)
            assert_raises(TypeError, dpnp.isfortran, [1, 2, 3])

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_isfortran_deprecated(self, order):
        a = numpy.ones((2, 4), dtype="i4", order=order)
        ia = dpnp.array(a, order=order)

        msg = "dpnp.isfortran is deprecated"
        with pytest.warns(DeprecationWarning, match=msg) as record:
            result = dpnp.isfortran(ia)
        assert record[0].filename == __file__

        if numpy_version() >= "2.6.0.dev0":
            msg = "numpy.isfortran is deprecated"
            with pytest.warns(DeprecationWarning, match=msg):
                expected = numpy.isfortran(a)
        else:
            expected = numpy.isfortran(a)
        assert result == expected


@pytest.mark.parametrize("func", ["isneginf", "isposinf"])
@pytest.mark.parametrize(
    "data",
    [
        [dpnp.inf, -1, 0, 1, dpnp.nan, -dpnp.inf],
        [[dpnp.inf, dpnp.nan], [dpnp.nan, 0], [1, -dpnp.inf]],
    ],
    ids=[
        "1D array",
        "2D array",
    ],
)
@pytest.mark.parametrize("dtype", get_float_dtypes())
def test_infinity_sign(func, data, dtype):
    x = dpnp.asarray(data, dtype=dtype)
    np_res = getattr(numpy, func)(x.asnumpy())
    dpnp_res = getattr(dpnp, func)(x)
    assert_equal(dpnp_res, np_res)

    dp_out = dpnp.empty(np_res.shape, dtype=dpnp.bool)
    dpnp_res = getattr(dpnp, func)(x, out=dp_out)
    assert dp_out is dpnp_res
    assert_equal(dpnp_res, np_res)


@pytest.mark.parametrize("func", ["isneginf", "isposinf"])
def test_infinity_sign_errors(func):
    data = [dpnp.inf, 0, -dpnp.inf]

    # unsupported data type
    x = dpnp.asarray(data, dtype="c8")
    x_np = dpnp.asnumpy(x)
    assert_raises(TypeError, getattr(dpnp, func), x)
    assert_raises(TypeError, getattr(numpy, func), x_np)

    # unsupported type
    assert_raises(TypeError, getattr(dpnp, func), data)
    assert_raises(TypeError, getattr(dpnp, func), x_np)

    # unsupported `out` data type
    x = dpnp.asarray(data, dtype=dpnp.default_float_type())
    out = dpnp.empty_like(x, dtype="int32")
    with pytest.raises(ValueError):
        getattr(dpnp, func)(x, out=out)


class TestIsClose:
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_bool=True, no_none=True)
    )
    @pytest.mark.parametrize(
        "rtol", [1e-5, dpnp.array(1e-5), dpnp.full((10,), 1e-5)]
    )
    @pytest.mark.parametrize(
        "atol", [1e-8, dpnp.array(1e-8), dpnp.full((10,), 1e-8)]
    )
    def test_isclose(self, dtype, rtol, atol):
        a = generate_random_numpy_array((10,), dtype=dtype)
        b = a + numpy.array(1e-8, dtype=dtype)

        dpnp_a = dpnp.array(a, dtype=dtype)
        dpnp_b = dpnp.array(b, dtype=dtype)

        np_res = numpy.isclose(a, b, rtol=1e-5, atol=1e-8)
        dpnp_res = dpnp.isclose(dpnp_a, dpnp_b, rtol=rtol, atol=atol)
        assert_equal(dpnp_res, np_res)

    @pytest.mark.parametrize("dtype", get_complex_dtypes())
    @pytest.mark.parametrize("shape", [(4, 4), (16, 16), (4, 4, 4)])
    def test_isclose_complex(self, dtype, shape):
        a = generate_random_numpy_array(shape, dtype=dtype, seed_value=81)
        b = a.copy()

        b = b + numpy.array(1e-6 + 1e-6j, dtype=dtype)

        dpnp_a = dpnp.array(a, dtype=dtype)
        dpnp_b = dpnp.array(b, dtype=dtype)

        np_res = numpy.isclose(a, b)
        dpnp_res = dpnp.isclose(dpnp_a, dpnp_b)
        assert_equal(dpnp_res, np_res)

    @pytest.mark.parametrize(
        "rtol, atol",
        [
            (1e-5, 1e-8),
            (dpnp.array(1e-5), dpnp.array(1e-8)),
        ],
    )
    def test_empty_input(self, rtol, atol):
        a = numpy.array([])
        b = numpy.array([])

        dpnp_a = dpnp.array(a)
        dpnp_b = dpnp.array(b)

        np_res = numpy.isclose(a, b, rtol=1e-5, atol=1e-8)
        dpnp_res = dpnp.isclose(dpnp_a, dpnp_b, rtol=rtol, atol=atol)
        assert_equal(dpnp_res, np_res)

    @pytest.mark.parametrize(
        "rtol, atol",
        [
            (1e-5, 1e-8),
            (dpnp.array(1e-5), dpnp.array(1e-8)),
        ],
    )
    @pytest.mark.parametrize("val", [1.0, numpy.inf, -numpy.inf, numpy.nan])
    def test_input_0d(self, val, rtol, atol):
        dp_arr = dpnp.array(val)
        np_arr = numpy.array(val)

        # array & scalar
        dp_res = dpnp.isclose(dp_arr, val, rtol=rtol, atol=atol)
        np_res = numpy.isclose(np_arr, val, rtol=1e-5, atol=1e-8)
        assert_equal(dp_res, np_res)

        # scalar & array
        dp_res = dpnp.isclose(val, dp_arr, rtol=rtol, atol=atol)
        np_res = numpy.isclose(val, np_arr, rtol=1e-5, atol=1e-8)
        assert_equal(dp_res, np_res)

        # array & array
        dp_res = dpnp.isclose(dp_arr, dp_arr, rtol=rtol, atol=atol)
        np_res = numpy.isclose(np_arr, np_arr, rtol=1e-5, atol=1e-8)
        assert_equal(dp_res, np_res)

    @pytest.mark.parametrize(
        "sh_a, sh_b",
        [
            ((10,), (1,)),
            ((3, 1, 5), (3, 5)),
            ((3, 1, 5), (1, 3, 5)),
            ((1, 10), (10,)),
        ],
    )
    def test_broadcast_shapes(self, sh_a, sh_b):
        a_np = numpy.ones(sh_a)
        b_np = numpy.ones(sh_b)

        a_dp = dpnp.ones(sh_a)
        b_dp = dpnp.ones(sh_b)

        np_res = numpy.isclose(a_np, b_np)
        dp_res = dpnp.isclose(a_dp, b_dp)
        assert_equal(dp_res, np_res)

    @pytest.mark.parametrize(
        "rtol, atol",
        [
            (1e-5, 1e-8),
            (dpnp.array(1e-5), dpnp.array(1e-8)),
        ],
    )
    @pytest.mark.parametrize("equal_nan", [True, 1, "1"])
    def test_equal_nan(self, rtol, atol, equal_nan):
        a = numpy.array([numpy.nan, 1.0])
        b = numpy.array([numpy.nan, 1.0])

        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)

        np_res = numpy.isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=equal_nan)
        dp_res = dpnp.isclose(
            dp_a, dp_b, rtol=rtol, atol=atol, equal_nan=equal_nan
        )
        assert_equal(dp_res, np_res)

    # array-like rtol/atol support requires NumPy >= 2.0
    @testing.with_requires("numpy>=2.0")
    def test_rtol_atol_arrays(self):
        a = numpy.array([2.1, 2.1, 2.1, 2.1, 5, numpy.nan])
        b = numpy.array([2, 2, 2, 2, numpy.nan, 5])
        atol = numpy.array([0.11, 0.09, 1e-8, 1e-8, 1, 1])
        rtol = numpy.array([1e-8, 1e-8, 0.06, 0.04, 1, 1])

        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)
        dp_rtol = dpnp.array(rtol)
        dp_atol = dpnp.array(atol)

        np_res = numpy.isclose(a, b, rtol=rtol, atol=atol)
        dp_res = dpnp.isclose(dp_a, dp_b, rtol=dp_rtol, atol=dp_atol)
        assert_equal(dp_res, np_res)

    @pytest.mark.parametrize(
        "rtol, atol",
        [
            (0 + 1e-5j, 1e-08),
            (1e-05, 0 + 1e-8j),
            (0 + 1e-5j, 0 + 1e-8j),
        ],
    )
    def test_rtol_atol_complex(self, rtol, atol):
        a = dpnp.array([1.0, 1.0])
        b = dpnp.array([1.0, 1.0 + 1e-6])

        dpnp_res = dpnp.isclose(a, b, rtol=rtol, atol=atol)
        np_res = numpy.isclose(a.asnumpy(), b.asnumpy(), rtol=rtol, atol=atol)
        assert_equal(dpnp_res, np_res)

    # NEP 50: float32 vs Python float comparison requires NumPy >= 2.0
    @testing.with_requires("numpy>=2.0")
    def test_rtol_atol_nep50(self):
        below_one = float(1.0 - numpy.finfo("f8").eps)
        f32 = numpy.array(below_one, dtype="f4")
        dp_f32 = dpnp.array(f32)

        assert_equal(
            dpnp.isclose(dp_f32, below_one, rtol=0, atol=0),
            numpy.isclose(f32, below_one, rtol=0, atol=0),
        )

    def test_invalid_input(self):
        # unsupported type
        assert_raises(TypeError, dpnp.isclose, 1.0, 1.0)
        assert_raises(TypeError, dpnp.isclose, [1.0], [1.0])

        # broadcast error
        assert_raises(
            ValueError, dpnp.isclose, dpnp.ones((10,)), dpnp.ones((3, 5))
        )


@pytest.mark.parametrize("a", [numpy.array([1, 2]), numpy.array([1, 1])])
@pytest.mark.parametrize(
    "b",
    [
        numpy.array([1, 2]),
        numpy.array([1, 2, 3]),
        numpy.array([3, 4]),
        numpy.array([1, 3]),
        numpy.array([1]),
        numpy.array([[1], [1]]),
        numpy.array([2]),
        numpy.array([[1], [2]]),
        numpy.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
    ],
)
def test_array_equiv(a, b):
    result = dpnp.array_equiv(dpnp.array(a), dpnp.array(b))
    expected = numpy.array_equiv(a, b)

    assert_equal(result, expected)


@pytest.mark.parametrize("dtype", get_integer_float_dtypes())
def test_array_equiv_dtype(dtype):
    a = numpy.array([1, 2], dtype=dtype)
    b = numpy.array([1, 2], dtype=dtype)
    c = numpy.array([1, 3], dtype=dtype)

    result = dpnp.array_equiv(dpnp.array(a), dpnp.array(b))
    expected = numpy.array_equiv(a, b)

    assert_equal(result, expected)

    result = dpnp.array_equiv(dpnp.array(a), dpnp.array(c))
    expected = numpy.array_equiv(a, c)

    assert_equal(result, expected)


@pytest.mark.parametrize("a", [numpy.array([1, 2]), numpy.array([1, 1])])
def test_array_equiv_scalar(a):
    b = 1
    result = dpnp.array_equiv(dpnp.array(a), b)
    expected = numpy.array_equiv(a, b)

    assert_equal(result, expected)


@pytest.mark.parametrize("dtype", get_integer_float_dtypes())
@pytest.mark.parametrize("equal_nan", [True, False])
def test_array_equal_dtype(dtype, equal_nan):
    a = numpy.array([1, 2], dtype=dtype)
    b = numpy.array([1, 2], dtype=dtype)
    c = numpy.array([1, 3], dtype=dtype)

    result = dpnp.array_equal(dpnp.array(a), dpnp.array(b), equal_nan=equal_nan)
    expected = numpy.array_equal(a, b, equal_nan=equal_nan)

    assert_equal(result, expected)

    result = dpnp.array_equal(dpnp.array(a), dpnp.array(c), equal_nan=equal_nan)
    expected = numpy.array_equal(a, c, equal_nan=equal_nan)

    assert_equal(result, expected)


@pytest.mark.parametrize(
    "a",
    [
        numpy.array([1, 2]),
        numpy.array([1.0, numpy.nan]),
        numpy.array([1.0, numpy.inf]),
    ],
)
def test_array_equal_same_arr(a):
    expected = numpy.array_equal(a, a)
    b = dpnp.array(a)
    result = dpnp.array_equal(b, b)
    assert_equal(result, expected)

    expected = numpy.array_equal(a, a, equal_nan=True)
    result = dpnp.array_equal(b, b, equal_nan=True)
    assert_equal(result, expected)


@pytest.mark.parametrize(
    "a",
    [
        numpy.array([1, 2]),
        numpy.array([1.0, numpy.nan]),
        numpy.array([1.0, numpy.inf]),
    ],
)
def test_array_equal_nan(a):
    a = numpy.array([1.0, numpy.nan])
    b = numpy.array([1.0, 2.0])
    result = dpnp.array_equal(dpnp.array(a), dpnp.array(b), equal_nan=True)
    expected = numpy.array_equal(a, b, equal_nan=True)
    assert_equal(result, expected)


class TestIsin:
    @pytest.mark.parametrize(
        "a",
        [
            numpy.array([1, 2, 3, 4]),
            numpy.array([[1, 2], [3, 4]]),
        ],
    )
    @pytest.mark.parametrize(
        "b",
        [
            numpy.array([2, 4, 6]),
            numpy.array([[1, 3], [5, 7]]),
        ],
    )
    def test_isin_basic(self, a, b):
        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)

        expected = numpy.isin(a, b)
        result = dpnp.isin(dp_a, dp_b)
        assert_equal(result, expected)

    @pytest.mark.parametrize("dtype", get_all_dtypes(no_none=True))
    def test_isin_dtype(self, dtype):
        a = numpy.array([1, 2, 3, 4], dtype=dtype)
        b = numpy.array([2, 4], dtype=dtype)

        dp_a = dpnp.array(a, dtype=dtype)
        dp_b = dpnp.array(b, dtype=dtype)

        expected = numpy.isin(a, b)
        result = dpnp.isin(dp_a, dp_b)
        assert_equal(result, expected)

    @pytest.mark.parametrize(
        "sh_a, sh_b", [((3, 1), (1, 4)), ((2, 3, 1), (1, 1))]
    )
    def test_isin_broadcast(self, sh_a, sh_b):
        a = numpy.arange(numpy.prod(sh_a)).reshape(sh_a)
        b = numpy.arange(numpy.prod(sh_b)).reshape(sh_b)

        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)

        expected = numpy.isin(a, b)
        result = dpnp.isin(dp_a, dp_b)
        assert_equal(result, expected)

    def test_isin_scalar_elements(self):
        a = numpy.array([1, 2, 3])
        b = 2

        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)

        expected = numpy.isin(a, b)
        result = dpnp.isin(dp_a, dp_b)
        assert_equal(result, expected)

    def test_isin_scalar_test_elements(self):
        a = 2
        b = numpy.array([1, 2, 3])

        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)

        expected = numpy.isin(a, b)
        result = dpnp.isin(dp_a, dp_b)
        assert_equal(result, expected)

    def test_isin_empty(self):
        a = numpy.array([], dtype=int)
        b = numpy.array([1, 2, 3])

        dp_a = dpnp.array(a)
        dp_b = dpnp.array(b)

        expected = numpy.isin(a, b)
        result = dpnp.isin(dp_a, dp_b)
        assert_equal(result, expected)

    def test_isin_errors(self):
        q1 = dpctl.SyclQueue()
        q2 = dpctl.SyclQueue()

        a = dpnp.arange(5, sycl_queue=q1)
        b = dpnp.arange(3, sycl_queue=q2)

        # unsupported type for elements or test_elements
        with pytest.raises(TypeError):
            dpnp.isin(dict(), a)

        with pytest.raises(TypeError):
            dpnp.isin(a, dict())

        with pytest.raises(ExecutionPlacementError):
            dpnp.isin(a, b)


# NumPy treats any non-zero byte of a bool as True, see gh-2121
class TestNonstandardBoolBytes:
    def _views(self, values):
        raw = numpy.array(values, dtype=numpy.uint8)
        return raw.view(numpy.bool_), dpnp.asarray(raw).view(dpnp.bool)

    @pytest.mark.parametrize(
        "op",
        [
            "equal",
            "not_equal",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "logical_and",
            "logical_or",
            "logical_xor",
            "bitwise_and",
            "bitwise_or",
            "bitwise_xor",
            "maximum",
            "minimum",
        ],
    )
    def test_binary(self, op):
        a, ia = self._views([0, 1, 2, 255, 3, 0])
        b, ib = self._views([1, 1, 0, 2, 0, 7])

        result = getattr(dpnp, op)(ia, ib)
        expected = getattr(numpy, op)(a, b)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("op", ["iand", "ior", "ixor", "iadd", "imul"])
    @pytest.mark.parametrize("strided", [False, True])
    def test_inplace(self, op, strided):
        # the destination is read as a value too, so its byte must normalize
        a, ia = self._views([0, 1, 2, 255, 3, 0, 128, 127])
        b, ib = self._views([1, 1, 0, 2, 0, 7, 255, 1])
        if strided:
            a, ia, b, ib = a[::2], ia[::2], b[::2], ib[::2]

        getattr(operator, op)(ia, ib)
        getattr(operator, op)(a, b)
        assert_array_equal(ia, a)

        raw = dpnp.asnumpy(ia).view(numpy.uint8)
        assert numpy.all((raw == 0) | (raw == 1))

    @pytest.mark.parametrize("op", ["logical_not", "bitwise_invert"])
    def test_unary(self, op):
        a, ia = self._views([0, 1, 2, 255, 3, 0])

        result = getattr(dpnp, op)(ia)
        expected = getattr(numpy, op)(a)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "op", ["sum", "prod", "max", "min", "all", "any", "argmax", "argmin"]
    )
    def test_reduction(self, op):
        a, ia = self._views([0, 1, 2, 255, 3, 0])

        result = getattr(dpnp, op)(ia)
        expected = getattr(numpy, op)(a)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("op", ["cumulative_sum", "cumulative_prod"])
    @pytest.mark.parametrize("include_initial", [False, True])
    def test_cumulative_bool_out(self, op, include_initial):
        # a bool accumulator must scan normalized values, not the raw bytes
        a, ia = self._views([0, 1, 2, 255, 3, 0, 128, 127])

        result = getattr(dpnp, op)(
            ia, dtype=dpnp.bool, include_initial=include_initial
        )
        expected = getattr(numpy, op)(
            a, dtype=numpy.bool_, include_initial=include_initial
        )
        assert_array_equal(result, expected)

        raw = dpnp.asnumpy(result).view(numpy.uint8)
        assert numpy.all((raw == 0) | (raw == 1))

    def test_result_has_canonical_bytes(self):
        # a computed bool result must only ever hold 0x00 or 0x01; `sort` and
        # `unique` are excluded, they select elements and so carry the bytes
        _, ia = self._views([0, 1, 2, 255, 3, 0])
        _, ib = self._views([1, 1, 0, 2, 0, 7])

        for res in (
            dpnp.equal(ia, ib),
            dpnp.not_equal(ia, ib),
            dpnp.logical_not(ia),
            dpnp.logical_and(ia, ib),
            dpnp.logical_or(ia, ib),
            dpnp.logical_xor(ia, ib),
            dpnp.bitwise_and(ia, ib),
            dpnp.bitwise_or(ia, ib),
            dpnp.bitwise_xor(ia, ib),
            dpnp.maximum(ia, ib),
            dpnp.isin(ia, ib),
            dpnp.max(ia),
            dpnp.min(ia),
            dpnp.all(ia),
            dpnp.any(ia),
        ):
            raw = dpnp.asnumpy(res).view(numpy.uint8)
            assert numpy.all((raw == 0) | (raw == 1))

    @pytest.mark.parametrize(
        "values",
        [[0, 1, 2, 255, 3, 0], [2] * 6, [255] * 6, [0, 128, 0, 127, 254, 1]],
    )
    @pytest.mark.parametrize("kind", [None, "mergesort", "radixsort"])
    def test_sort_kinds_logically_ordered(self, values, kind):
        # dpnp normalizes, so False elements sort before True ones; NumPy
        # leaves the raw bytes in place, so only the logical order matches
        a, ia = self._views(values)
        kwargs = {} if kind is None else {"kind": kind}

        result = dpnp.asnumpy(dpnp.sort(ia, **kwargs)).view(numpy.uint8) != 0
        expected = numpy.sort(a).view(numpy.uint8) != 0
        assert_array_equal(result, expected)

    def test_unique(self):
        a, ia = self._views([0, 1, 2, 255, 3, 0])

        assert_array_equal(dpnp.unique(ia), numpy.unique(a))

    def test_isin(self):
        a, ia = self._views([0, 1, 2, 255, 3, 0])
        b, ib = self._views([1, 1, 0, 2, 0, 7])

        assert_array_equal(dpnp.isin(ia, ib), numpy.isin(a, b))

    def test_searchsorted(self):
        # dpnp normalizes, so the needles compare as True; NumPy orders bool
        # by raw byte, so only the normalized comparison matches
        a, ia = self._views([0, 0, 1, 1])
        v, iv = self._views([2, 255, 0])

        expected = numpy.searchsorted(
            a.view(numpy.uint8) != 0, v.view(numpy.uint8) != 0
        )
        assert_array_equal(dpnp.searchsorted(ia, iv), expected)

    def test_argsort_is_logically_ordered(self):
        raw = numpy.array([0, 1, 2, 255, 3, 0], dtype=numpy.uint8)
        ia = dpnp.asarray(raw).view(dpnp.bool)

        gathered = raw[dpnp.asnumpy(dpnp.argsort(ia))] != 0
        assert_array_equal(gathered, numpy.sort(gathered))
