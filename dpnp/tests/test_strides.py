import math

import numpy
import pytest
from numpy.testing import assert_array_equal

import dpnp

from .helper import (
    assert_dtype_allclose,
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_complex_dtypes,
    get_float_dtypes,
    get_integer_dtypes,
    get_integer_float_dtypes,
    numpy_version,
    zip_params,
)
from .third_party.cupy.testing import with_requires

_COMPLEX_FUNCS = [
    "abs",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctanh",
    "argsort",
    "conjugate",
    "copy",
    "cos",
    "cosh",
    "conjugate",
    "ediff1d",
    "exp",
    "exp2",
    "expm1",
    "imag",
    "log",
    "log10",
    "log1p",
    "log2",
    "max",
    "min",
    "mean",
    "median",
    "negative",
    "positive",
    "real",
    "sign",
    "sin",
    "sinh",
    "sort",
    "sqrt",
    "square",
    "std",
    "tan",
    "tanh",
    "var",
]
_COMPLEX_DTYPES = get_all_dtypes(no_none=True, no_bool=True)
_STRIDES = [2, -1, -3]


def _func_dtype_stride_cases(funcs, dtypes):
    # the strides shift by one each time the dtypes wrap around, so that
    # each dtype meets every stride even if their counts share a divisor
    n = len(dtypes)
    return [
        (func, dtypes[i % n], _STRIDES[(i + i // n) % len(_STRIDES)])
        for i, func in enumerate(funcs)
    ]


@pytest.mark.usefixtures("suppress_divide_invalid_numpy_warnings")
@pytest.mark.parametrize(
    "func, dtype, stride",
    list(
        dict.fromkeys(
            _func_dtype_stride_cases(_COMPLEX_FUNCS, _COMPLEX_DTYPES)
            + [
                (func, dt, -3)
                for func in ["negative", "positive", "square"]
                for dt in _COMPLEX_DTYPES
            ]
            + [("sign", dt, -3) for dt in get_integer_float_dtypes()]
            + [
                (func, dt, -3)
                for func in ["max", "min"]
                for dt in get_complex_dtypes()
            ]
            + [("mean", dt, -3) for dt in get_integer_dtypes()]
            + [
                (func, dpnp.float32, -3)
                for func in [
                    "arccos",
                    "arccosh",
                    "arcsin",
                    "arcsinh",
                    "arctan",
                    "arctanh",
                    "cos",
                    "cosh",
                    "exp",
                    "sin",
                    "sinh",
                    "tan",
                    "tanh",
                ]
            ]
        )
    ),
)
def test_1arg_support_complex(func, dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    if numpy_version() < "2.0.0" and func == "sign":
        pytest.skip("numpy.sign definition is different for complex numbers.")
    # dpnp default is stable
    kwargs = {"kind": "stable"} if func == "argsort" else {}
    result = getattr(dpnp, func)(ia)
    expected = getattr(numpy, func)(a, **kwargs)
    assert_dtype_allclose(result, expected, factor=24)


_FLOAT_FUNCS = [
    "cbrt",
    "ceil",
    "degrees",
    "fabs",
    "floor",
    "radians",
    "trunc",
    "unwrap",
]


@pytest.mark.parametrize(
    "func, dtype, stride",
    list(
        dict.fromkeys(
            zip_params(_FLOAT_FUNCS, get_integer_float_dtypes(), _STRIDES)
            + [
                (func, dt, -3)
                for func in ["ceil", "floor", "trunc"]
                for dt in get_integer_float_dtypes()
            ]
            + [
                (func, dt, -3)
                for func in ["degrees", "fabs", "radians"]
                for dt in get_float_dtypes()
            ]
            + [("fabs", dt, -1) for dt in get_float_dtypes()]
            + [("unwrap", dpnp.float32, -1)]
        )
    ),
)
def test_1arg(func, dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = getattr(dpnp, func)(ia)
    expected = getattr(numpy, func)(a)

    # numpy.ceil, numpy.floor, numpy.trunc always return float dtype for
    # NumPy < 2.1.0 while for NumPy >= 2.1.0, output has the dtype of input
    # (dpnp follows this behavior)
    if numpy_version() < "2.1.0":
        check_type = False
    else:
        check_type = True
    assert_dtype_allclose(result, expected, check_type=check_type)


@pytest.mark.usefixtures("suppress_divide_invalid_numpy_warnings")
@pytest.mark.parametrize(
    "dtype, stride", zip_params(get_integer_float_dtypes(), _STRIDES)
)
def test_rsqrt(dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = dpnp.rsqrt(ia)
    expected = 1 / numpy.sqrt(a)
    assert_dtype_allclose(result, expected)


@pytest.mark.parametrize(
    "dtype, stride",
    list(
        dict.fromkeys(
            zip_params(get_integer_float_dtypes(), _STRIDES)
            + [(dt, -3) for dt in get_integer_float_dtypes()]
            + [(get_float_dtypes()[-1], 2), (dpnp.int64, 2)]
        )
    ),
)
def test_logsumexp(dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = dpnp.logsumexp(ia)
    expected = numpy.logaddexp.reduce(a)
    # for int8, uint8, NumPy returns float16 but dpnp returns float64
    # for int16, uint16, NumPy returns float32 but dpnp returns float64
    flag = dtype in [dpnp.int8, dpnp.uint8, dpnp.int16, dpnp.uint16]
    assert_dtype_allclose(result, expected, check_only_type_kind=flag)


@pytest.mark.parametrize(
    "dtype, stride", zip_params(get_integer_float_dtypes(), _STRIDES)
)
def test_cumlogsumexp(dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = dpnp.cumlogsumexp(ia)
    expected = numpy.logaddexp.accumulate(a)
    # for int8, uint8, NumPy returns float16 but dpnp returns float64
    # for int16, uint16, NumPy returns float32 but dpnp returns float64
    flag = dtype in [dpnp.int8, dpnp.uint8, dpnp.int16, dpnp.uint16]
    assert_dtype_allclose(result, expected, check_only_type_kind=flag)


@pytest.mark.parametrize("dtype", get_integer_float_dtypes())
@pytest.mark.parametrize("stride", [2, -1, -3])
def test_reduce_hypot(dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = dpnp.reduce_hypot(ia)
    expected = numpy.hypot.reduce(a)
    # for int8, uint8, NumPy returns float16 but dpnp returns float64
    # for int16, uint16, NumPy returns float32 but dpnp returns float64
    flag = dtype in [dpnp.int8, dpnp.uint8, dpnp.int16, dpnp.uint16]
    assert_dtype_allclose(result, expected, check_only_type_kind=flag)


_ERF_FUNCS = [
    ("erf", -3, 3),
    ("erfc", -3, 3),
    ("erfcx", -3, 3),
    ("erfinv", -1, 1),
    ("erfcinv", 0, 2),
    ("ndtri", 0, 1),
]


@with_requires("scipy")
@pytest.mark.parametrize(
    "func, low, high, stride",
    list(
        dict.fromkeys(
            [(*f, st) for f, st in zip_params(_ERF_FUNCS, _STRIDES)]
            + [(*f, -3) for f in _ERF_FUNCS]
            + [(*f, -1) for f in _ERF_FUNCS if f[0] in ("erfcx", "erfinv")]
        )
    ),
)
def test_erf_funcs(func, low, high, stride):
    import scipy.special

    x = generate_random_numpy_array(10, low=low, high=high)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = getattr(dpnp.scipy.special, func)(ia)
    expected = getattr(scipy.special, func)(a)
    assert_dtype_allclose(result, expected)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "dtype, stride", zip_params(get_float_complex_dtypes(), _STRIDES)
)
def test_reciprocal(dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = dpnp.reciprocal(ia)
    expected = numpy.reciprocal(a)
    assert_dtype_allclose(result, expected)


@pytest.mark.parametrize("dtype", get_complex_dtypes())
@pytest.mark.parametrize("stride", [2, -1, -3])
def test_angle(dtype, stride):
    x = generate_random_numpy_array(10, dtype=dtype)
    a, ia = x[::stride], dpnp.array(x)[::stride]

    result = dpnp.angle(ia)
    expected = numpy.angle(a)
    assert_dtype_allclose(result, expected)


@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        [
            "add",
            "arctan2",
            "divide",
            "fmax",
            "fmin",
            "hypot",
            "logaddexp",
            "logaddexp2",
            "maximum",
            "minimum",
            "multiply",
            "power",
            "subtract",
        ],
        get_integer_float_dtypes(),
    )
    + [("logaddexp2", dpnp.float32)],
)
@pytest.mark.usefixtures("suppress_divide_invalid_numpy_warnings")
def test_2args(func, dtype):
    # Integers to negative integer powers are not allowed
    dt_list = [dpnp.int8, dpnp.int16, dpnp.int32, dpnp.int64]
    low = 0 if func == "power" and dtype in dt_list else -10
    a = generate_random_numpy_array((3, 3), dtype=dtype, low=low)
    ia = dpnp.array(a)
    b, ib = a.T, ia.T

    result = getattr(dpnp, func)(ia, ib)
    expected = getattr(numpy, func)(a, b)
    assert_dtype_allclose(result, expected)


@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        [
            "bitwise_and",
            "bitwise_or",
            "bitwise_xor",
            "left_shift",
            "right_shift",
        ],
        get_integer_dtypes(),
    ),
)
def test_bitwise(func, dtype):
    # negative values for shift is not supported
    low = 0 if func in ["left_shift", "right_shift"] else -10
    a = generate_random_numpy_array((3, 3), dtype=dtype, low=low)
    ia = dpnp.array(a)
    b, ib = a.T, ia.T

    result = getattr(dpnp, func)(ia, ib)
    expected = getattr(numpy, func)(a, b)
    assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", get_integer_float_dtypes())
def test_copysign(dtype):
    a = generate_random_numpy_array((3, 3), dtype=dtype)
    ia = dpnp.array(a)
    b, ib = -a.T, dpnp.negative(ia.T)

    result = dpnp.copysign(ia, ib)
    expected = numpy.copysign(a, b)
    assert_dtype_allclose(result, expected)


@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        ["fmod", "true_divide", "remainder"],
        get_all_dtypes(no_none=True, no_complex=True),
    )
    + [("fmod", dpnp.int32)],
)
def test_division(func, dtype):
    a = generate_random_numpy_array((3, 3), dtype=dtype)
    ia = dpnp.array(a)
    b, ib = a.T + 1, ia.T + 1

    result = getattr(dpnp, func)(ia, ib)
    expected = getattr(numpy, func)(a, b)
    assert_dtype_allclose(result, expected)


@pytest.mark.usefixtures("suppress_invalid_numpy_warnings")
@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        ["add", "multiply", "power", "subtract"],
        get_all_dtypes(no_none=True, no_bool=True),
    ),
)
def test_2args_out(func, dtype):
    shape = (5, 3, 2)
    out = numpy.empty(shape, dtype=dtype)[::3]
    iout = dpnp.empty(shape, dtype=dtype)[::3]

    a = generate_random_numpy_array(out.shape, dtype=dtype)
    b = numpy.full(out.shape, fill_value=0.7, dtype=dtype)
    ia, ib = dpnp.array(a), dpnp.array(b)

    expected = getattr(numpy, func)(a, b, out=out)
    result = getattr(dpnp, func)(ia, ib, out=iout)

    assert result is iout
    assert_dtype_allclose(result, expected)


@pytest.mark.usefixtures("suppress_invalid_numpy_warnings")
@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        ["add", "multiply", "power", "subtract"],
        get_all_dtypes(no_none=True, no_bool=True),
    ),
)
def test_2args_in_out(func, dtype):
    sh = (3, 4, 2)
    out = numpy.empty(sh, dtype=dtype)[::2]
    iout = dpnp.empty(sh, dtype=dtype)[::2]

    a = generate_random_numpy_array(sh, dtype=dtype)
    b = numpy.full(sh, fill_value=0.7, dtype=dtype)
    ia, ib = dpnp.array(a), dpnp.array(b)

    a, b = a[::2], b[::2].transpose()
    ia, ib = ia[::2], ib[::2].transpose()

    expected = getattr(numpy, func)(a, b, out=out)
    result = getattr(dpnp, func)(ia, ib, out=iout)
    assert result is iout
    assert_dtype_allclose(result, expected)


@pytest.mark.parametrize("func", ["add", "multiply", "power", "subtract"])
@pytest.mark.parametrize("dtype", get_all_dtypes(no_none=True, no_bool=True))
@pytest.mark.skip("dpctl doesn't support type mismatch of out array")
def test_2args_in_out_diff_out_dtype(func, dtype):
    sh = (3, 3, 2)
    out = numpy.ones(sh, dtype=numpy.complex64)[::2]
    iout = dpnp.ones(sh, dtype=dpnp.complex64)[::2]

    a = generate_random_numpy_array(sh, dtype=dtype)
    b = numpy.full(sh, fill_value=0.7, dtype=dtype)
    ia, ib = dpnp.array(a), dpnp.array(b)

    a, b = a[::2].T, b[::2]
    ia, ib = ia[::2].T, ib[::2]

    expected = getattr(numpy, func)(a, b, out=out)
    result = getattr(dpnp, func)(ia, ib, out=iout)

    assert result is iout
    assert_dtype_allclose(result, expected)


@pytest.mark.usefixtures("suppress_invalid_numpy_warnings")
@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        ["add", "multiply", "power", "subtract"],
        get_all_dtypes(no_none=True, no_bool=True),
    ),
)
def test_2args_in_overlap(func, dtype):
    size = 5
    # Integers to negative integer powers are not allowed
    dt_list = [dpnp.int8, dpnp.int16, dpnp.int32, dpnp.int64]
    low = 0 if func == "power" and dtype in dt_list else -10
    a = generate_random_numpy_array(2 * size, dtype=dtype, low=low)
    ia = dpnp.array(a)

    expected = getattr(numpy, func)(a[size::], a[::2], out=a[:size:])
    result = getattr(dpnp, func)(ia[size::], ia[::2], out=ia[:size:])

    assert_dtype_allclose(result, expected)
    assert_dtype_allclose(ia, a)


@pytest.mark.usefixtures("suppress_invalid_numpy_warnings")
@pytest.mark.parametrize(
    "func, dtype",
    zip_params(
        ["add", "multiply", "power", "subtract"],
        get_all_dtypes(no_none=True, no_bool=True),
    ),
)
def test_2args_in_out_overlap(func, dtype):
    a = generate_random_numpy_array((4, 3, 2), dtype=dtype)
    b = numpy.full(a[::2].shape, fill_value=0.7, dtype=dtype)
    ia, ib = dpnp.array(a), dpnp.array(b)

    expected = getattr(numpy, func)(a[::2], b, out=a[1::2])
    result = getattr(dpnp, func)(ia[::2], ib, out=ia[1::2])

    assert_dtype_allclose(result, expected)
    assert_dtype_allclose(ia, a)
