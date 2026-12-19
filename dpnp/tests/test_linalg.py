import itertools
import warnings

import dpctl
import numpy
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
    assert_raises_regex,
)

import dpnp
import dpnp.tensor as dpt
from dpnp.exceptions import AxisError, ExecutionPlacementError

from .helper import (
    assert_dtype_allclose,
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_complex_dtypes,
    get_float_dtypes,
    get_integer_dtypes,
    get_integer_float_dtypes,
    has_support_aspect64,
    numpy_version,
    zip_params,
)
from .qr_helper import check_qr
from .third_party.cupy import testing

ALL_DTYPES_NO_BOOL = get_all_dtypes(no_none=True, no_bool=True)


def vvsort(val, vec, size, xp):
    val_kwargs = {}
    if hasattr(val, "sycl_queue"):
        val_kwargs["sycl_queue"] = getattr(val, "sycl_queue", None)

    vec_kwargs = {}
    if hasattr(vec, "sycl_queue"):
        vec_kwargs["sycl_queue"] = getattr(vec, "sycl_queue", None)

    for i in range(size):
        imax = i
        for j in range(i + 1, size):
            unravel_imax = numpy.unravel_index(imax, val.shape)
            unravel_j = numpy.unravel_index(j, val.shape)
            if xp.abs(val[unravel_imax]) < xp.abs(val[unravel_j]):
                imax = j

        unravel_i = numpy.unravel_index(i, val.shape)
        unravel_imax = numpy.unravel_index(imax, val.shape)

        # swap elements in val array
        temp = xp.array(val[unravel_i], dtype=val.dtype, **val_kwargs)
        val[unravel_i] = val[unravel_imax]
        val[unravel_imax] = temp

        # swap corresponding columns in vec matrix
        temp = xp.array(vec[:, i], dtype=vec.dtype, **vec_kwargs)
        vec[:, i] = vec[:, imax]
        vec[:, imax] = temp


# check linear algebra functions from dpnp.linalg
# with multidimensional usm_ndarray as input
@pytest.mark.parametrize(
    "func, gen_kwargs, func_kwargs",
    [
        pytest.param("cholesky", {"hermitian": True}, {}),
        pytest.param("cond", {}, {}),
        pytest.param("det", {}, {}),
        pytest.param("eig", {}, {}),
        pytest.param("eigh", {"hermitian": True}, {}),
        pytest.param("eigvals", {}, {}),
        pytest.param("eigvalsh", {"hermitian": True}, {}),
        pytest.param("inv", {}, {}),
        pytest.param("matrix_power", {}, {"n": 4}),
        pytest.param("matrix_rank", {}, {}),
        pytest.param("norm", {}, {}),
        pytest.param("pinv", {}, {}),
        pytest.param("qr", {}, {}),
        pytest.param("slogdet", {}, {}),
        pytest.param("solve", {}, {}),
        pytest.param("svd", {}, {}),
        pytest.param("tensorinv", {}, {"ind": 1}),
        pytest.param("tensorsolve", {}, {}),
    ],
)
def test_usm_ndarray_linalg_batch(func, gen_kwargs, func_kwargs):
    shape = (
        (2, 2, 3, 3) if func not in ["tensorinv", "tensorsolve"] else (4, 2, 2)
    )

    if func == "tensorsolve":
        shape_b = (4,)
        dpt_args = [
            dpt.asarray(
                generate_random_numpy_array(shape, seed_value=81, **gen_kwargs)
            ),
            dpt.asarray(
                generate_random_numpy_array(
                    shape_b, seed_value=81, **gen_kwargs
                )
            ),
        ]
    elif func in ["lstsq", "solve"]:
        dpt_args = [
            dpt.asarray(
                generate_random_numpy_array(shape, seed_value=81, **gen_kwargs)
            )
            for _ in range(2)
        ]
    else:
        dpt_args = [
            dpt.asarray(generate_random_numpy_array(shape, **gen_kwargs))
        ]

    result = getattr(dpnp.linalg, func)(*dpt_args, **func_kwargs)

    if isinstance(result, tuple):
        for res in result:
            assert isinstance(res, dpnp.ndarray)
    else:
        assert isinstance(result, dpnp.ndarray)


# check linear algebra functions from dpnp
# with multidimensional usm_ndarray as input
@pytest.mark.parametrize(
    "func",
    [
        # N-D dot is deprecated, the warning is checked in TestDot
        pytest.param(
            "dot",
            marks=pytest.mark.filterwarnings(
                "ignore:dpnp.dot received arrays:DeprecationWarning"
            ),
        ),
        "inner",
        "kron",
        "matmul",
        "outer",
        "tensordot",
        "vdot",
    ],
)
def test_usm_ndarray_linearalgebra_batch(func):
    shape = (2, 2, 2, 2)

    dpt_args = [
        dpt.asarray(generate_random_numpy_array(shape, seed_value=81))
        for _ in range(2)
    ]

    result = getattr(dpnp, func)(*dpt_args)

    assert isinstance(result, dpnp.ndarray)


def _make_hpd_np(shape, dtype, order="C"):
    """Random Hermitian positive-definite matrix (or a batch of them)."""
    # integers are truncated: [-1, 1) would give only zeros
    low, high = (-2, 2) if numpy.issubdtype(dtype, numpy.integer) else (-1, 1)
    a = generate_random_numpy_array(shape, dtype, low=low, high=high)
    n = shape[-1]
    a = a @ numpy.swapaxes(a, -1, -2).conj() + n * numpy.eye(n, dtype=dtype)
    return numpy.array(a, order=order)


def _make_tri_np(shape, dtype, lower):
    """
    Random triangular matrix (or a batch of them), well conditioned also with
    a unit diagonal, with large values in the other triangle, which must not
    be read. The diagonal is ``n + 1``: wrong if read with a unit diagonal.

    """

    n = shape[-1]
    if numpy.issubdtype(dtype, numpy.inexact):
        # a small triangle keeps a unit diagonal dominant
        a = generate_random_numpy_array(shape, dtype, low=-1, high=1)
        a /= max(n, 1)
        big = 1e3
    else:
        # integers are truncated: [-2, 2) gives -1, 0 and 1
        a = generate_random_numpy_array(shape, dtype, low=-2, high=2)
        big = 100
    used = numpy.tri(n, k=-1, dtype=bool)
    a = numpy.where(used if lower else used.T, a, numpy.asarray(big, dtype))
    a[..., numpy.eye(n, dtype=bool)] = n + 1
    return a


def _solve_tri_np(a, b, trans=0, lower=False, unit_diagonal=False):
    """NumPy reference of `solve_triangular`."""
    t = numpy.tril(a) if lower else numpy.triu(a)
    if unit_diagonal:
        t[..., numpy.eye(a.shape[-1], dtype=bool)] = 1
    if trans in (1, "T"):
        t = numpy.swapaxes(t, -1, -2)
    elif trans in (2, "C"):
        t = numpy.swapaxes(t, -1, -2).conj()
    return numpy.linalg.solve(t, b)


def _with_layout(x_np, layout):
    """dpnp copy of `x_np` in the C, F, strided or negative-stride layout."""
    if layout in ("C", "F"):
        return dpnp.array(x_np, order=layout)
    if layout == "strided":
        step = (slice(None, None, 2),) * x_np.ndim
        base = numpy.zeros(tuple(2 * d for d in x_np.shape), x_np.dtype)
        base[step] = x_np
        return dpnp.array(base)[step]
    flip = (slice(None, None, -1),) * x_np.ndim
    return dpnp.array(x_np[flip])[flip]


def _tri(a, lower):
    xp = numpy if isinstance(a, numpy.ndarray) else dpnp
    return xp.tril(a) if lower else xp.triu(a)


def _other_tri(a, lower):
    xp = numpy if isinstance(a, numpy.ndarray) else dpnp
    return xp.triu(a, k=1) if lower else xp.tril(a, k=-1)


def _cholesky_np(a, lower):
    l_np = numpy.linalg.cholesky(a)
    return l_np if lower else numpy.swapaxes(l_np, -1, -2).conj()


class TestChoFactor:
    @pytest.mark.parametrize(
        "dtype, order, lower, shape",
        zip_params(
            ALL_DTYPES_NO_BOOL,
            ["C", "F"],
            [True, False],
            [(1, 1), (2, 2), (3, 3), (5, 5)],
        ),
    )
    def test_cho_factor(self, shape, lower, order, dtype):
        a_np = _make_hpd_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        c, low = dpnp.scipy.linalg.cho_factor(a_dp, lower=lower)
        assert low is lower
        assert c.flags.c_contiguous

        expected = _cholesky_np(a_np, lower)
        assert_dtype_allclose(
            _tri(c, lower), expected, check_only_type_kind=True
        )
        assert (_other_tri(c, lower) == 0).all()

    @pytest.mark.parametrize(
        "dtype, order, lower, shape",
        zip_params(
            get_float_complex_dtypes(),
            ["C", "F"],
            [True, False],
            [(1, 1, 1), (2, 3, 3), (3, 2, 4, 4)],
        ),
    )
    def test_batched(self, shape, lower, order, dtype):
        a_np = _make_hpd_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        c, low = dpnp.scipy.linalg.cho_factor(a_dp, lower=lower)
        # SciPy >= 1.18 returns `lower` tiled to the batch shape
        assert low is lower
        assert c.shape == shape

        expected = _cholesky_np(a_np, lower)
        assert_dtype_allclose(_tri(c, lower), expected)
        assert (_other_tri(c, lower) == 0).all()

    @pytest.mark.parametrize(
        "dtype, lower", zip_params(get_float_complex_dtypes(), [True, False])
    )
    def test_unused_triangle_ignored(self, lower, dtype):
        a_np = _make_hpd_np((4, 4), dtype)
        expected = _cholesky_np(a_np, lower)

        # only the selected triangle has to be referenced
        a_np[
            numpy.triu_indices(4, 1) if lower else numpy.tril_indices(4, -1)
        ] = numpy.nan
        a_dp = dpnp.array(a_np)

        c, _ = dpnp.scipy.linalg.cho_factor(
            a_dp, lower=lower, check_finite=False
        )
        assert_dtype_allclose(_tri(c, lower), expected)

    @pytest.mark.parametrize("lower", [True, False])
    @pytest.mark.parametrize("order", ["C", "F"])
    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_overwrite_inplace(self, lower, order, dtype):
        a_np = _make_hpd_np((4, 4), dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        c, _ = dpnp.scipy.linalg.cho_factor(a_dp, lower=lower, overwrite_a=True)
        assert c is a_dp

        assert_dtype_allclose(_tri(c, lower), _cholesky_np(a_np, lower))
        # the other triangle keeps the input data
        assert_array_equal(_other_tri(c, lower), _other_tri(a_np, lower))

    @pytest.mark.parametrize("case", ["int", "batched", "strided"])
    def test_overwrite_copy(self, case):
        if case == "int":
            a_dp = dpnp.array([[4, 2], [2, 3]], dtype=dpnp.int32)
        elif case == "batched":
            a_dp = dpnp.ones((2, 2, 2)) + dpnp.eye(2)
        else:
            a_dp = (dpnp.ones((4, 4)) + 4 * dpnp.eye(4))[::2, ::2]
        a_orig = a_dp.copy()

        c, _ = dpnp.scipy.linalg.cho_factor(a_dp, overwrite_a=True)
        assert c is not a_dp
        assert_array_equal(a_dp, a_orig)

    def test_overwrite_read_only(self):
        a_dp = dpnp.array([[4.0, 2.0], [2.0, 3.0]])
        a_dp.flags["W"] = False
        a_orig = a_dp.copy()

        c, _ = dpnp.scipy.linalg.cho_factor(a_dp, overwrite_a=True)
        assert c is not a_dp
        assert_array_equal(a_dp, a_orig)

    @pytest.mark.parametrize("overwrite_a", [False, True])
    def test_usm_ndarray(self, overwrite_a):
        a_np = _make_hpd_np((3, 3), dpnp.default_float_type(), order="F")
        a = dpt.asarray(a_np, order="F")

        c, low = dpnp.scipy.linalg.cho_factor(a, overwrite_a=overwrite_a)
        assert isinstance(c, dpnp.ndarray)
        assert_dtype_allclose(_tri(c, low), _cholesky_np(a_np, low))
        assert numpy.array_equal(dpt.asnumpy(a), a_np) is not overwrite_a

    @pytest.mark.parametrize(
        "seq, lower", zip_params([list, tuple], [True, False])
    )
    def test_lower_sequence(self, lower, seq):
        a_dp = dpnp.array(_make_hpd_np((3, 3), dpnp.default_float_type()))
        c, low = dpnp.scipy.linalg.cho_factor(a_dp, lower=seq([lower]))
        assert low is lower
        assert (_other_tri(c, lower) == 0).all()

    @pytest.mark.parametrize("shape", [(0, 0), (2, 0, 0), (0, 2, 2)])
    def test_empty(self, shape):
        a_dp = dpnp.empty(shape)
        c, low = dpnp.scipy.linalg.cho_factor(a_dp)
        assert c.shape == shape
        assert c.dtype == dpnp.default_float_type(sycl_queue=a_dp.sycl_queue)
        assert low is False

    def test_not_positive_definite(self):
        a_dp = dpnp.array([[1.0, 2.0], [2.0, 1.0]])
        assert_raises(
            dpnp.linalg.LinAlgError, dpnp.scipy.linalg.cho_factor, a_dp
        )

        # failing matrix first: on an Arrow Lake iGPU under WSL only (not on
        # native Linux), single-precision potrf_batch was seen to miss
        # failures at odd batch indices
        a_dp = dpnp.stack([-dpnp.eye(3), dpnp.eye(3), dpnp.eye(3)])
        assert_raises(
            dpnp.linalg.LinAlgError, dpnp.scipy.linalg.cho_factor, a_dp
        )

    @pytest.mark.parametrize(
        "lower, bad",
        zip_params([True, False], [numpy.inf, -numpy.inf, numpy.nan]),
    )
    def test_check_finite_raises(self, bad, lower):
        a_dp = dpnp.array([[4.0, 2.0], [2.0, bad]])
        assert_raises_regex(
            ValueError,
            "must not contain infs or NaNs",
            dpnp.scipy.linalg.cho_factor,
            a_dp,
            lower=lower,
        )

        # like SciPy, the triangle not referenced is checked too
        a_dp = dpnp.array([[4.0, 2.0], [2.0, 3.0]])
        a_dp[(0, 1) if lower else (1, 0)] = bad
        assert_raises_regex(
            ValueError,
            "must not contain infs or NaNs",
            dpnp.scipy.linalg.cho_factor,
            a_dp,
            lower=lower,
        )

    @pytest.mark.parametrize("low", [numpy.array([True, False]), [True, False]])
    def test_lower_array_errors(self, low):
        # SciPy >= 1.18 accepts unequal values, dpnp does not
        a_dp = dpnp.stack([dpnp.eye(2), 2 * dpnp.eye(2)])
        assert_raises_regex(
            ValueError,
            "must be equal",
            dpnp.scipy.linalg.cho_factor,
            a_dp,
            lower=low,
        )

    @pytest.mark.parametrize("low", [[], numpy.array([])])
    def test_lower_empty(self, low):
        # SciPy raises for an empty `lower`
        assert_raises_regex(
            ValueError,
            "must not be empty",
            dpnp.scipy.linalg.cho_factor,
            dpnp.eye(2),
            lower=low,
        )

    @pytest.mark.parametrize(
        "low",
        [
            "False",
            b"False",
            ["False"],
            "",
            [""],
            None,
            1j,
            numpy.array([1j]),
            dpnp.array([1j]),
        ],
    )
    def test_lower_invalid_type(self, low):
        # SciPy raises for a string; None and complex are not bool either
        assert_raises_regex(
            ValueError,
            "must be a bool",
            dpnp.scipy.linalg.cho_factor,
            dpnp.eye(2),
            lower=low,
        )

    def test_errors(self):
        a_dp = dpnp.ones((2, 3))
        assert_raises_regex(
            ValueError,
            "Expected a square matrix",
            dpnp.scipy.linalg.cho_factor,
            a_dp,
        )

        a_dp = dpnp.ones(3)
        assert_raises_regex(
            ValueError,
            r"got a1.shape=\(1, 3\)",
            dpnp.scipy.linalg.cho_factor,
            a_dp,
        )

        a_np = numpy.eye(2)
        assert_raises(TypeError, dpnp.scipy.linalg.cho_factor, a_np)

    @pytest.mark.parametrize("shape", [(), (1,)])
    def test_scalar_like(self, shape):
        # as in SciPy, viewed as a 1x1 matrix
        c, _ = dpnp.scipy.linalg.cho_factor(dpnp.full(shape, 4.0))
        assert_allclose(c, numpy.full((1, 1), 2.0))


class TestChoSolve:
    @pytest.mark.parametrize(
        "dtype, order, lower, rhs_cols, n",
        zip_params(
            ALL_DTYPES_NO_BOOL,
            ["C", "F"],
            [True, False],
            [None, 1, 3],
            [1, 2, 3, 5],
        ),
    )
    def test_cho_solve(self, n, rhs_cols, lower, order, dtype):
        a_np = _make_hpd_np((n, n), dtype)
        b_shape = (n,) if rhs_cols is None else (n, rhs_cols)
        b_np = generate_random_numpy_array(b_shape, dtype, order)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np), lower=lower)
        # exercise both C- and F-contiguous factors
        c = dpnp.array(c, order=order)
        b_dp = dpnp.array(b_np, order=order)

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp)
        assert x.shape == b_shape
        assert_array_equal(b_dp, b_np)

        expected = numpy.linalg.solve(a_np, b_np)
        assert_dtype_allclose(x, expected, check_only_type_kind=True)

    @pytest.mark.parametrize(
        "dtype, lower", zip_params(get_float_complex_dtypes(), [True, False])
    )
    def test_cholesky_factor(self, lower, dtype):
        a_np = _make_hpd_np((4, 4), dtype)
        b_np = generate_random_numpy_array((4, 2), dtype)

        # a factor with zeroed other triangle, e.g. from dpnp.linalg.cholesky
        c = dpnp.linalg.cholesky(dpnp.array(a_np), upper=not lower)
        x = dpnp.scipy.linalg.cho_solve((c, lower), dpnp.array(b_np))

        assert_dtype_allclose(x, numpy.linalg.solve(a_np, b_np))

    @pytest.mark.parametrize(
        "b_dtype, c_dtype",
        zip_params(ALL_DTYPES_NO_BOOL, get_float_complex_dtypes())
        + [(dpnp.complex64, get_complex_dtypes()[-1])],
    )
    def test_mixed_dtypes(self, c_dtype, b_dtype):
        a_np = _make_hpd_np((3, 3), c_dtype)
        b_np = generate_random_numpy_array((3, 2), b_dtype)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np))
        x = dpnp.scipy.linalg.cho_solve((c, low), dpnp.array(b_np))

        # the accuracy is limited by the precision of the factor
        tol = 10 * numpy.finfo(c_dtype).resolution
        expected = numpy.linalg.solve(a_np, b_np)
        assert_allclose(x, expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "dtype, overwrite_b, order, c_shape",
        zip_params(
            get_float_dtypes(), [True, False], ["C", "F"], [(4, 4), (2, 4, 4)]
        )
        + [(dpnp.float32, False, "F", (2, 4, 4))],
    )
    def test_real_factor_complex_rhs(self, c_shape, order, overwrite_b, dtype):
        # a real factor needs no conjugation even for a complex result
        b_dtype = numpy.result_type(dtype, numpy.complex64)
        a_np = _make_hpd_np(c_shape, dtype)
        b_np = generate_random_numpy_array(c_shape[:-1] + (2,), b_dtype)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np))
        c = dpnp.array(c, order=order)
        b_dp = dpnp.array(b_np, order="F")

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp, overwrite_b=overwrite_b)
        if overwrite_b and len(c_shape) == 2:
            assert x is b_dp
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, b_np))

    @pytest.mark.parametrize(
        "dtype, order, b_shape",
        zip_params(get_float_complex_dtypes(), ["C", "F"], [(3,), (3, 2)])
        + [(get_complex_dtypes()[-1], "C", (3,))],
    )
    def test_overwrite_inplace(self, b_shape, order, dtype):
        a_np = _make_hpd_np((3, 3), dtype)
        b_np = generate_random_numpy_array(b_shape, dtype)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np))
        c = dpnp.array(c, order=order)
        b_dp = dpnp.array(b_np, order="F")

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp, overwrite_b=True)
        assert x is b_dp
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, b_np))

    @pytest.mark.parametrize("case", ["C-contig", "int", "strided"])
    def test_overwrite_copy(self, case):
        if case == "C-contig":
            b_dp = dpnp.ones((3, 2), order="C")
        elif case == "int":
            b_dp = dpnp.ones((3, 2), dtype=dpnp.int32, order="F")
        else:
            b_dp = dpnp.ones((6, 2), order="F")[::2]

        c, low = dpnp.scipy.linalg.cho_factor(4 * dpnp.eye(3))
        b_orig = b_dp.copy()

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp, overwrite_b=True)
        assert x is not b_dp
        assert_array_equal(b_dp, b_orig)
        assert_allclose(x, b_orig / 4)

    def test_overwrite_read_only(self):
        c, low = dpnp.scipy.linalg.cho_factor(4 * dpnp.eye(2))
        b_dp = dpnp.ones(2)
        b_dp.flags["W"] = False

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp, overwrite_b=True)
        assert x is not b_dp
        assert_allclose(x, numpy.full(2, 0.25))

    @pytest.mark.parametrize(
        "dtype, order, lower, c_shape, b_shape",
        [
            (*t[:3], *t[3])
            for t in zip_params(
                get_float_complex_dtypes(),
                ["C", "F"],
                [True, False],
                [
                    ((1, 2, 2), (2,)),
                    ((2, 4, 4), (4,)),
                    ((2, 4, 4), (4, 3)),
                    ((2, 4, 4), (2, 4, 1)),
                    ((2, 4, 4), (1, 4, 3)),
                    ((2, 3, 4, 4), (1, 3, 4, 2)),
                    ((2, 3, 4, 4), (2, 1, 4, 2)),
                    ((3, 4, 4), (1, 1, 4, 2)),
                    ((4, 4), (2, 4, 3)),
                    ((4, 4), (2, 3, 4, 1)),
                ],
            )
        ],
    )
    def test_batched(self, c_shape, b_shape, lower, order, dtype):
        a_np = _make_hpd_np(c_shape, dtype)
        b_np = generate_random_numpy_array(b_shape, dtype, order)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np), lower=lower)
        c = dpnp.array(c, order=order)
        b_dp = dpnp.array(b_np, order=order)

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp)

        if b_np.ndim == 1:
            b_exp = numpy.broadcast_to(b_np, c_shape[:-1])[..., None]
            expected = numpy.linalg.solve(a_np, b_exp)[..., 0]
        else:
            expected = numpy.linalg.solve(a_np, b_np)
        assert x.shape == expected.shape
        assert_dtype_allclose(x, expected)
        assert_array_equal(b_dp, b_np)

    @pytest.mark.parametrize(
        "dtype, lower", zip_params(get_float_complex_dtypes(), [True, False])
    )
    def test_batched_column_major_factor(self, lower, dtype):
        # each factor F-contiguous: passed to oneMKL without a copy
        a_np = _make_hpd_np((3, 4, 4), dtype)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np), lower=lower)
        c = dpnp.ascontiguousarray(c.mT).mT

        x = dpnp.scipy.linalg.cho_solve((c, low), dpnp.array(b_np))
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, b_np))

    # on GPU, a real type with batch * nrhs > 16 and batch <= 32
    # uses a shared factor, the rest is folded into one solve
    @pytest.mark.parametrize(
        "b_dtype, c_dtype, order, b_shape",
        zip_params(
            get_float_complex_dtypes()[1:] + get_float_complex_dtypes()[:1],
            get_float_complex_dtypes(),
            ["C", "F"],
            [(2, 3, 4, 2), (2, 4, 8), (3, 4, 8), (32, 4, 1), (33, 4, 1)],
        ),
    )
    def test_2d_factor_batched_rhs(self, b_shape, order, c_dtype, b_dtype):
        # a 2-D factor is not broadcast to the RHS batch
        a_np = _make_hpd_np((4, 4), c_dtype)
        b_np = generate_random_numpy_array(b_shape, b_dtype)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np))
        c = dpnp.array(c, order=order)
        b_dp = dpnp.array(b_np)

        x = dpnp.scipy.linalg.cho_solve((c, low), b_dp)
        assert x.shape == b_np.shape
        assert_array_equal(b_dp, b_np)

        tol = 10 * numpy.finfo(c_dtype).resolution
        expected = numpy.linalg.solve(a_np, b_np)
        assert_allclose(x, expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("fold", [True, False])
    @pytest.mark.parametrize(
        "dtype, order, lower, c_shape",
        # lower twice as long as order gives every layout both triangles
        zip_params(
            get_float_complex_dtypes(),
            ["C", "F"],
            [True, True, False, False],
            [(4, 4), (1, 4, 4), (1, 1, 4, 4)],
        ),
    )
    def test_2d_factor_batched_rhs_path(
        self, monkeypatch, c_shape, fold, lower, order, dtype
    ):
        # the shared factor is chosen on GPU only: force each path
        calls = []
        monkeypatch.setattr(
            "dpnp.scipy.linalg._utils._fold_rhs_batch",
            lambda *args: calls.append(args) or fold,
        )
        a_np = _make_hpd_np(c_shape, dtype)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)

        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np), lower=lower)
        c = dpnp.array(c, order=order)

        x = dpnp.scipy.linalg.cho_solve((c, low), dpnp.array(b_np))
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, b_np))
        # a factor with size-1 batch dimensions is not broadcast either
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "xp, lower", zip_params([numpy, dpnp], [True, False])
    )
    def test_lower_array(self, lower, xp):
        # SciPy >= 1.18 returns `lower` tiled to the batch shape
        dtype = dpnp.default_float_type()
        a_np = _make_hpd_np((3, 4, 4), dtype)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)

        c, _ = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np), lower=lower)
        expected = numpy.linalg.solve(a_np, b_np)
        for low in [
            xp.asarray(lower),
            xp.full(3, lower),
            xp.full((3, 1), lower),
        ]:
            x = dpnp.scipy.linalg.cho_solve((c, low), dpnp.array(b_np))
            assert_dtype_allclose(x, expected)

    @pytest.mark.parametrize(
        "seq, lower", zip_params([list, tuple], [True, False])
    )
    def test_lower_sequence(self, lower, seq):
        # bool() of a non-empty sequence is True whatever its values
        dtype = dpnp.default_float_type()
        a_np = _make_hpd_np((3, 4, 4), dtype)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)

        c, _ = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np), lower=lower)
        expected = numpy.linalg.solve(a_np, b_np)
        for low in [seq([lower]), seq([lower] * 3), seq([seq([lower])] * 3)]:
            x = dpnp.scipy.linalg.cho_solve((c, low), dpnp.array(b_np))
            assert_dtype_allclose(x, expected)

    @pytest.mark.parametrize("low", [numpy.array([True, False]), [True, False]])
    def test_lower_array_errors(self, low):
        c, _ = dpnp.scipy.linalg.cho_factor(4 * dpnp.ones((2, 1, 1)))
        assert_raises_regex(
            ValueError,
            "must be equal",
            dpnp.scipy.linalg.cho_solve,
            (c, low),
            dpnp.ones(1),
        )

    @pytest.mark.parametrize("low", [[], numpy.array([])])
    def test_lower_empty(self, low):
        # SciPy raises for an empty `lower` and a non-empty batch of factors
        c, _ = dpnp.scipy.linalg.cho_factor(4 * dpnp.ones((2, 1, 1)))
        assert_raises_regex(
            ValueError,
            "must not be empty",
            dpnp.scipy.linalg.cho_solve,
            (c, low),
            dpnp.ones(1),
        )

    @pytest.mark.parametrize(
        "low",
        [
            "False",
            b"False",
            ["False"],
            "",
            [""],
            None,
            1j,
            numpy.array([1j]),
            dpnp.array([1j]),
        ],
    )
    def test_lower_invalid_type(self, low):
        # SciPy raises for a string; None and complex are not bool either
        c, _ = dpnp.scipy.linalg.cho_factor(4 * dpnp.eye(2))
        assert_raises_regex(
            ValueError,
            "must be a bool",
            dpnp.scipy.linalg.cho_solve,
            (c, low),
            dpnp.ones(2),
        )

    def test_overwrite_b_overlaps_factor(self):
        # SciPy overwrites `c` here, dpnp solves in a copy
        a_np = _make_hpd_np((3, 3), dpnp.default_float_type())
        c, low = dpnp.scipy.linalg.cho_factor(dpnp.array(a_np))
        c = dpnp.array(c, order="F")
        c_np = dpnp.asnumpy(c).copy()

        x = dpnp.scipy.linalg.cho_solve((c, low), c, overwrite_b=True)
        assert x is not c
        assert_array_equal(dpnp.asnumpy(c), c_np)
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, c_np))

        # partially overlapping view of the factor
        cv = c[:, :2]
        x = dpnp.scipy.linalg.cho_solve((c, low), cv, overwrite_b=True)
        assert_array_equal(dpnp.asnumpy(c), c_np)
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, c_np[:, :2]))

    def test_overwrite_b_overlaps_strided_factor(self):
        # a strided factor is copied before the solve: the overlap check
        # must use the original `c`
        base = dpnp.asarray(
            [[2.0, 0.0], [5.0, 7.0], [1.0, 2.0], [6.0, 8.0]], order="F"
        )
        c = base[::2, :]
        b = base[:2, 0]  # overlaps c[0, 0]
        c_np = dpnp.asnumpy(c).copy()
        b_np = dpnp.asnumpy(b).copy()

        x = dpnp.scipy.linalg.cho_solve((c, False), b, overwrite_b=True)
        assert x is not b
        assert_array_equal(dpnp.asnumpy(c), c_np)
        u_np = numpy.triu(c_np)
        a_np = u_np.T @ u_np
        assert_allclose(x, numpy.linalg.solve(a_np, b_np), rtol=1e-5)

    def test_lower_array_empty(self):
        # SciPy >= 1.18 tiles `lower` to a zero-size batch shape too
        c = dpnp.ones((0, 2, 2))
        low = numpy.tile(True, (0,))

        x = dpnp.scipy.linalg.cho_solve((c, low), dpnp.ones(2))
        assert x.shape == (0, 2)

    @pytest.mark.parametrize(
        "c_shape, b_shape, x_shape",
        [
            ((0, 0), (0,), (0,)),
            ((0, 0), (0, 2), (0, 2)),
            ((2, 2), (2, 0), (2, 0)),
            ((2, 0, 0), (0,), (2, 0)),
            # SciPy raises for a zero-size batch
            ((0, 2, 2), (2,), (0, 2)),
            ((2, 2), (0, 2, 1), (0, 2, 1)),
            ((2, 2, 2), (2, 2, 0), (2, 2, 0)),
        ],
    )
    def test_empty(self, c_shape, b_shape, x_shape):
        c = dpnp.ones(c_shape)
        b = dpnp.ones(b_shape)

        x = dpnp.scipy.linalg.cho_solve((c, False), b)
        assert x.shape == x_shape
        assert x.dtype == dpnp.default_float_type(sycl_queue=c.sycl_queue)

    @pytest.mark.parametrize("overwrite_b", [False, True])
    def test_usm_ndarray(self, overwrite_b):
        dtype = dpnp.default_float_type()
        a_np = _make_hpd_np((3, 3), dtype)
        b_np = generate_random_numpy_array((3, 2), dtype, order="F")

        c, low = dpnp.scipy.linalg.cho_factor(dpt.asarray(a_np))
        c, b = dpnp.get_usm_ndarray(c), dpt.asarray(b_np, order="F")

        x = dpnp.scipy.linalg.cho_solve((c, low), b, overwrite_b=overwrite_b)
        assert isinstance(x, dpnp.ndarray)
        assert_dtype_allclose(x, numpy.linalg.solve(a_np, b_np))
        assert numpy.array_equal(dpt.asnumpy(b), b_np) is not overwrite_b

    @pytest.mark.parametrize("bad", [numpy.inf, -numpy.inf, numpy.nan])
    def test_check_finite_raises(self, bad):
        c, low = dpnp.scipy.linalg.cho_factor(4 * dpnp.eye(2))
        b_dp = dpnp.array([1.0, bad])
        assert_raises(ValueError, dpnp.scipy.linalg.cho_solve, (c, low), b_dp)

        # unlike CuPy and like SciPy, the whole `c` is checked
        c[1, 0] = bad
        assert_raises(
            ValueError, dpnp.scipy.linalg.cho_solve, (c, low), dpnp.ones(2)
        )

    @pytest.mark.parametrize(
        "c_shape, b_shape, match",
        [
            ((3, 3), (2,), r"incompatible dimensions \(\(3, 3\) and \(2,\)\)"),
            ((), (1,), "not square"),
            ((3,), (3,), "not square"),
            ((3, 2), (3,), "not square"),
            # as SciPy, the shapes of a single system are reported
            ((2, 3, 3), (2, 3), r"\(\(3, 3\) and \(2, 3\)\)"),
            ((2, 3, 3), (2, 2, 1), r"\(\(3, 3\) and \(2, 1\)\)"),
            ((2, 4, 4), (2,), r"\(\(4, 4\) and \(2,\)\)"),
            ((4, 4), (2, 3, 1), r"\(\(4, 4\) and \(3, 1\)\)"),
            ((2, 4, 4), (3, 4, 1), "Shape mismatch"),
        ],
    )
    def test_shape_errors(self, c_shape, b_shape, match):
        c, b = dpnp.ones(c_shape), dpnp.ones(b_shape)
        assert_raises_regex(
            ValueError, match, dpnp.scipy.linalg.cho_solve, (c, False), b
        )

    def test_errors(self):
        assert_raises(
            TypeError,
            dpnp.scipy.linalg.cho_solve,
            (numpy.eye(2), False),
            dpnp.ones(2),
        )


class TestSolveTriangular:
    @pytest.mark.parametrize(
        "dtype, unit_diagonal, lower, trans",
        zip_params(
            get_all_dtypes(no_none=True),
            [True, False],
            [True, False],
            [0, 1, 2, "N", "T", "C"],
        )
        + [(dpnp.int64, False, True, "N")],
    )
    def test_solve_triangular(self, trans, lower, unit_diagonal, dtype):
        a_np = _make_tri_np((5, 5), dtype, lower)
        a = dpnp.array(a_np)

        for b_shape in [(5,), (5, 1), (5, 3)]:
            b_np = generate_random_numpy_array(b_shape, dtype)
            b = dpnp.array(b_np)

            x = dpnp.scipy.linalg.solve_triangular(
                a, b, trans=trans, lower=lower, unit_diagonal=unit_diagonal
            )
            expected = _solve_tri_np(a_np, b_np, trans, lower, unit_diagonal)
            assert_dtype_allclose(x, expected, check_only_type_kind=True)
            assert_array_equal(b, b_np)
        assert_array_equal(a, a_np)

    @pytest.mark.parametrize(
        "dtype, lower, trans, layout",
        zip_params(
            get_float_complex_dtypes(),
            [True, False],
            [0, 1, 2],
            ["C", "F", "strided", "negative"],
        )
        + [
            (get_complex_dtypes()[-1], False, 0, "strided"),
            (dpnp.complex64, False, 0, "strided"),
            (dpnp.complex64, True, 2, "F"),
        ],
    )
    def test_layout(self, layout, trans, lower, dtype):
        a_np = _make_tri_np((4, 4), dtype, lower)
        a = _with_layout(a_np, layout)

        for b_shape in [(4,), (4, 1), (4, 17)]:
            b_np = generate_random_numpy_array(b_shape, dtype)
            b = _with_layout(b_np, layout)

            x = dpnp.scipy.linalg.solve_triangular(
                a, b, trans=trans, lower=lower
            )
            assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, trans, lower))
            assert_array_equal(b, b_np)
        assert_array_equal(a, a_np)

    @pytest.mark.parametrize(
        "dtype, unit_diagonal, lower, n",
        zip_params(
            get_float_complex_dtypes(),
            [True, False],
            [True, False],
            [1, 32, 33, 64],
        ),
    )
    def test_sizes(self, n, lower, unit_diagonal, dtype):
        a_np = _make_tri_np((n, n), dtype, lower)
        b_np = generate_random_numpy_array((n, 3), dtype)
        a, b = dpnp.array(a_np), dpnp.array(b_np, order="F")

        for trans in [0, 1, 2]:
            x = dpnp.scipy.linalg.solve_triangular(
                a, b, trans=trans, lower=lower, unit_diagonal=unit_diagonal
            )
            expected = _solve_tri_np(a_np, b_np, trans, lower, unit_diagonal)
            assert_dtype_allclose(x, expected)

    @pytest.mark.parametrize(
        "dtype, order, diag",
        zip_params(
            get_float_complex_dtypes(), ["C", "F"], [0, numpy.inf, numpy.nan]
        ),
    )
    def test_unit_diagonal_not_read(self, diag, order, dtype):
        # a zero is not singular, and NaN is fine without check_finite
        a_np = _make_tri_np((4, 4), dtype, lower=True)
        numpy.fill_diagonal(a_np, diag)
        b_np = generate_random_numpy_array((4, 2), dtype)
        a = dpnp.array(a_np, order=order)

        for trans in [0, 1, 2]:
            x = dpnp.scipy.linalg.solve_triangular(
                a,
                dpnp.array(b_np),
                trans=trans,
                lower=True,
                unit_diagonal=True,
                check_finite=False,
            )
            expected = _solve_tri_np(a_np, b_np, trans, True, True)
            assert_dtype_allclose(x, expected)

    @pytest.mark.parametrize(
        "b_dtype, a_dtype, order, a_shape",
        zip_params(
            get_float_complex_dtypes()[1:] + get_float_complex_dtypes()[:1],
            get_float_complex_dtypes(),
            ["C", "F"],
            [(4, 4), (2, 4, 4)],
        ),
    )
    def test_mixed_dtypes(self, a_shape, order, a_dtype, b_dtype):
        # the conjugation for trans C is decided from the dtype of `a`
        a_np = _make_tri_np(a_shape, a_dtype, lower=False)
        b_np = generate_random_numpy_array(a_shape[:-1] + (2,), b_dtype)
        a = dpnp.array(a_np, order=order)

        for trans in [0, 1, 2]:
            x = dpnp.scipy.linalg.solve_triangular(
                a, dpnp.array(b_np), trans=trans
            )
            assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, trans))

    @pytest.mark.parametrize(
        "dtype, order, lower, a_shape, b_shape",
        [
            (*t[:3], *t[3])
            for t in zip_params(
                get_float_complex_dtypes(),
                ["C", "F"],
                [True, False],
                [
                    ((1, 4, 4), (4,)),
                    ((3, 4, 4), (4,)),
                    ((3, 4, 4), (4, 2)),
                    ((3, 4, 4), (3, 4, 2)),
                    ((3, 4, 4), (1, 4, 2)),
                    ((2, 1, 4, 4), (1, 3, 4, 2)),
                    ((2, 3, 4, 4), (2, 1, 4, 2)),
                    ((3, 4, 4), (1, 1, 4, 2)),
                    ((4, 4), (2, 4, 3)),
                    ((4, 4), (2, 3, 4, 1)),
                    ((1, 1, 4, 4), (2, 4, 3)),
                ],
            )
        ],
    )
    def test_batched(self, a_shape, b_shape, lower, order, dtype):
        a_np = _make_tri_np(a_shape, dtype, lower)
        b_np = generate_random_numpy_array(b_shape, dtype, order)
        a, b = dpnp.array(a_np, order=order), dpnp.array(b_np, order=order)

        for trans, unit_diagonal in itertools.product([0, 1, 2], [True, False]):
            x = dpnp.scipy.linalg.solve_triangular(
                a,
                b,
                trans=trans,
                lower=lower,
                unit_diagonal=unit_diagonal,
                overwrite_b=True,
            )
            expected = _solve_tri_np(a_np, b_np, trans, lower, unit_diagonal)
            assert x.shape == expected.shape
            assert_dtype_allclose(x, expected)
            # a batched `b` is always copied
            assert_array_equal(b, b_np)

    @pytest.mark.parametrize(
        "dtype, lower", zip_params(get_float_complex_dtypes(), [True, False])
    )
    def test_batched_column_major(self, lower, dtype):
        # each matrix F-contiguous: passed to oneMKL without a copy
        a_np = _make_tri_np((3, 4, 4), dtype, lower)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)
        a = dpnp.ascontiguousarray(dpnp.array(a_np).mT).mT

        for trans in [0, 1, 2]:
            x = dpnp.scipy.linalg.solve_triangular(
                a, dpnp.array(b_np), trans=trans, lower=lower
            )
            assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, trans, lower))

    def test_broadcast_a(self):
        dtype = dpnp.default_float_type()
        a_np = _make_tri_np((4, 4), dtype, lower=True)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)
        a = dpnp.broadcast_to(dpnp.array(a_np), (3, 4, 4))

        x = dpnp.scipy.linalg.solve_triangular(a, dpnp.array(b_np), lower=True)
        assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, lower=True))

    # on GPU, float64 with batch * nrhs > 16 and batch <= 32
    # uses a shared `a`, the rest is folded into one solve
    @pytest.mark.parametrize(
        "b_dtype, a_dtype, order, b_shape",
        zip_params(
            get_float_complex_dtypes()[1:] + get_float_complex_dtypes()[:1],
            get_float_complex_dtypes(),
            ["C", "F"],
            [(2, 3, 4, 2), (2, 4, 8), (3, 4, 8), (32, 4, 1), (33, 4, 1)],
        ),
    )
    def test_2d_a_batched_b(self, b_shape, order, a_dtype, b_dtype):
        # a 2-D `a` is not broadcast to the RHS batch
        a_np = _make_tri_np((4, 4), a_dtype, lower=False)
        b_np = generate_random_numpy_array(b_shape, b_dtype)
        a, b = dpnp.array(a_np, order=order), dpnp.array(b_np)

        for trans in [0, 1, 2]:
            x = dpnp.scipy.linalg.solve_triangular(a, b, trans=trans)
            assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, trans))
            assert_array_equal(b, b_np)

    @pytest.mark.parametrize("fold", [True, False])
    @pytest.mark.parametrize(
        "dtype, order, lower, a_shape",
        # lower twice as long as order gives every layout both triangles
        zip_params(
            get_float_complex_dtypes(),
            ["C", "F"],
            [True, True, False, False],
            [(4, 4), (1, 4, 4), (1, 1, 4, 4)],
        ),
    )
    def test_2d_a_batched_b_path(
        self, monkeypatch, a_shape, fold, lower, order, dtype
    ):
        # the shared `a` is chosen on GPU only: force each path
        calls = []
        monkeypatch.setattr(
            "dpnp.scipy.linalg._utils._fold_tri_rhs",
            lambda *args: calls.append(args) or fold,
        )
        a_np = _make_tri_np(a_shape, dtype, lower)
        b_np = generate_random_numpy_array((3, 4, 2), dtype)
        a, b = dpnp.array(a_np, order=order), dpnp.array(b_np)

        for trans in [0, 1, 2]:
            x = dpnp.scipy.linalg.solve_triangular(
                a, b, trans=trans, lower=lower
            )
            assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, trans, lower))
        # an `a` with size-1 batch dimensions is not broadcast either
        assert len(calls) == 3

    @pytest.mark.parametrize(
        "dtype, order, trans, b_shape",
        zip_params(
            get_float_complex_dtypes(), ["C", "F"], [0, 1, 2], [(4,), (4, 3)]
        ),
    )
    def test_overwrite_inplace(self, b_shape, trans, order, dtype):
        a_np = _make_tri_np((4, 4), dtype, lower=True)
        b_np = generate_random_numpy_array(b_shape, dtype)
        a, b = dpnp.array(a_np, order=order), dpnp.array(b_np, order="F")

        x = dpnp.scipy.linalg.solve_triangular(
            a, b, trans=trans, lower=True, overwrite_b=True
        )
        assert x is b
        assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, trans, True))

    @pytest.mark.parametrize("case", ["C-contig", "int", "strided"])
    def test_overwrite_copy(self, case):
        if case == "C-contig":
            b = dpnp.ones((3, 2), order="C")
        elif case == "int":
            b = dpnp.ones((3, 2), dtype=dpnp.int32, order="F")
        else:
            b = dpnp.ones((6, 2), order="F")[::2]
        b_orig = b.copy()

        x = dpnp.scipy.linalg.solve_triangular(
            4 * dpnp.eye(3), b, overwrite_b=True
        )
        assert x is not b
        assert_array_equal(b, b_orig)
        assert_allclose(x, b_orig / 4)

    def test_overwrite_read_only(self):
        b = dpnp.ones(2)
        b.flags["W"] = False

        x = dpnp.scipy.linalg.solve_triangular(
            4 * dpnp.eye(2), b, overwrite_b=True
        )
        assert x is not b
        assert_allclose(x, numpy.full(2, 0.25))

    def test_overwrite_b_overlaps_a(self):
        # SciPy overwrites `a` here, dpnp solves in a copy
        a_np = _make_tri_np((3, 3), dpnp.default_float_type(), lower=False)
        a = dpnp.array(a_np, order="F")

        x = dpnp.scipy.linalg.solve_triangular(a, a, overwrite_b=True)
        assert x is not a
        assert_array_equal(a, a_np)
        assert_dtype_allclose(x, _solve_tri_np(a_np, a_np))

        # partially overlapping view of `a`
        x = dpnp.scipy.linalg.solve_triangular(a, a[:, :2], overwrite_b=True)
        assert_array_equal(a, a_np)
        assert_dtype_allclose(x, _solve_tri_np(a_np, a_np[:, :2]))

    @pytest.mark.parametrize("overwrite_b", [False, True])
    def test_usm_ndarray(self, overwrite_b):
        dtype = dpnp.default_float_type()
        a_np = _make_tri_np((3, 3), dtype, lower=False)
        b_np = generate_random_numpy_array((3, 2), dtype, order="F")
        a, b = dpt.asarray(a_np), dpt.asarray(b_np, order="F")

        x = dpnp.scipy.linalg.solve_triangular(a, b, overwrite_b=overwrite_b)
        assert isinstance(x, dpnp.ndarray)
        assert_dtype_allclose(x, _solve_tri_np(a_np, b_np))
        assert numpy.array_equal(dpt.asnumpy(b), b_np) is not overwrite_b

        # a batch
        a_np = _make_tri_np((2, 3, 3), dtype, lower=False)
        x = dpnp.scipy.linalg.solve_triangular(dpt.asarray(a_np), b)
        assert isinstance(x, dpnp.ndarray)
        assert_dtype_allclose(x, _solve_tri_np(a_np, dpt.asnumpy(b)))

    @pytest.mark.parametrize("trans", [True, numpy.int64(2), numpy.uint8(0)])
    def test_trans_integer_types(self, trans):
        dtype = dpnp.default_float_type()
        a_np = _make_tri_np((3, 3), dtype, lower=False)
        b_np = generate_random_numpy_array((3,), dtype)

        x = dpnp.scipy.linalg.solve_triangular(
            dpnp.array(a_np), dpnp.array(b_np), trans=trans
        )
        assert_dtype_allclose(x, _solve_tri_np(a_np, b_np, int(trans)))

    # SciPy accepts some of them, solves the transposed system for others
    # or raises an error of its Fortran wrapper
    @pytest.mark.parametrize("trans", [3, -1, "X", "n", "", 1.0, None, [0]])
    def test_trans_invalid(self, trans):
        assert_raises_regex(
            ValueError,
            "`trans` must be 0, 1, 2",
            dpnp.scipy.linalg.solve_triangular,
            dpnp.eye(2),
            dpnp.ones(2),
            trans=trans,
        )

    @pytest.mark.parametrize("lower", [True, False])
    def test_lower_array(self, lower):
        dtype = dpnp.default_float_type()
        a_np = _make_tri_np((3, 3), dtype, lower)
        b_np = generate_random_numpy_array((3,), dtype)
        expected = _solve_tri_np(a_np, b_np, lower=lower)

        for low in [dpnp.array(lower), numpy.full(2, lower), [lower]]:
            x = dpnp.scipy.linalg.solve_triangular(
                dpnp.array(a_np), dpnp.array(b_np), lower=low
            )
            assert_dtype_allclose(x, expected)

    @pytest.mark.parametrize("low", ["False", None, [True, False], []])
    def test_lower_invalid(self, low):
        assert_raises(
            ValueError,
            dpnp.scipy.linalg.solve_triangular,
            dpnp.eye(2),
            dpnp.ones(2),
            lower=low,
        )

    @pytest.mark.parametrize(
        "dtype, check_finite, zero, idx",
        zip_params(
            get_float_complex_dtypes(), [True, False], [0.0, -0.0], [0, 2, 4]
        ),
    )
    def test_singular(self, idx, zero, check_finite, dtype):
        a_np = _make_tri_np((5, 5), dtype, lower=True)
        a_np[idx, idx] = zero
        b = dpnp.ones((5, 2), dtype=dtype, order="F")

        # as SciPy, the 0-based index is reported, before `b` is overwritten
        for order in ["C", "F"]:
            assert_raises_regex(
                dpnp.linalg.LinAlgError,
                f"singular matrix: resolution failed at diagonal {idx}$",
                dpnp.scipy.linalg.solve_triangular,
                dpnp.array(a_np, order=order),
                b,
                lower=True,
                overwrite_b=True,
                check_finite=check_finite,
            )
        assert_array_equal(b, numpy.ones((5, 2), dtype=dtype))

    def test_singular_batched(self):
        # as SciPy, the first singular matrix of the batch is reported
        a_np = _make_tri_np((2, 3, 4, 4), dpnp.default_float_type(), False)
        a_np[0, 2, 1, 1] = 0
        a_np[1, 0, 3, 3] = 0
        a = dpnp.array(a_np)

        for b in [dpnp.ones(4), dpnp.ones((2, 1, 4, 2))]:
            assert_raises_regex(
                dpnp.linalg.LinAlgError,
                "resolution failed at diagonal 1$",
                dpnp.scipy.linalg.solve_triangular,
                a,
                b,
            )

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_nan_diagonal_not_singular(self, dtype):
        a = dpnp.eye(3, dtype=dtype)
        a[1, 1] = dpnp.nan

        x = dpnp.scipy.linalg.solve_triangular(
            a, dpnp.ones(3, dtype=dtype), check_finite=False
        )
        assert dpnp.isnan(x[1]) and x[2] == 1

    @pytest.mark.parametrize(
        "dtype, a_shape, b_shape, x_shape",
        [
            (*t[:1], *t[1])
            for t in zip_params(
                [dpnp.int32, dpnp.float32],
                [
                    ((0, 0), (0,), (0,)),
                    ((0, 0), (0, 2), (0, 2)),
                    ((2, 2), (2, 0), (2, 0)),
                    ((2, 0, 0), (0,), (2, 0)),
                    ((2, 0, 0), (2, 0, 3), (2, 0, 3)),
                    ((2, 2, 2), (2, 2, 0), (2, 2, 0)),
                    # SciPy raises for a zero-size batch
                    ((0, 2, 2), (2,), (0, 2)),
                    ((2, 2), (0, 2, 1), (0, 2, 1)),
                    ((1, 2, 2), (0, 2, 1), (0, 2, 1)),
                ],
            )
        ],
    )
    def test_empty(self, a_shape, b_shape, x_shape, dtype):
        # as SciPy, a singular `a` is not reported for an empty solution
        a = dpnp.zeros(a_shape, dtype=dtype)
        b = dpnp.ones(b_shape, dtype=dtype)

        x = dpnp.scipy.linalg.solve_triangular(a, b)
        assert x.shape == x_shape
        if dtype == dpnp.int32:
            assert x.dtype == dpnp.default_float_type(sycl_queue=a.sycl_queue)
        else:
            assert x.dtype == dtype

    @pytest.mark.parametrize(
        "a_shape, where, bad",
        zip_params(
            [(3, 3), (2, 3, 3)],
            ["used", "unused", "diag", "b"],
            [numpy.inf, -numpy.inf, numpy.nan],
        ),
    )
    def test_check_finite(self, bad, where, a_shape):
        a = dpnp.eye(3) + dpnp.zeros(a_shape)
        b = dpnp.ones(3)
        if where == "b":
            b[1] = bad
        else:
            ij = {"used": (0, 2), "unused": (2, 0), "diag": (1, 1)}[where]
            a[(...,) + ij] = bad

        # as SciPy, the whole `a` is checked
        assert_raises_regex(
            ValueError,
            "array must not contain infs or NaNs",
            dpnp.scipy.linalg.solve_triangular,
            a,
            b,
        )
        if where == "unused":
            x = dpnp.scipy.linalg.solve_triangular(a, b, check_finite=False)
            assert_array_equal(x, numpy.ones(a_shape[:-1]))

    def test_check_finite_empty_b(self):
        a = dpnp.full((2, 2), dpnp.nan)
        assert_raises(
            ValueError, dpnp.scipy.linalg.solve_triangular, a, dpnp.ones((2, 0))
        )

    @pytest.mark.parametrize(
        "a_shape, b_shape, match",
        [
            ((3, 3), (2,), r"shapes of a \(3, 3\) and b \(2,\) are incompat"),
            ((3, 3), (2, 2), r"a \(3, 3\) and b \(2, 2\)"),
            ((), (1,), "expected square matrix"),
            ((3,), (3,), "expected square matrix"),
            ((3, 2), (3,), "expected square matrix"),
            ((2, 3, 4), (3,), "expected square matrix"),
            # SciPy raises IndexError
            ((3, 3), (), "at least one dimension"),
            # as SciPy, the shapes of a single system are reported
            ((2, 3, 3), (2, 3), r"a \(3, 3\) and b \(2, 3\)"),
            ((2, 3, 3), (2, 2, 1), r"a \(3, 3\) and b \(2, 1\)"),
            ((2, 4, 4), (2,), r"a \(4, 4\) and b \(2,\)"),
            ((4, 4), (2, 3, 1), r"a \(4, 4\) and b \(3, 1\)"),
            ((2, 4, 4), (3, 4, 1), "Shape mismatch"),
        ],
    )
    def test_shape_errors(self, a_shape, b_shape, match):
        a, b = dpnp.ones(a_shape), dpnp.ones(b_shape)
        assert_raises_regex(
            ValueError, match, dpnp.scipy.linalg.solve_triangular, a, b
        )

    def test_errors(self):
        a, b = dpnp.eye(2), dpnp.ones(2)
        assert_raises(
            TypeError, dpnp.scipy.linalg.solve_triangular, numpy.eye(2), b
        )
        assert_raises(
            TypeError, dpnp.scipy.linalg.solve_triangular, a, numpy.ones(2)
        )


class TestCholesky:
    @pytest.mark.parametrize(
        "dtype, array",
        zip_params(
            get_all_dtypes(no_bool=True),
            [
                [[1, 2], [2, 5]],
                [[[5, 2], [2, 6]], [[7, 3], [3, 8]], [[3, 1], [1, 4]]],
                [
                    [[[5, 2], [2, 5]], [[6, 3], [3, 6]]],
                    [[[7, 2], [2, 7]], [[8, 3], [3, 8]]],
                ],
            ],
        ),
    )
    def test_cholesky(self, array, dtype):
        a = numpy.array(array, dtype=dtype)
        ia = dpnp.array(a)
        result = dpnp.linalg.cholesky(ia)
        expected = numpy.linalg.cholesky(a)
        assert_dtype_allclose(result, expected)

    _upper_arrays = [
        [[1, 2], [2, 5]],
        [[[5, 2], [2, 6]], [[7, 3], [3, 8]], [[3, 1], [1, 4]]],
        [
            [[[5, 2], [2, 5]], [[6, 3], [3, 6]]],
            [[[7, 2], [2, 7]], [[8, 3], [3, 8]]],
        ],
    ]

    @pytest.mark.parametrize(
        "dtype, array",
        zip_params(get_all_dtypes(no_bool=True), _upper_arrays)
        + [
            (dpnp.float32, _upper_arrays[1]),
            (get_float_dtypes()[-1], _upper_arrays[1]),
            (dpnp.complex64, _upper_arrays[1]),
        ],
    )
    def test_cholesky_upper(self, array, dtype):
        ia = dpnp.array(array, dtype=dtype)
        result = dpnp.linalg.cholesky(ia, upper=True)

        if ia.ndim > 2:
            n = ia.shape[-1]
            ia_reshaped = ia.reshape(-1, n, n)
            res_reshaped = result.reshape(-1, n, n)
            batch_size = ia_reshaped.shape[0]
            for idx in range(batch_size):
                # Reconstruct the matrix using the Cholesky decomposition result
                if dpnp.issubdtype(dtype, dpnp.complexfloating):
                    reconstructed = (
                        res_reshaped[idx].T.conj() @ res_reshaped[idx]
                    )
                else:
                    reconstructed = res_reshaped[idx].T @ res_reshaped[idx]
                assert dpnp.allclose(reconstructed, ia_reshaped[idx])
        else:
            # Reconstruct the matrix using the Cholesky decomposition result
            if dpnp.issubdtype(dtype, dpnp.complexfloating):
                reconstructed = result.T.conj() @ result
            else:
                reconstructed = result.T @ result
            assert dpnp.allclose(reconstructed, ia)

    # upper parameter support will be added in numpy 2.0 version
    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize(
        "dtype, array",
        zip_params(
            get_all_dtypes(no_bool=True),
            [
                [[1, 2], [2, 5]],
                [[[5, 2], [2, 6]], [[7, 3], [3, 8]], [[3, 1], [1, 4]]],
                [
                    [[[5, 2], [2, 5]], [[6, 3], [3, 6]]],
                    [[[7, 2], [2, 7]], [[8, 3], [3, 8]]],
                ],
            ],
        ),
    )
    def test_cholesky_upper_numpy(self, array, dtype):
        a = numpy.array(array, dtype=dtype)
        ia = dpnp.array(a)
        result = dpnp.linalg.cholesky(ia, upper=True)
        expected = numpy.linalg.cholesky(a, upper=True)
        assert_dtype_allclose(result, expected)

    def test_cholesky_strides(self):
        a_np = numpy.array(
            [
                [5, 2, 0, 0, 1],
                [2, 6, 0, 0, 2],
                [0, 0, 7, 0, 0],
                [0, 0, 0, 4, 0],
                [1, 2, 0, 0, 5],
            ]
        )

        a_dp = dpnp.array(a_np)

        # positive strides
        expected = numpy.linalg.cholesky(a_np[::2, ::2])
        result = dpnp.linalg.cholesky(a_dp[::2, ::2])
        assert_allclose(result, expected)

        # negative strides
        expected = numpy.linalg.cholesky(a_np[::-2, ::-2])
        result = dpnp.linalg.cholesky(a_dp[::-2, ::-2])
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "shape",
        [(0, 0), (3, 0, 0), (0, 2, 2)],
        ids=["(0, 0)", "(3, 0, 0)", "(0, 2, 2)"],
    )
    def test_cholesky_empty(self, shape):
        a = numpy.empty(shape)
        ia = dpnp.array(a)
        result = dpnp.linalg.cholesky(ia)
        expected = numpy.linalg.cholesky(a)
        assert_array_equal(result, expected)

    def test_cholesky_errors(self):
        a_dp = dpnp.array([[1, 2], [2, 5]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.cholesky, a_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(
            dpnp.linalg.LinAlgError, dpnp.linalg.cholesky, a_dp_ndim_1
        )

        # a is not square
        a_dp = dpnp.ones((2, 3))
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.cholesky, a_dp)


class TestCond:
    _norms = [None, -dpnp.inf, -2, -1, 1, 2, dpnp.inf, "fro", "nuc"]

    @pytest.mark.parametrize(
        "p, shape", zip_params(_norms, [(0, 4, 4), (4, 0, 3, 3)])
    )
    def test_empty(self, shape, p):
        a = numpy.empty(shape)
        ia = dpnp.array(a)

        result = dpnp.linalg.cond(ia, p=p)
        expected = numpy.linalg.cond(a, p=p)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.3.3")
    @pytest.mark.parametrize(
        "p, shape, dtype",
        zip_params(
            _norms,
            [(4, 4), (2, 4, 3, 3)],
            get_all_dtypes(no_none=True, no_bool=True),
        )
        + [
            (-2, (2, 4, 3, 3), get_complex_dtypes()[-1]),
            (-2, (2, 4, 3, 3), dpnp.complex64),
            (-2, (2, 4, 3, 3), dpnp.float32),
            (-2, (4, 4), dpnp.complex64),
        ],
    )
    def test_basic(self, dtype, shape, p):
        a = generate_random_numpy_array(shape, dtype)
        ia = dpnp.array(a)

        result = dpnp.linalg.cond(ia, p=p)
        expected = numpy.linalg.cond(a, p=p)
        assert_dtype_allclose(result, expected, factor=16)

    @pytest.mark.parametrize("p", _norms)
    def test_bool(self, p):
        a = numpy.array([[True, True], [True, False]])
        ia = dpnp.array(a)

        result = dpnp.linalg.cond(ia, p=p)
        expected = numpy.linalg.cond(a, p=p)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("p", _norms)
    def test_nan_to_inf(self, p):
        a = numpy.zeros((2, 2))
        ia = dpnp.array(a)

        # NumPy does not raise LinAlgError on singular matrices.
        # It returns `inf`, `0`, or large/small finite values
        # depending on the norm and the matrix content.
        # DPNP raises LinAlgError for 1, -1, inf, -inf, 'fro', and 'nuc'
        # due to use of gesv in the 2D case.
        # For [None, 2, -2], DPNP does not raise.
        if p in [None, 2, -2]:
            result = dpnp.linalg.cond(ia, p=p)
            expected = numpy.linalg.cond(a, p=p)
            assert_dtype_allclose(result, expected)
        else:
            assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.cond, ia, p=p)

    @pytest.mark.parametrize(
        "stride, p",
        zip_params(
            [(-2, -3, 2, -2), (-2, 4, -4, -4), (2, 3, 4, 4), (-1, 3, 3, -3)],
            _norms,
        ),
    )
    def test_strided(self, p, stride):
        A = generate_random_numpy_array(
            (6, 8, 10, 10), seed_value=70, low=0, high=1
        )
        iA = dpnp.array(A)
        slices = tuple(slice(None, None, stride[i]) for i in range(A.ndim))
        a, ia = A[slices], iA[slices]

        result = dpnp.linalg.cond(ia, p=p)
        expected = numpy.linalg.cond(a, p=p)
        assert_dtype_allclose(result, expected, factor=24)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_error(self, xp):
        # cond is not defined on empty arrays
        a = xp.empty((2, 0))
        with pytest.raises(ValueError):
            xp.linalg.cond(a, p=1)


class TestDet:
    @pytest.mark.parametrize(
        "dtype, array",
        zip_params(
            get_all_dtypes(no_bool=True),
            [
                [[1, 2], [3, 4]],
                [[[1, 2], [3, 4]], [[1, 2], [2, 1]], [[1, 3], [3, 1]]],
                [
                    [[[1, 2], [3, 4]], [[1, 2], [2, 1]]],
                    [[[1, 3], [3, 1]], [[0, 1], [1, 3]]],
                ],
            ],
        ),
    )
    def test_det(self, array, dtype):
        a = numpy.array(array, dtype=dtype)
        ia = dpnp.array(a)
        result = dpnp.linalg.det(ia)
        expected = numpy.linalg.det(a)
        assert_allclose(result, expected)

    def test_det_strides(self):
        a_np = numpy.array(
            [
                [2, 3, 1, 4, 5],
                [5, 6, 7, 8, 9],
                [9, 7, 7, 2, 3],
                [1, 4, 5, 1, 8],
                [8, 9, 8, 5, 3],
            ]
        )

        a_dp = dpnp.array(a_np)

        # positive strides
        expected = numpy.linalg.det(a_np[::2, ::2])
        result = dpnp.linalg.det(a_dp[::2, ::2])
        assert_allclose(result, expected, rtol=1e-5)

        # negative strides
        expected = numpy.linalg.det(a_np[::-2, ::-2])
        result = dpnp.linalg.det(a_dp[::-2, ::-2])
        assert_allclose(result, expected)

    def test_det_empty(self):
        a = numpy.empty((0, 0, 2, 2), dtype=numpy.float32)
        ia = dpnp.array(a)

        expected = numpy.linalg.det(a)
        result = dpnp.linalg.det(ia)
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "matrix",
        [
            [[1, 2], [2, 4]],
            [[0, 0], [0, 0]],
            [[1, 1], [1, 1]],
            [[2, 4], [1, 2]],
            [[1, 2], [0, 0]],
            [[1, 0], [2, 0]],
        ],
        ids=[
            "Linearly dependent rows",
            "Zero matrix",
            "Identical rows",
            "Linearly dependent columns",
            "Zero row",
            "Zero column",
        ],
    )
    def test_det_singular_matrix(self, matrix):
        a_np = numpy.array(matrix, dtype="float32")
        a_dp = dpnp.array(a_np)

        expected = numpy.linalg.det(a_np)
        result = dpnp.linalg.det(a_dp)

        assert_allclose(result, expected)

    def test_det_singular_matrix_3D(self):
        a_np = numpy.array(
            [[[1, 2], [3, 4]], [[1, 2], [1, 2]], [[1, 3], [3, 1]]]
        )
        a_dp = dpnp.array(a_np)

        expected = numpy.linalg.det(a_np)
        result = dpnp.linalg.det(a_dp)

        assert_allclose(result, expected)

    def test_det_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 5]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.det, a_np)


class TestEigenvalue:
    # Eigenvalue decomposition of a matrix or a batch of matrices
    # by checking if the eigen equation A*v=w*v holds for given eigenvalues(w)
    # and eigenvectors(v).
    def assert_eigen_decomposition(self, a, w, v, rtol=1e-5, atol=1e-5):
        a_ndim = a.ndim
        if a_ndim == 2:
            assert_allclose(a @ v, v @ dpnp.diag(w), rtol=rtol, atol=atol)
        else:  # a_ndim > 2
            if a_ndim > 3:
                a = a.reshape(-1, *a.shape[-2:])
                w = w.reshape(-1, w.shape[-1])
                v = v.reshape(-1, *v.shape[-2:])
            for i in range(a.shape[0]):
                assert_allclose(
                    a[i].dot(v[i]), w[i] * v[i], rtol=rtol, atol=atol
                )

    @pytest.mark.parametrize(
        "order, dtype, shape, func",
        zip_params(
            ["C", "F"],
            ALL_DTYPES_NO_BOOL,
            [(2, 2), (2, 3, 3), (2, 2, 3, 3)],
            ["eig", "eigvals", "eigh", "eigvalsh"],
        )
        + [
            ("C", dpnp.complex64, (2, 2, 3, 3), "eigh"),
            ("C", dpnp.int32, (2, 2, 3, 3), "eig"),
            ("F", get_complex_dtypes()[-1], (2, 2), "eigvalsh"),
            ("F", get_complex_dtypes()[-1], (2, 2, 3, 3), "eigh"),
        ],
    )
    def test_eigenvalues(self, func, shape, dtype, order):
        # Set a `hermitian` flag for generate_random_numpy_array() to
        # get a symmetric array for eigh() and eigvalsh() or
        # non-symmetric for eig() and eigvals()
        is_hermitian = func in ("eigh, eigvalsh")
        a = generate_random_numpy_array(
            shape, dtype, order, hermitian=is_hermitian, low=-4, high=4
        )
        a_dp = dpnp.array(a)

        # NumPy with OneMKL and with rocSOLVER sorts in ascending order,
        # so w's should be directly comparable.
        # However, both OneMKL and rocSOLVER pick a different convention for
        # constructing eigenvectors, so v's are not directly comparable and
        # we verify them through the eigen equation A*v=w*v.
        if func in ("eig", "eigh"):
            w, _ = getattr(numpy.linalg, func)(a)
            result = getattr(dpnp.linalg, func)(a_dp)
            w_dp, v_dp = result.eigenvalues, result.eigenvectors

            self.assert_eigen_decomposition(a_dp, w_dp, v_dp)

        else:  # eighvals or eigvalsh
            w = getattr(numpy.linalg, func)(a)
            w_dp = getattr(dpnp.linalg, func)(a_dp)

        assert_dtype_allclose(w_dp, w, factor=24)

    # eigh() and eigvalsh() are tested in cupy tests
    @pytest.mark.parametrize(
        "dtype, shape, func",
        zip_params(
            ALL_DTYPES_NO_BOOL,
            [(0, 0), (2, 0, 0), (0, 3, 3)],
            ["eig", "eigvals"],
        ),
    )
    def test_eigenvalue_empty(self, func, shape, dtype):
        a_np = numpy.empty(shape, dtype=dtype)
        a_dp = dpnp.array(a_np)

        if func == "eig":
            w, v = getattr(numpy.linalg, func)(a_np)
            result = getattr(dpnp.linalg, func)(a_dp)
            w_dp, v_dp = result.eigenvalues, result.eigenvectors

            assert_dtype_allclose(v_dp, v)

        else:  # eigvals
            w = getattr(numpy.linalg, func)(a_np)
            w_dp = getattr(dpnp.linalg, func)(a_dp)

        assert_dtype_allclose(w_dp, w)

    @pytest.mark.parametrize("func", ["eig", "eigvals", "eigh", "eigvalsh"])
    def test_eigenvalue_errors(self, func):
        a_dp = dpnp.array([[1, 3], [3, 2]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        dpnp_func = getattr(dpnp.linalg, func)
        assert_raises(TypeError, dpnp_func, a_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(dpnp.linalg.LinAlgError, dpnp_func, a_dp_ndim_1)

        # a is not square
        a_dp_not_scquare = dpnp.ones((2, 3))
        assert_raises(dpnp.linalg.LinAlgError, dpnp_func, a_dp_not_scquare)

        # invalid UPLO
        if func in ("eigh", "eigvalsh"):
            assert_raises(ValueError, dpnp_func, a_dp, UPLO="N")


class TestEinsum:
    def test_trivial_cases(self):
        a = dpnp.arange(25).reshape(5, 5)
        b = dpnp.arange(5)
        a_np = a.asnumpy()
        b_np = b.asnumpy()

        # one input, no optimization is needed
        result = dpnp.einsum("i", b, optimize="greedy")
        expected = numpy.einsum("i", b_np, optimize="greedy")
        assert_dtype_allclose(result, expected)

        # two inputs, no optimization is needed
        result = dpnp.einsum("ij,jk", a, a, optimize="greedy")
        expected = numpy.einsum("ij,jk", a_np, a_np, optimize="greedy")
        assert_dtype_allclose(result, expected)

        # no optimization in optimal mode
        result = dpnp.einsum("ij,jk", a, a, optimize=["optimal", 1])
        expected = numpy.einsum("ij,jk", a_np, a_np, optimize=["optimal", 1])
        assert_dtype_allclose(result, expected)

        # naive cost equal or smaller than optimized cost
        result = dpnp.einsum("i,i,i", b, b, b, optimize="greedy")
        expected = numpy.einsum("i,i,i", b_np, b_np, b_np, optimize="greedy")
        assert_dtype_allclose(result, expected)

    def test_sliced_operand_view_path(self):
        # a single-operand einsum with no summed index returns a view of the
        # operand; the view must respect the USM offset of a sliced operand
        a = numpy.arange(24.0, dtype=numpy.float32).reshape(2, 3, 4)
        ia = dpnp.array(a)

        for subscripts in ["abc->abc", "abc->cab"]:
            result = dpnp.einsum(subscripts, ia[:, 1:, :])
            expected = numpy.einsum(subscripts, a[:, 1:, :])
            assert_dtype_allclose(result, expected)

    def test_out(self):
        a = dpnp.ones((5, 5))
        out = dpnp.empty((5,))
        result = dpnp.einsum("ii->i", a, out=out)
        assert result is out
        expected = numpy.einsum("ii->i", a.asnumpy())
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.4.5")
    def test_out_0d(self):
        a = numpy.ones(7, dtype=int)
        out = numpy.array(0, dtype=a.dtype)
        ia, iout = dpnp.array(a), dpnp.array(out)

        result = dpnp.einsum("i,i->", ia, ia, out=iout, optimize="optimal")
        expected = numpy.einsum("i,i->", a, a, out=out, optimize="optimal")
        assert_dtype_allclose(result, expected)
        assert result is iout

    def test_error1(self):
        a = dpnp.ones((5, 5))
        out = dpnp.empty((5,), sycl_queue=dpctl.SyclQueue())
        # inconsistent sycl_queue
        assert_raises(ExecutionPlacementError, dpnp.einsum, "ii->i", a, out=out)

        # unknown value for optimize keyword
        assert_raises(TypeError, dpnp.einsum, "ii->i", a, optimize="blah")

        # repeated scripts in output
        assert_raises(ValueError, dpnp.einsum, "ij,jk->ii", a, a)

        a = dpnp.ones((5, 4))
        # different size for same label 5 != 4
        assert_raises(ValueError, dpnp.einsum, "ii", a)

        a = dpnp.arange(25).reshape(5, 5)
        # subscript is not within the valid range [0, 52)
        assert_raises(ValueError, dpnp.einsum, a, [53, 53])

    @pytest.mark.parametrize("do_opt", [True, False])
    @pytest.mark.parametrize("xp", [numpy, dpnp])
    def test_error2(self, do_opt, xp):
        a = xp.asarray(0)
        b = xp.asarray([0])
        c = xp.asarray([0, 0])
        d = xp.asarray([[0, 0], [0, 0]])

        # Need enough arguments
        assert_raises(ValueError, xp.einsum, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "", optimize=do_opt)

        # subscripts must be a string
        assert_raises(TypeError, xp.einsum, a, 0, optimize=do_opt)

        # this call returns a segfault
        assert_raises(TypeError, xp.einsum, *(None,) * 63, optimize=do_opt)

        # number of operands must match count in subscripts string
        assert_raises(ValueError, xp.einsum, "", a, 0, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, ",", 0, b, b, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, ",", b, optimize=do_opt)

        # can't have more subscripts than dimensions in the operand
        assert_raises(ValueError, xp.einsum, "i", a, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "ij", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "...i", a, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "i...j", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "i...", a, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "ij...", c, optimize=do_opt)

        # invalid ellipsis
        assert_raises(ValueError, xp.einsum, "i..", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, ".i...", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "j->..j", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "j->.j...", c, optimize=do_opt)

        # invalid subscript character
        assert_raises(ValueError, xp.einsum, "i%...", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "...j$", c, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "i->&", c, optimize=do_opt)

        # output subscripts must appear in input
        assert_raises(ValueError, xp.einsum, "i->ij", c, optimize=do_opt)

        # output subscripts may only be specified once
        assert_raises(ValueError, xp.einsum, "ij->jij", d, optimize=do_opt)

        # dimensions must match when being collapsed
        a = xp.arange(6).reshape(2, 3)
        assert_raises(ValueError, xp.einsum, "ii", a, optimize=do_opt)
        assert_raises(ValueError, xp.einsum, "ii->i", a, optimize=do_opt)

        with assert_raises_regex(ValueError, "'b'"):
            # 'c' erroneously appeared in the error message
            a = xp.ones((3, 3, 4, 5, 6))
            b = xp.ones((3, 4, 5))
            xp.einsum("aabcb,abc", a, b)

    @pytest.mark.parametrize("do_opt", [True, False])
    @pytest.mark.parametrize("xp", [numpy, dpnp])
    def test_specific_errors(self, do_opt, xp):
        a = xp.asarray(0)
        # out parameter must be an array
        assert_raises(TypeError, xp.einsum, "", a, out="test", optimize=do_opt)

        # order parameter must be a valid order
        assert_raises(ValueError, xp.einsum, "", a, order="W", optimize=do_opt)

        # other keyword arguments are rejected
        assert_raises(TypeError, xp.einsum, "", a, bad_arg=0, optimize=do_opt)

        # broadcasting to new dimensions must be enabled explicitly
        a = xp.arange(6).reshape(2, 3)
        b = xp.asarray([[0, 1], [0, 1]])
        assert_raises(ValueError, xp.einsum, "i", a, optimize=do_opt)
        out = xp.arange(4).reshape(2, 2)
        assert_raises(
            ValueError, xp.einsum, "i->i", b, out=out, optimize=do_opt
        )

        # Check order kwarg, asanyarray allows 1d to pass through
        a = xp.arange(6).reshape(-1, 1)
        assert_raises(
            ValueError, xp.einsum, "i->i", a, optimize=do_opt, order="d"
        )

    def check_einsum_sums(self, dtype, do_opt=False):
        dtype = numpy.dtype(dtype)
        # Check various sums.  Does many sizes to exercise unrolled loops.

        # sum(a, axis=-1)
        for n in range(1, 17):
            a = numpy.arange(n, dtype=dtype)
            a_dp = dpnp.array(a)
            expected = numpy.einsum("i->", a, optimize=do_opt)
            assert_dtype_allclose(
                dpnp.einsum("i->", a_dp, optimize=do_opt), expected
            )
            assert_dtype_allclose(
                dpnp.einsum(a_dp, [0], [], optimize=do_opt), expected
            )

        for n in range(1, 17):
            a = numpy.arange(2 * 3 * n, dtype=dtype).reshape(2, 3, n)
            a_dp = dpnp.array(a)
            expected = numpy.einsum("...i->...", a, optimize=do_opt)
            result = dpnp.einsum("...i->...", a_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [Ellipsis, 0], [Ellipsis], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

        # sum(a, axis=0)
        for n in range(1, 17):
            a = numpy.arange(2 * n, dtype=dtype).reshape(2, n)
            a_dp = dpnp.array(a)
            expected = numpy.einsum("i...->...", a, optimize=do_opt)
            result = dpnp.einsum("i...->...", a_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [0, Ellipsis], [Ellipsis], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

        for n in range(1, 17):
            a = numpy.arange(2 * 3 * n, dtype=dtype).reshape(2, 3, n)
            a_dp = dpnp.array(a)
            expected = numpy.einsum("i...->...", a, optimize=do_opt)
            result = dpnp.einsum("i...->...", a_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [0, Ellipsis], [Ellipsis], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

        # trace(a)
        for n in range(1, 17):
            a = numpy.arange(n * n, dtype=dtype).reshape(n, n)
            a_dp = dpnp.array(a)
            expected = numpy.einsum("ii", a, optimize=do_opt)
            result = dpnp.einsum("ii", a_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(a_dp, [0, 0], optimize=do_opt)
            assert_dtype_allclose(result, expected)

            # should accept dpnp array in subscript list
            dp_array = dpnp.asarray([0, 0])
            assert_dtype_allclose(
                dpnp.einsum(a_dp, dp_array, optimize=do_opt), expected
            )
            assert_dtype_allclose(
                dpnp.einsum(a_dp, list(dp_array), optimize=do_opt), expected
            )

        # multiply(a, b)
        for n in range(1, 17):
            a = numpy.arange(3 * n, dtype=dtype).reshape(3, n)
            b = numpy.arange(2 * 3 * n, dtype=dtype).reshape(2, 3, n)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("..., ...", a, b, optimize=do_opt)
            result = dpnp.einsum("..., ...", a_dp, b_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [Ellipsis], b_dp, [Ellipsis], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

        # inner(a,b)
        for n in range(1, 17):
            a = numpy.arange(2 * 3 * n, dtype=dtype).reshape(2, 3, n)
            b = numpy.arange(n, dtype=dtype)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("...i, ...i", a, b, optimize=do_opt)
            result = dpnp.einsum("...i, ...i", a_dp, b_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [Ellipsis, 0], b_dp, [Ellipsis, 0], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

        for n in range(1, 11):
            a = numpy.arange(n * 3 * 2, dtype=dtype).reshape(n, 3, 2)
            b = numpy.arange(n, dtype=dtype)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("i..., i...", a, b, optimize=do_opt)
            result = dpnp.einsum("i..., i...", a_dp, b_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [0, Ellipsis], b_dp, [0, Ellipsis], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

        # outer(a,b)
        for n in range(1, 17):
            a = numpy.arange(3, dtype=dtype) + 1
            b = numpy.arange(n, dtype=dtype) + 1
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("i,j", a, b, optimize=do_opt)
            assert_dtype_allclose(
                dpnp.einsum("i,j", a_dp, b_dp, optimize=do_opt), expected
            )
            assert_dtype_allclose(
                dpnp.einsum(a_dp, [0], b_dp, [1], optimize=do_opt), expected
            )

        # Suppress the complex warnings for the 'as f8' tests
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", numpy.exceptions.ComplexWarning)

            # matvec(a,b) / a.dot(b) where a is matrix, b is vector
            for n in range(1, 17):
                a = numpy.arange(4 * n, dtype=dtype).reshape(4, n)
                b = numpy.arange(n, dtype=dtype)
                a_dp = dpnp.array(a)
                b_dp = dpnp.array(b)
                expected = numpy.einsum("ij, j", a, b, optimize=do_opt)
                result = dpnp.einsum("ij, j", a_dp, b_dp, optimize=do_opt)
                assert_dtype_allclose(result, expected)

                result = dpnp.einsum(a_dp, [0, 1], b_dp, [1], optimize=do_opt)
                assert_dtype_allclose(result, expected)

                c = dpnp.arange(4, dtype=a_dp.dtype)
                args = ["ij, j", a_dp, b_dp]
                result = dpnp.einsum(
                    *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
                )
                assert result is c
                assert_dtype_allclose(result, expected)

                c[...] = 0
                args = [a_dp, [0, 1], b_dp, [1]]
                result = dpnp.einsum(
                    *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
                )
                assert result is c
                assert_dtype_allclose(result, expected)

            for n in range(1, 17):
                a = numpy.arange(4 * n, dtype=dtype).reshape(4, n)
                b = numpy.arange(n, dtype=dtype)
                a_dp = dpnp.array(a)
                b_dp = dpnp.array(b)
                expected = numpy.einsum(
                    "ji,j", a.transpose(), b.transpose(), optimize=do_opt
                )
                result = dpnp.einsum(
                    "ji,j", a_dp.transpose(), b_dp.transpose(), optimize=do_opt
                )
                assert_dtype_allclose(result, expected)

                result = dpnp.einsum(
                    a_dp.transpose(),
                    [1, 0],
                    b_dp.transpose(),
                    [1],
                    optimize=do_opt,
                )
                assert_dtype_allclose(result, expected)

                c = dpnp.arange(4, dtype=a_dp.dtype)
                args = ["ji,j", a_dp.transpose(), b_dp.transpose()]
                result = dpnp.einsum(
                    *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
                )
                assert result is c
                assert_dtype_allclose(result, expected)

                c[...] = 0
                args = [a_dp.transpose(), [1, 0], b_dp.transpose(), [1]]
                result = dpnp.einsum(
                    *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
                )
                assert result is c
                assert_dtype_allclose(result, expected)

            # matmat(a,b) / a.dot(b) where a is matrix, b is matrix
            for n in range(1, 17):
                a = numpy.arange(4 * n, dtype=dtype).reshape(4, n)
                b = numpy.arange(n * 6, dtype=dtype).reshape(n, 6)
                a_dp = dpnp.array(a)
                b_dp = dpnp.array(b)
                expected = numpy.einsum("ij, jk", a, b, optimize=do_opt)
                result = dpnp.einsum("ij, jk", a_dp, b_dp, optimize=do_opt)
                assert_dtype_allclose(result, expected)

                result = dpnp.einsum(
                    a_dp, [0, 1], b_dp, [1, 2], optimize=do_opt
                )
                assert_dtype_allclose(result, expected)

            for n in range(1, 17):
                a = numpy.arange(4 * n, dtype=dtype).reshape(4, n)
                b = numpy.arange(n * 6, dtype=dtype).reshape(n, 6)
                c = numpy.arange(24, dtype=dtype).reshape(4, 6)
                a_dp = dpnp.array(a)
                b_dp = dpnp.array(b)
                d = dpnp.array(c)
                args = ["ij, jk", a, b]
                expected = numpy.einsum(
                    *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
                )
                args = ["ij, jk", a_dp, b_dp]
                result = dpnp.einsum(
                    *args, out=d, dtype="f4", casting="unsafe", optimize=do_opt
                )
                assert result is d
                assert_dtype_allclose(result, expected)

                d[...] = 0
                args = [a_dp, [0, 1], b_dp, [1, 2]]
                result = dpnp.einsum(
                    *args, out=d, dtype="f4", casting="unsafe", optimize=do_opt
                )
                assert result is d
                assert_dtype_allclose(result, expected)

            # matrix triple product
            a = numpy.arange(12, dtype=dtype).reshape(3, 4)
            b = numpy.arange(20, dtype=dtype).reshape(4, 5)
            c = numpy.arange(30, dtype=dtype).reshape(5, 6)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            c_dp = dpnp.array(c)
            # equivalent of a.dot(b).dot(c)
            # if optimize is True, NumPy does not respect the given dtype
            args = ["ij,jk,kl", a, b, c]
            expected = numpy.einsum(
                *args, dtype="f4", casting="unsafe", optimize=False
            )
            args = ["ij,jk,kl", a_dp, b_dp, c_dp]
            result = dpnp.einsum(
                *args, dtype="f4", casting="unsafe", optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

            args = a_dp, [0, 1], b_dp, [1, 2], c_dp, [2, 3]
            result = dpnp.einsum(
                *args, dtype="f4", casting="unsafe", optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

            d = numpy.arange(18, dtype=dtype).reshape(3, 6)
            d_dp = dpnp.array(d)
            args = ["ij,jk,kl", a, b, c]
            expected = numpy.einsum(
                *args, out=d, dtype="f4", casting="unsafe", optimize=do_opt
            )
            args = ["ij,jk,kl", a_dp, b_dp, c_dp]
            result = dpnp.einsum(
                *args, out=d_dp, dtype="f4", casting="unsafe", optimize=do_opt
            )
            assert result is d_dp
            assert_dtype_allclose(result, expected)

            d_dp[...] = 0
            args = [a_dp, [0, 1], b_dp, [1, 2], c_dp, [2, 3]]
            result = dpnp.einsum(
                *args, out=d_dp, dtype="f4", casting="unsafe", optimize=do_opt
            )
            assert result is d_dp
            assert_dtype_allclose(result, expected)

            # tensordot(a, b)
            a = numpy.arange(60, dtype=dtype).reshape(3, 4, 5)
            b = numpy.arange(24, dtype=dtype).reshape(4, 3, 2)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            # equivalent of numpy.tensordot(a, b, axes=([1, 0], [0, 1]))
            expected = numpy.einsum("ijk, jil -> kl", a, b, optimize=do_opt)
            result = dpnp.einsum("ijk, jil -> kl", a_dp, b_dp, optimize=do_opt)
            assert_dtype_allclose(result, expected)

            result = dpnp.einsum(
                a_dp, [0, 1, 2], b_dp, [1, 0, 3], optimize=do_opt
            )
            assert_dtype_allclose(result, expected)

            c = dpnp.arange(10, dtype=a_dp.dtype).reshape(5, 2)
            args = ["ijk, jil -> kl", a_dp, b_dp]
            result = dpnp.einsum(
                *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
            )
            assert result is c
            assert_dtype_allclose(result, expected)

            c[...] = 0
            args = [a_dp, [0, 1, 2], b_dp, [1, 0, 3]]
            result = dpnp.einsum(
                *args, out=c, dtype="f4", casting="unsafe", optimize=do_opt
            )
            assert result is c
            assert_dtype_allclose(result, expected)

        # logical_and(logical_and(a!=0, b!=0), c!=0)
        neg_val = -2 if dtype.kind != "u" else numpy.iinfo(dtype).max - 1
        a = numpy.array([1, 3, neg_val, 0, 12, 13, 0, 1], dtype=dtype)
        b = numpy.array([0, 3.5, 0, neg_val, 0, 1, 3, 12], dtype=dtype)
        c = numpy.array([True, True, False, True, True, False, True, True])
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        c_dp = dpnp.array(c)
        expected = numpy.einsum(
            "i,i,i->i", a, b, c, dtype="?", casting="unsafe", optimize=do_opt
        )
        args = ["i,i,i->i", a_dp, b_dp, c_dp]
        result = dpnp.einsum(
            *args, dtype="?", casting="unsafe", optimize=do_opt
        )
        assert_dtype_allclose(result, expected)

        args = [a_dp, [0], b_dp, [0], c_dp, [0], [0]]
        result = dpnp.einsum(
            *args, dtype="?", casting="unsafe", optimize=do_opt
        )
        assert_dtype_allclose(result, expected)

        # NumPy >= 2.0 follows NEP-50 to determine the output dtype when one
        # of the inputs is a scalar while NumPy < 2.0 does not
        if numpy.lib.NumpyVersion(numpy.__version__) < "2.0.0":
            check_type = False
        else:
            check_type = True
        a = numpy.arange(9, dtype=dtype)
        a_dp = dpnp.array(a)
        expected = numpy.einsum(",i->", 3, a)
        assert_dtype_allclose(
            dpnp.einsum(",i->", 3, a_dp), expected, check_type=check_type
        )
        assert_dtype_allclose(
            dpnp.einsum(3, [], a_dp, [0], []), expected, check_type=check_type
        )

        expected = numpy.einsum("i,->", a, 3)
        assert_dtype_allclose(
            dpnp.einsum("i,->", a_dp, 3), expected, check_type=check_type
        )
        assert_dtype_allclose(
            dpnp.einsum(a_dp, [0], 3, [], []), expected, check_type=check_type
        )

        # Various stride0, contiguous, and SSE aligned variants
        for n in range(1, 25):
            a = numpy.arange(n, dtype=dtype)
            a_dp = dpnp.array(a)
            assert_dtype_allclose(
                dpnp.einsum("...,...", a_dp, a_dp, optimize=do_opt),
                numpy.einsum("...,...", a, a, optimize=do_opt),
            )
            assert_dtype_allclose(
                dpnp.einsum("i,i", a_dp, a_dp, optimize=do_opt),
                numpy.einsum("i,i", a, a, optimize=do_opt),
            )
            assert_dtype_allclose(
                dpnp.einsum("i,->i", a_dp, 2, optimize=do_opt),
                numpy.einsum("i,->i", a, 2, optimize=do_opt),
                check_type=check_type,
            )
            assert_dtype_allclose(
                dpnp.einsum(",i->i", 2, a_dp, optimize=do_opt),
                numpy.einsum(",i->i", 2, a, optimize=do_opt),
                check_type=check_type,
            )
            assert_dtype_allclose(
                dpnp.einsum("i,->", a_dp, 2, optimize=do_opt),
                numpy.einsum("i,->", a, 2, optimize=do_opt),
                check_type=check_type,
            )
            assert_dtype_allclose(
                dpnp.einsum(",i->", 2, a_dp, optimize=do_opt),
                numpy.einsum(",i->", 2, a, optimize=do_opt),
                check_type=check_type,
            )

            assert_dtype_allclose(
                dpnp.einsum("...,...", a_dp[1:], a_dp[:-1], optimize=do_opt),
                numpy.einsum("...,...", a[1:], a[:-1], optimize=do_opt),
            )
            assert_dtype_allclose(
                dpnp.einsum("i,i", a_dp[1:], a_dp[:-1], optimize=do_opt),
                numpy.einsum("i,i", a[1:], a[:-1], optimize=do_opt),
            )
            assert_dtype_allclose(
                dpnp.einsum("i,->i", a_dp[1:], 2, optimize=do_opt),
                numpy.einsum("i,->i", a[1:], 2, optimize=do_opt),
                check_type=check_type,
            )
            assert_dtype_allclose(
                dpnp.einsum(",i->i", 2, a_dp[1:], optimize=do_opt),
                numpy.einsum(",i->i", 2, a[1:], optimize=do_opt),
                check_type=check_type,
            )
            assert_dtype_allclose(
                dpnp.einsum("i,->", a_dp[1:], 2, optimize=do_opt),
                numpy.einsum("i,->", a[1:], 2, optimize=do_opt),
                check_type=check_type,
            )
            assert_dtype_allclose(
                dpnp.einsum(",i->", 2, a_dp[1:], optimize=do_opt),
                numpy.einsum(",i->", 2, a[1:], optimize=do_opt),
                check_type=check_type,
            )

        # special case
        a = numpy.arange(2) + 1
        b = numpy.arange(4).reshape(2, 2) + 3
        c = numpy.arange(4).reshape(2, 2) + 7
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        c_dp = dpnp.array(c)
        assert_dtype_allclose(
            dpnp.einsum("z,mz,zm->", a_dp, b_dp, c_dp, optimize=do_opt),
            numpy.einsum("z,mz,zm->", a, b, c, optimize=do_opt),
        )

        # singleton dimensions broadcast
        a = numpy.ones((10, 2))
        b = numpy.ones((1, 2))
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        assert_dtype_allclose(
            dpnp.einsum("ij,ij->j", a_dp, b_dp, optimize=do_opt),
            numpy.einsum("ij,ij->j", a, b, optimize=do_opt),
        )

        # a blas-compatible contraction broadcasting case
        a = numpy.array([2.0, 3.0])
        b = numpy.array([4.0])
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        assert_dtype_allclose(
            dpnp.einsum("i, i", a_dp, b_dp, optimize=do_opt),
            numpy.einsum("i, i", a, b, optimize=do_opt),
        )

        # all-ones array
        a = numpy.ones((1, 5)) / 2
        b = numpy.ones((5, 5)) / 2
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        assert_dtype_allclose(
            dpnp.einsum("...ij,...jk->...ik", a_dp, a_dp, optimize=do_opt),
            numpy.einsum("...ij,...jk->...ik", a, a, optimize=do_opt),
        )
        assert_dtype_allclose(
            dpnp.einsum("...ij,...jk->...ik", a_dp, b_dp, optimize=do_opt),
            numpy.einsum("...ij,...jk->...ik", a, b, optimize=do_opt),
        )

        # special case
        a = numpy.eye(2, dtype=dtype)
        b = numpy.ones(2, dtype=dtype)
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        assert_dtype_allclose(  # contig_contig_outstride0_two
            dpnp.einsum("ji,i->", a_dp, b_dp, optimize=do_opt),
            numpy.einsum("ji,i->", a, b, optimize=do_opt),
        )
        assert_dtype_allclose(  # stride0_contig_outstride0_two
            dpnp.einsum("i,ij->", b_dp, a_dp, optimize=do_opt),
            numpy.einsum("i,ij->", b, a, optimize=do_opt),
        )
        assert_dtype_allclose(  # contig_stride0_outstride0_two
            dpnp.einsum("ij,i->", a_dp, b_dp, optimize=do_opt),
            numpy.einsum("ij,i->", a, b, optimize=do_opt),
        )

    def test_sums_int32(self):
        self.check_einsum_sums("i4")
        self.check_einsum_sums("i4", True)

    def test_sums_uint32(self):
        self.check_einsum_sums("u4")
        self.check_einsum_sums("u4", True)

    def test_sums_int64(self):
        self.check_einsum_sums("i8")

    def test_sums_uint64(self):
        self.check_einsum_sums("u8")

    def test_sums_float32(self):
        self.check_einsum_sums("f4")

    def test_sums_float64(self):
        self.check_einsum_sums("f8")
        self.check_einsum_sums("f8", True)

    def test_sums_cfloat64(self):
        self.check_einsum_sums("c8")
        self.check_einsum_sums("c8", True)

    def test_sums_cfloat128(self):
        self.check_einsum_sums("c16")

    def test_misc(self):
        for opt in [True, False]:
            a = numpy.ones((1, 2))
            b = numpy.ones((2, 2, 1))
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("ij...,j...->i...", a, b, optimize=opt)
            result = dpnp.einsum("ij...,j...->i...", a_dp, b_dp, optimize=opt)
            assert_dtype_allclose(result, expected)

            a = numpy.array([1, 2, 3])
            b = numpy.array([2, 3, 4])
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("...i,...i", a, b, optimize=True)
            result = dpnp.einsum("...i,...i", a_dp, b_dp, optimize=True)
            assert_dtype_allclose(result, expected)

            a = numpy.ones((5, 12, 4, 2, 3), numpy.int64)
            b = numpy.ones((5, 12, 11), numpy.int64)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            expected = numpy.einsum("ijklm,ijn,ijn->", a, b, b, optimize=opt)
            result1 = dpnp.einsum(
                "ijklm,ijn,ijn->", a_dp, b_dp, b_dp, optimize=opt
            )
            assert_dtype_allclose(result1, expected)
            result2 = dpnp.einsum("ijklm,ijn->", a_dp, b_dp, optimize=opt)
            assert_dtype_allclose(result2, expected)

            a = numpy.arange(1, 3)
            b = numpy.arange(1, 5).reshape(2, 2)
            c = numpy.arange(1, 9).reshape(4, 2)
            a_dp = dpnp.array(a)
            b_dp = dpnp.array(b)
            c_dp = dpnp.array(c)
            expected = numpy.einsum("x,yx,zx->xzy", a, b, c, optimize=opt)
            result = dpnp.einsum("x,yx,zx->xzy", a_dp, b_dp, c_dp, optimize=opt)
            assert_dtype_allclose(result, expected)

        # Ensure explicitly setting out=None does not cause an error
        a = numpy.array([1])
        b = numpy.array([2])
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum("i,j", a, b, out=None)
        result = dpnp.einsum("i,j", a_dp, b_dp, out=None)
        assert_dtype_allclose(result, expected)

    def test_subscript_range(self):
        # make sure that all letters of Latin alphabet (both uppercase & lowercase) can be used
        # when creating a subscript from arrays
        a = dpnp.ones((2, 3))
        b = dpnp.ones((3, 4))
        dpnp.einsum(a, [0, 20], b, [20, 2], [0, 2])
        dpnp.einsum(a, [0, 27], b, [27, 2], [0, 2])
        dpnp.einsum(a, [0, 51], b, [51, 2], [0, 2])
        assert_raises(ValueError, dpnp.einsum, a, [0, 52], b, [52, 2], [0, 2])
        assert_raises(ValueError, dpnp.einsum, a, [-1, 5], b, [5, 2], [-1, 2])

    def test_broadcast(self):
        a = numpy.arange(2 * 3 * 4).reshape(2, 3, 4)
        b = numpy.arange(3)
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum("ijk,j->ijk", a, b, optimize=False)
        result = dpnp.einsum("ijk,j->ijk", a_dp, b_dp, optimize=False)
        assert_dtype_allclose(result, expected)
        for opt in [True, False]:
            assert_dtype_allclose(
                dpnp.einsum("ij...,j...->ij...", a_dp, b_dp, optimize=opt),
                expected,
            )
            assert_dtype_allclose(
                dpnp.einsum("ij...,...j->ij...", a_dp, b_dp, optimize=opt),
                expected,
            )
            assert_dtype_allclose(
                dpnp.einsum("ij...,j->ij...", a_dp, b_dp, optimize=opt),
                expected,
            )

        a = numpy.arange(12).reshape((4, 3))
        b = numpy.arange(6).reshape((3, 2))
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum("ik,kj->ij", a, b, optimize=False)
        result = dpnp.einsum("ik,kj->ij", a_dp, b_dp, optimize=False)
        assert_dtype_allclose(result, expected)
        for opt in [True, False]:
            assert_dtype_allclose(
                dpnp.einsum("ik...,k...->i...", a_dp, b_dp, optimize=opt),
                expected,
            )
            assert_dtype_allclose(
                dpnp.einsum("ik...,...kj->i...j", a_dp, b_dp, optimize=opt),
                expected,
            )
            assert_dtype_allclose(
                dpnp.einsum("...k,kj", a_dp, b_dp, optimize=opt), expected
            )
            assert_dtype_allclose(
                dpnp.einsum("ik,k...->i...", a_dp, b_dp, optimize=opt), expected
            )

        dims = [2, 3, 4, 5]
        a = numpy.arange(numpy.prod(dims)).reshape(dims)
        v = numpy.arange(4)
        a_dp = dpnp.array(a)
        v_dp = dpnp.array(v)
        expected = numpy.einsum("ijkl,k->ijl", a, v, optimize=False)
        result = dpnp.einsum("ijkl,k->ijl", a_dp, v_dp, optimize=False)
        assert_dtype_allclose(result, expected)
        for opt in [True, False]:
            assert_dtype_allclose(
                dpnp.einsum("ijkl,k", a_dp, v_dp, optimize=opt), expected
            )
            assert_dtype_allclose(
                dpnp.einsum("...kl,k", a_dp, v_dp, optimize=opt), expected
            )
            assert_dtype_allclose(
                dpnp.einsum("...kl,k...", a_dp, v_dp, optimize=opt), expected
            )

        J, K, M = 8, 8, 6
        a = numpy.arange(J * K * M).reshape(1, 1, 1, J, K, M)
        b = numpy.arange(J * K * M * 3).reshape(J, K, M, 3)
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum("...lmn,...lmno->...o", a, b, optimize=False)
        result = dpnp.einsum("...lmn,...lmno->...o", a_dp, b_dp, optimize=False)
        assert_dtype_allclose(result, expected)
        for opt in [True, False]:
            assert_dtype_allclose(
                dpnp.einsum("...lmn,lmno->...o", a_dp, b_dp, optimize=opt),
                expected,
            )

    def test_stride(self):
        a = numpy.arange(2 * 3).reshape(2, 3).astype(numpy.float32)
        b = numpy.arange(2 * 3 * 2731).reshape(2, 3, 2731).astype(numpy.int16)
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum("cl, cpx->lpx", a, b)
        result = dpnp.einsum("cl, cpx->lpx", a_dp, b_dp)
        assert_dtype_allclose(result, expected)

        a = numpy.arange(3 * 3).reshape(3, 3).astype(numpy.float64)
        b = numpy.arange(3 * 3 * 64 * 64)
        b = b.reshape(3, 3, 64, 64).astype(numpy.float32)
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum("cl, cpxy->lpxy", a, b)
        result = dpnp.einsum("cl, cpxy->lpxy", a_dp, b_dp)
        assert_dtype_allclose(result, expected)

    def test_collapsing(self):
        x = numpy.random.normal(0, 1, (5, 5, 5, 5))
        y = numpy.zeros((5, 5))
        expected = numpy.einsum("aabb->ab", x, out=y)
        x_dp = dpnp.array(x)
        y_dp = dpnp.array(y)
        result = dpnp.einsum("aabb->ab", x_dp, out=y_dp)
        assert result is y_dp
        assert_dtype_allclose(result, expected)

    def test_tensor(self):
        tensor = numpy.random.random_sample((10, 10, 10, 10))
        tensor_dp = dpnp.array(tensor)
        expected = numpy.einsum("ijij->", tensor)
        result = dpnp.einsum("ijij->", tensor_dp)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_integer_float_dtypes())
    def test_different_paths(self, dtype):
        # Simple test, designed to exercise most specialized code paths,
        # note the +0.5 for floats.  This makes sure we use a float value
        # where the results must be exact.
        a = (numpy.arange(7) + 0.5).astype(dtype)
        s = numpy.array(2, dtype=dtype)

        a_dp = dpnp.asarray(a)
        s_dp = dpnp.asarray(s)

        # contig -> scalar:
        expected = numpy.einsum("i->", a)
        result = dpnp.einsum("i->", a_dp)
        assert_dtype_allclose(result, expected)

        # contig, contig -> contig:
        expected = numpy.einsum("i,i->i", a, a)
        result = dpnp.einsum("i,i->i", a_dp, a_dp)
        assert_dtype_allclose(result, expected)

        # noncontig, noncontig -> contig:
        expected = numpy.einsum("i,i->i", a.repeat(2)[::2], a.repeat(2)[::2])
        result = dpnp.einsum("i,i->i", a_dp.repeat(2)[::2], a_dp.repeat(2)[::2])
        assert_dtype_allclose(result, expected)

        # contig + contig -> scalar
        expected = numpy.einsum("i,i->", a, a)
        result = dpnp.einsum("i,i->", a_dp, a_dp)
        assert_dtype_allclose(result, expected)

        # contig + scalar -> contig (with out)
        out_dp = dpnp.ones(7, dtype=dtype)
        expected = numpy.einsum("i,->i", a, s)
        result = dpnp.einsum("i,->i", a_dp, s_dp, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

        # scalar + contig -> contig (with out)
        expected = numpy.einsum(",i->i", s, a)
        result = dpnp.einsum(",i->i", s_dp, a_dp)
        assert_dtype_allclose(result, expected)

        # scalar + contig -> scalar
        # Use einsum to compare to not have difference due to sum round-offs:
        result1 = dpnp.einsum(",i->", s_dp, a_dp)
        result2 = dpnp.einsum("i->", s_dp * a_dp)
        assert dpnp.allclose(result1, result2)

        # contig + scalar -> scalar
        # Use einsum to compare to not have difference due to sum round-offs:
        result3 = dpnp.einsum("i,->", a_dp, s_dp)
        assert dpnp.allclose(result2, result3)

        # contig + contig + contig -> scalar
        a = numpy.array([0.5, 0.5, 0.25, 4.5, 3.0], dtype=dtype)
        a_dp = dpnp.array(a)
        expected = numpy.einsum("i,i,i->", a, a, a)
        result = dpnp.einsum("i,i,i->", a_dp, a_dp, a_dp)
        assert_dtype_allclose(result, expected)

        # four arrays:
        expected = numpy.einsum("i,i,i,i->", a, a, a, a)
        result = dpnp.einsum("i,i,i,i->", a_dp, a_dp, a_dp, a_dp)
        assert_dtype_allclose(result, expected)

    def test_small_boolean_arrays(self):
        # Use array of True embedded in False.
        a = numpy.zeros((16, 1, 1), dtype=dpnp.bool)[:2]
        a[...] = True
        a_dp = dpnp.array(a)
        out_dp = dpnp.zeros((16, 1, 1), dtype=dpnp.bool)[:2]
        expected = numpy.einsum("...ij,...jk->...ik", a, a)
        result = dpnp.einsum("...ij,...jk->...ik", a_dp, a_dp, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

    def test_out_is_res(self):
        a = numpy.arange(9).reshape(3, 3)
        a_dp = dpnp.array(a)
        expected = numpy.einsum("...ij,...jk->...ik", a, a)
        result = dpnp.einsum("...ij,...jk->...ik", a_dp, a_dp, out=a_dp)
        assert result is a_dp
        assert_dtype_allclose(result, expected)

    def optimize_compare(self, subscripts, operands=None):
        # Setup for optimize einsum
        chars = "abcdefghij"
        sizes = numpy.array([2, 3, 4, 5, 4, 3, 2, 6, 5, 4, 3])
        global_size_dict = dict(zip(chars, sizes))

        # Tests all paths of the optimization function against
        # conventional einsum
        if operands is None:
            args = [subscripts]
            terms = subscripts.split("->")[0].split(",")
            for term in terms:
                dims = [global_size_dict[x] for x in term]
                args.append(numpy.random.rand(*dims))
        else:
            args = [subscripts] + operands

        dpnp_args = [args[0]]
        for arr in args[1:]:
            dpnp_args.append(dpnp.asarray(arr))

        expected = numpy.einsum(*args)
        # no optimization
        result = dpnp.einsum(*dpnp_args, optimize=False)
        assert_dtype_allclose(result, expected, factor=16)

        result = dpnp.einsum(*dpnp_args, optimize="greedy")
        assert_dtype_allclose(result, expected, factor=16)

        result = dpnp.einsum(*dpnp_args, optimize="optimal")
        assert_dtype_allclose(result, expected, factor=16)

    def test_hadamard_like_products(self):
        # Hadamard outer products
        self.optimize_compare("a,ab,abc->abc")
        self.optimize_compare("a,b,ab->ab")

    def test_index_transformations(self):
        # Simple index transformation cases
        self.optimize_compare("ea,fb,gc,hd,abcd->efgh")
        self.optimize_compare("ea,fb,abcd,gc,hd->efgh")
        self.optimize_compare("abcd,ea,fb,gc,hd->efgh")

    def test_complex(self):
        # Long test cases
        self.optimize_compare("acdf,jbje,gihb,hfac,gfac,gifabc,hfac")
        self.optimize_compare("acdf,jbje,gihb,hfac,gfac,gifabc,hfac")
        self.optimize_compare("cd,bdhe,aidb,hgca,gc,hgibcd,hgac")
        self.optimize_compare("abhe,hidj,jgba,hiab,gab")
        self.optimize_compare("bde,cdh,agdb,hica,ibd,hgicd,hiac")
        self.optimize_compare("chd,bde,agbc,hiad,hgc,hgi,hiad")
        self.optimize_compare("chd,bde,agbc,hiad,bdi,cgh,agdb")
        self.optimize_compare("bdhe,acad,hiab,agac,hibd")

    def test_collapse(self):
        # Inner products
        self.optimize_compare("ab,ab,c->")
        self.optimize_compare("ab,ab,c->c")
        self.optimize_compare("ab,ab,cd,cd->")
        self.optimize_compare("ab,ab,cd,cd->ac")
        self.optimize_compare("ab,ab,cd,cd->cd")
        self.optimize_compare("ab,ab,cd,cd,ef,ef->")

    def test_expand(self):
        # Outer products
        self.optimize_compare("ab,cd,ef->abcdef")
        self.optimize_compare("ab,cd,ef->acdf")
        self.optimize_compare("ab,cd,de->abcde")
        self.optimize_compare("ab,cd,de->be")
        self.optimize_compare("ab,bcd,cd->abcd")
        self.optimize_compare("ab,bcd,cd->abd")

    def test_edge_cases(self):
        # Difficult edge cases for optimization
        self.optimize_compare("eb,cb,fb->cef")
        self.optimize_compare("dd,fb,be,cdb->cef")
        self.optimize_compare("bca,cdb,dbf,afc->")
        self.optimize_compare("dcc,fce,ea,dbf->ab")
        self.optimize_compare("fdf,cdd,ccd,afe->ae")
        self.optimize_compare("abcd,ad")
        self.optimize_compare("ed,fcd,ff,bcf->be")
        self.optimize_compare("baa,dcf,af,cde->be")
        self.optimize_compare("bd,db,eac->ace")
        self.optimize_compare("fff,fae,bef,def->abd")
        self.optimize_compare("efc,dbc,acf,fd->abe")
        self.optimize_compare("ja,ac,da->jcd")

    def test_inner_product(self):
        # Inner products
        self.optimize_compare("ab,ab")
        self.optimize_compare("ac,ca")
        self.optimize_compare("abc,abc")
        self.optimize_compare("abc,bac")
        self.optimize_compare("abc,cba")

    def test_random_cases(self):
        # Randomly built test cases
        self.optimize_compare("aab,fa,df,ecc->bde")
        self.optimize_compare("ecb,fef,bad,ed->ac")
        self.optimize_compare("bcf,bbb,fbf,fc->")
        self.optimize_compare("bb,ff,be->e")
        self.optimize_compare("bcb,bb,fc,fff->")
        self.optimize_compare("fbb,dfd,fc,fc->")
        self.optimize_compare("afd,ea,cc,dc->ef")
        self.optimize_compare("adb,bc,fa,cfc->d")
        self.optimize_compare("bbd,bda,fc,db->acf")
        self.optimize_compare("dba,ead,cad->bce")
        self.optimize_compare("aef,fbc,dca->bde")

    def test_combined_views_mapping(self):
        a = dpnp.arange(9).reshape(1, 1, 3, 1, 3)
        expected = numpy.einsum("bbcdc->d", a.asnumpy())
        result = dpnp.einsum("bbcdc->d", a)
        assert_dtype_allclose(result, expected)

    def test_broadcasting_dot_cases(self):
        a = numpy.random.rand(1, 5, 4)
        b = numpy.random.rand(4, 6)
        c = numpy.random.rand(5, 6)
        d = numpy.random.rand(10)

        self.optimize_compare("ijk,kl,jl", operands=[a, b, c])
        self.optimize_compare("ijk,kl,jl,i->i", operands=[a, b, c, d])

        e = numpy.random.rand(1, 1, 5, 4)
        f = numpy.random.rand(7, 7)
        self.optimize_compare("abjk,kl,jl", operands=[e, b, c])
        self.optimize_compare("abjk,kl,jl,ab->ab", operands=[e, b, c, f])

        g = numpy.arange(64).reshape(2, 4, 8)
        self.optimize_compare("obk,ijk->ioj", operands=[g, g])

    def test_output_order(self):
        # Ensure output order is respected for optimize cases, the below
        # contraction should yield a reshaped tensor view
        a = dpnp.ones((2, 3, 5), order="F")
        b = dpnp.ones((4, 3), order="F")

        for opt in [True, False]:
            tmp = dpnp.einsum("...ft,mf->...mt", a, b, order="a", optimize=opt)
            assert tmp.flags.f_contiguous

            tmp = dpnp.einsum("...ft,mf->...mt", a, b, order="f", optimize=opt)
            assert tmp.flags.f_contiguous

            tmp = dpnp.einsum("...ft,mf->...mt", a, b, order="c", optimize=opt)
            assert tmp.flags.c_contiguous

            tmp = dpnp.einsum("...ft,mf->...mt", a, b, order="k", optimize=opt)
            assert tmp.flags.c_contiguous is False
            assert tmp.flags.f_contiguous is False

            tmp = dpnp.einsum("...ft,mf->...mt", a, b, order=None, optimize=opt)
            assert tmp.flags.c_contiguous is False
            assert tmp.flags.f_contiguous is False

            tmp = dpnp.einsum("...ft,mf->...mt", a, b, optimize=opt)
            assert tmp.flags.c_contiguous is False
            assert tmp.flags.f_contiguous is False

        c = dpnp.ones((4, 3), order="C")
        for opt in [True, False]:
            tmp = dpnp.einsum("...ft,mf->...mt", a, c, order="a", optimize=opt)
            assert tmp.flags.c_contiguous

        d = dpnp.ones((2, 3, 5), order="C")
        for opt in [True, False]:
            tmp = dpnp.einsum("...ft,mf->...mt", d, c, order="a", optimize=opt)
            assert tmp.flags.c_contiguous

    def test_path(self):
        # Test einsum path for covergae
        a = numpy.random.rand(1, 2, 3, 4)
        b = numpy.random.rand(4, 3, 2, 1)
        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)
        expected = numpy.einsum_path("ijkl,dcba->dcba", a, b)
        result = dpnp.einsum_path("ijkl,dcba->dcba", a_dp, b_dp)
        assert expected[0] == result[0]
        assert expected[1] == result[1]

    @pytest.mark.parametrize(
        "subscripts, shape1, shape2",
        [
            ("lkz,lxpq->kxpqz", (3, 2, 2), (3, 1, 6, 6)),
            ("lkz,lxpq->kxpqz", (4, 3, 2), (4, 2, 5, 5)),
            ("ij,jk->ik", (4, 5), (5, 6)),
            ("ijk,ikl->ijl", (2, 3, 4), (2, 4, 5)),
            ("lk,lpq->kpq", (3, 2), (3, 6, 6)),
        ],
    )
    def test_contraction_order_k(self, subscripts, shape1, shape2):
        # for order="K" (the default), a contraction is materialized into a
        # newly allocated array, so the result is c-contiguous when the
        # operands are, matching NumPy
        a = generate_random_numpy_array(shape1)
        b = generate_random_numpy_array(shape2)
        ia, ib = dpnp.array(a), dpnp.array(b)

        result = dpnp.einsum(subscripts, ia, ib)
        expected = numpy.einsum(subscripts, a, b)
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.c_contiguous
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "order2, order1, order, optimize",
        # order1 twice as long as order2 gives mixed layouts too
        zip_params(
            ["C", "F"],
            ["C", "C", "F", "F"],
            ["C", "F", "A", "K", None],
            [False, True, "greedy", "optimal"],
        ),
    )
    def test_contraction_order(self, optimize, order, order1, order2):
        if order is None and optimize is not False:
            pytest.skip("numpy raises AttributeError for order=None here")
        a = generate_random_numpy_array((4, 5), order=order1)
        b = generate_random_numpy_array((5, 6), order=order2)
        ia, ib = dpnp.array(a), dpnp.array(b)

        result = dpnp.einsum(
            "ij,jk->ik", ia, ib, order=order, optimize=optimize
        )
        expected = numpy.einsum(
            "ij,jk->ik", a, b, order=order, optimize=optimize
        )
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.f_contiguous == expected.flags.f_contiguous
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "order2, order1, optimize, subscripts, shapes",
        [
            (*t[:3], *t[3])
            # order1 twice as long as order2 gives mixed layouts too
            for t in zip_params(
                ["C", "F"],
                ["C", "C", "F", "F"],
                [True, "greedy", "optimal"],
                [
                    ("...ft,mf->...mt", [(2, 3, 5), (4, 3)]),
                    ("lk,lpq->kpq", [(3, 4), (3, 5, 6)]),
                    ("ijk,jkl->il", [(2, 3, 4), (3, 4, 5)]),
                    ("ij,jk,kl->il", [(4, 5), (5, 6), (6, 7)]),
                ],
            )
        ],
    )
    def test_contraction_order_k_optimize(
        self, optimize, subscripts, shapes, order1, order2
    ):
        # NumPy only copies the result into a c-contiguous array on its
        # unoptimized path; an optimized one is matmul-based, as dpnp always
        # is, and keeps the permuted layout that the contraction produces
        orders = [order1, order2] + ["C"] * (len(shapes) - 2)
        arrays = [
            generate_random_numpy_array(shape, order=o)
            for shape, o in zip(shapes, orders)
        ]
        iarrays = [dpnp.array(a, order=o) for a, o in zip(arrays, orders)]

        result = dpnp.einsum(subscripts, *iarrays, optimize=optimize)
        expected = numpy.einsum(subscripts, *arrays, optimize=optimize)
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.f_contiguous == expected.flags.f_contiguous
        assert_dtype_allclose(result, expected)

    def test_contraction_order_a_trivial(self):
        # an operand that is both c- and f-contiguous (here 1-D) is
        # f_contiguous, so order="A" resolves to "F" as it does in NumPy
        a = generate_random_numpy_array(4)
        b = generate_random_numpy_array((4, 5, 6), order="F")
        ia, ib = dpnp.array(a), dpnp.array(b, order="F")

        result = dpnp.einsum("i,ijk->jk", ia, ib, order="A")
        expected = numpy.einsum("i,ijk->jk", a, b, order="A")
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.f_contiguous == expected.flags.f_contiguous
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("order", ["C", "F", "A", "K", None])
    def test_empty_operand_order(self, order):
        # a contraction over a size-0 dimension is all zeros, and `order` is
        # honored for it as it is for a non-empty one
        a = numpy.ones((2, 0))
        b = numpy.ones((0, 4))
        ia, ib = dpnp.array(a), dpnp.array(b)

        result = dpnp.einsum("ij,jk->ik", ia, ib, order=order)
        expected = numpy.einsum("ij,jk->ik", a, b, order=order)
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.f_contiguous == expected.flags.f_contiguous
        assert_dtype_allclose(result, expected)

    def test_empty_operand_out(self):
        # `out` is filled with zeros and returned for a size-0 contraction
        a = numpy.ones((2, 0))
        b = numpy.ones((0, 4))
        ia, ib = dpnp.array(a), dpnp.array(b)
        iout = dpnp.full((2, 4), 9.0)
        out = numpy.full((2, 4), 9.0)

        result = dpnp.einsum("ij,jk->ik", ia, ib, out=iout)
        expected = numpy.einsum("ij,jk->ik", a, b, out=out)
        assert result is iout
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "order, subscripts",
        zip_params(["C", "F", "A", "K", None], ["ij->ji", "ij->ij", "ii->i"]),
    )
    def test_unary_view_order(self, subscripts, order):
        # a single-operand einsum with no summed index returns a view of the
        # operand for every value of `order`, as it does in NumPy
        # the dtype is pinned because the strides below scale with itemsize
        a = generate_random_numpy_array((4, 4), dtype=dpnp.default_float_type())
        ia = dpnp.array(a)

        result = dpnp.einsum(subscripts, ia, order=order)
        expected = numpy.einsum(subscripts, a, order=order)
        assert result.get_array()._pointer == ia.get_array()._pointer
        assert result.strides == expected.strides
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "order, subscripts",
        zip_params(["C", "F", "A", "K"], ["ij->ji", "ii->i"]),
    )
    def test_unary_view_is_writeable(self, subscripts, order):
        # the view returned for a unary einsum without summation is writeable,
        # so an assignment through it is visible in the operand
        a = generate_random_numpy_array((4, 4))
        ia = dpnp.array(a)

        result = dpnp.einsum(subscripts, ia, order=order)
        result[...] = 0
        expected = numpy.einsum(subscripts, a, order=order)
        expected[...] = 0
        assert_dtype_allclose(ia, a)

    @pytest.mark.parametrize("order", ["W", "w", "", "CF"])
    def test_order_error(self, order):
        a = dpnp.ones((3, 3))
        # a unary einsum without summation returns a view without going
        # through dpnp.asarray, so `order` is validated up front
        assert_raises(ValueError, dpnp.einsum, "ii->i", a, order=order)
        assert_raises(ValueError, dpnp.einsum, "ij,jk->ik", a, a, order=order)

    def test_order_type_error(self):
        a = dpnp.ones((3, 3))
        assert_raises(TypeError, dpnp.einsum, "ii->i", a, order=1)


class TestInv:
    _arrays = [
        [[1, 2], [3, 4]],
        [[[1, 2], [3, 4]], [[1, 2], [2, 1]], [[1, 3], [3, 1]]],
        [
            [[[1, 2], [3, 4]], [[1, 2], [2, 1]]],
            [[[1, 3], [3, 1]], [[0, 1], [1, 3]]],
        ],
    ]

    @pytest.mark.parametrize(
        "dtype, array",
        zip_params(get_all_dtypes(no_bool=True), _arrays)
        + [(dpnp.float32, _arrays[1]), (dpnp.complex64, _arrays[1])],
    )
    def test_inv(self, array, dtype):
        a = numpy.array(array, dtype=dtype)
        ia = dpnp.array(a)
        result = dpnp.linalg.inv(ia)
        expected = numpy.linalg.inv(a)
        assert_dtype_allclose(result, expected)

    def test_inv_strides(self):
        a_np = numpy.array(
            [
                [2, 3, 1, 4, 5],
                [5, 6, 7, 8, 9],
                [9, 7, 7, 2, 3],
                [1, 4, 5, 1, 8],
                [8, 9, 8, 5, 3],
            ]
        )

        a_dp = dpnp.array(a_np)

        # positive strides
        expected = numpy.linalg.inv(a_np[::2, ::2])
        result = dpnp.linalg.inv(a_dp[::2, ::2])
        assert_allclose(result, expected, rtol=1e-6)

        # negative strides
        expected = numpy.linalg.inv(a_np[::-2, ::-2])
        result = dpnp.linalg.inv(a_dp[::-2, ::-2])
        assert_allclose(result, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        "shape",
        [(0, 0), (3, 0, 0), (0, 2, 2)],
        ids=["(0, 0)", "(3, 0, 0)", "(0, 2, 2)"],
    )
    def test_inv_empty(self, shape):
        a = numpy.empty(shape)
        ia = dpnp.array(a)
        result = dpnp.linalg.inv(ia)
        expected = numpy.linalg.inv(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "matrix",
        [
            [[1, 2], [2, 4]],
            [[0, 0], [0, 0]],
            [[1, 1], [1, 1]],
            [[2, 4], [1, 2]],
            [[1, 2], [0, 0]],
            [[1, 0], [2, 0]],
        ],
        ids=[
            "Linearly dependent rows",
            "Zero matrix",
            "Identical rows",
            "Linearly dependent columns",
            "Zero row",
            "Zero column",
        ],
    )
    def test_inv_singular_matrix(self, matrix):
        a_np = numpy.array(matrix, dtype="float32")
        a_dp = dpnp.array(a_np)

        assert_raises(numpy.linalg.LinAlgError, numpy.linalg.inv, a_np)
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.inv, a_dp)

    def test_inv_singular_matrix_3D(self):
        a_np = numpy.array(
            [[[1, 2], [3, 4]], [[1, 2], [1, 2]], [[1, 3], [3, 1]]]
        )
        a_dp = dpnp.array(a_np)

        assert_raises(numpy.linalg.LinAlgError, numpy.linalg.inv, a_np)
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.inv, a_dp)

    def test_inv_errors(self):
        a_dp = dpnp.array([[1, 2], [2, 5]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.inv, a_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.inv, a_dp_ndim_1)

        # a is not square
        a_dp = dpnp.ones((2, 3))
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.inv, a_dp)


class TestLstsq:
    @pytest.mark.parametrize(
        "dtype, a_shape, b_shape",
        [
            (*t[:1], *t[1])
            for t in zip_params(
                get_all_dtypes(),
                [
                    ((2, 2), (2, 2)),
                    ((2, 2), (2, 3)),
                    ((2, 2), (2,)),
                    ((4, 2), (4, 2)),
                    ((4, 2), (4, 6)),
                    ((4, 2), (4,)),
                    ((2, 4), (2, 4)),
                    ((2, 4), (2, 6)),
                    ((2, 4), (2,)),
                ],
            )
        ],
    )
    def test_lstsq(self, a_shape, b_shape, dtype):
        a_np = numpy.random.rand(*a_shape).astype(dtype)
        b_np = numpy.random.rand(*b_shape).astype(dtype)

        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        result = dpnp.linalg.lstsq(a_dp, b_dp)
        # if rcond is not set, FutureWarning is given.
        # By default NumPy uses None for calculations
        expected = numpy.linalg.lstsq(a_np, b_np, rcond=None)

        for param_dp, param_np in zip(result, expected):
            assert_dtype_allclose(param_dp, param_np)

    @pytest.mark.parametrize(
        "b_dtype, a_dtype",
        # rotated, so that the dtypes differ
        zip_params(
            get_all_dtypes()[1:] + get_all_dtypes()[:1],
            get_all_dtypes(no_none=True),
        ),
    )
    def test_lstsq_diff_type(self, a_dtype, b_dtype):
        a_np = generate_random_numpy_array((2, 2), a_dtype)
        b_np = generate_random_numpy_array(2, b_dtype)
        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        # if rcond is not set, FutureWarning is given.
        # By default NumPy uses None for calculations
        expected = numpy.linalg.lstsq(a_np, b_np, rcond=None)
        result = dpnp.linalg.lstsq(a_dp, b_dp)

        for param_dp, param_np in zip(result, expected):
            assert_dtype_allclose(param_dp, param_np)

    @pytest.mark.parametrize(
        "dtype, m, n, nrhs",
        [
            (*t[:1], *t[1])
            for t in zip_params(
                get_all_dtypes(),
                [
                    (0, 4, 1),
                    (0, 4, 2),
                    (4, 0, 1),
                    (4, 0, 2),
                    (4, 2, 0),
                    (0, 0, 0),
                ],
            )
        ]
        + [(get_complex_dtypes()[-1], 4, 2, 0)],
    )
    def test_lstsq_empty(self, m, n, nrhs, dtype):
        a_np = numpy.arange(m * n).reshape(m, n).astype(dtype)
        b_np = numpy.ones((m, nrhs)).astype(dtype)

        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        result = dpnp.linalg.lstsq(a_dp, b_dp)
        # if rcond is not set, FutureWarning is given.
        # By default NumPy uses None for calculations
        expected = numpy.linalg.lstsq(a_np, b_np, rcond=None)

        for param_dp, param_np in zip(result, expected):
            assert_dtype_allclose(param_dp, param_np)

    def test_lstsq_errors(self):
        a_dp = dpnp.array([[1, 0.5], [0.5, 1]], dtype="float32")
        b_dp = dpnp.array(a_dp, dtype="float32")

        # diffetent queue
        a_queue = dpctl.SyclQueue()
        b_queue = dpctl.SyclQueue()
        a_dp_q = dpnp.array(a_dp, sycl_queue=a_queue)
        b_dp_q = dpnp.array(b_dp, sycl_queue=b_queue)
        assert_raises(ValueError, dpnp.linalg.lstsq, a_dp_q, b_dp_q)

        # unsupported type `a` and `b`
        a_np = dpnp.asnumpy(a_dp)
        b_np = dpnp.asnumpy(b_dp)
        assert_raises(TypeError, dpnp.linalg.lstsq, a_np, b_dp)
        assert_raises(TypeError, dpnp.linalg.lstsq, a_dp, b_np)

        # unsupported type `rcond`
        assert_raises(TypeError, dpnp.linalg.lstsq, a_dp, b_dp, [-1])


class TestLuFactor:
    @staticmethod
    def _apply_pivots_rows(A_dp, piv_dp):
        m = A_dp.shape[0]

        if m == 0 or piv_dp.size == 0:
            return A_dp

        rows = list(range(m))
        piv_np = dpnp.asnumpy(piv_dp)
        for i, r in enumerate(piv_np):
            if i != r:
                rows[i], rows[r] = rows[r], rows[i]

        rows = dpnp.asarray(rows)
        return A_dp[rows]

    @staticmethod
    def _make_nonsingular_np(shape, dtype, order):
        A = generate_random_numpy_array(shape, dtype, order)
        m, n = shape
        k = min(m, n)
        for i in range(k):
            off = numpy.sum(numpy.abs(A[i, :n])) - numpy.abs(A[i, i])
            A[i, i] = A.dtype.type(off + 1.0)
        return A

    @staticmethod
    def _split_lu(lu, m, n):
        L = dpnp.tril(lu, k=-1)
        dpnp.fill_diagonal(L, 1)
        L = L[:, : min(m, n)]
        U = dpnp.triu(lu)[: min(m, n), :]
        return L, U

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_bool=True),
            ["C", "F"],
            [(1, 1), (2, 2), (3, 3), (1, 5), (5, 1), (2, 5), (5, 2)],
        ),
    )
    def test_lu_factor(self, shape, order, dtype):
        a_np = self._make_nonsingular_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, check_finite=False, overwrite_a=False
        )

        # verify piv
        assert piv.shape == (min(shape),)
        assert piv.dtype == dpnp.int64
        if shape[0] > 0:
            assert int(dpnp.min(piv)) >= 0
            assert int(dpnp.max(piv)) < shape[0]

        m, n = shape
        L, U = self._split_lu(lu, m, n)
        LU = L @ U

        A_cast = a_dp.astype(LU.dtype, copy=False)
        PA = self._apply_pivots_rows(A_cast, piv)

        assert dpnp.allclose(LU, PA, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_overwrite_inplace(self, dtype):
        a_dp = dpnp.array([[4, 3], [6, 3]], dtype=dtype, order="F")
        a_dp_orig = a_dp.copy()
        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, overwrite_a=True, check_finite=False
        )

        assert lu is a_dp
        assert lu.data.ptr == a_dp.data.ptr
        assert lu.flags["F_CONTIGUOUS"] is True

        L, U = self._split_lu(lu, 2, 2)
        PA = self._apply_pivots_rows(a_dp_orig, piv)
        LU = L @ U

        assert dpnp.allclose(LU, PA, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_overwrite_copy(self, dtype):
        a_dp = dpnp.array([[4, 3], [6, 3]], dtype=dtype, order="C")
        a_dp_orig = a_dp.copy()
        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, overwrite_a=True, check_finite=False
        )

        assert lu is not a_dp
        assert lu.data.ptr != a_dp.data.ptr
        assert lu.flags["F_CONTIGUOUS"] is True

        L, U = self._split_lu(lu, 2, 2)
        PA = self._apply_pivots_rows(a_dp_orig, piv)
        LU = L @ U

        assert dpnp.allclose(LU, PA, rtol=1e-6, atol=1e-6)

    def test_overwrite_copy_special(self):
        # F-contig but dtype != res_type
        a1 = dpnp.array([[4, 3], [6, 3]], dtype=dpnp.int32, order="F")
        a1_orig = a1.copy()

        # F-contig, match dtype but read-only input
        a2 = dpnp.array(
            [[4, 3], [6, 3]], dtype=dpnp.default_float_type(), order="F"
        )
        a2_orig = a2.copy()
        a2.flags["WRITABLE"] = False

        for a_dp, a_orig in zip((a1, a2), (a1_orig, a2_orig)):
            lu, piv = dpnp.scipy.linalg.lu_factor(
                a_dp, overwrite_a=True, check_finite=False
            )

            assert lu is not a_dp
            assert lu.data.ptr != a_dp.data.ptr
            assert lu.flags["F_CONTIGUOUS"] is True

            L, U = self._split_lu(lu, 2, 2)
            PA = self._apply_pivots_rows(
                a_orig.astype(L.dtype, copy=False), piv
            )
            LU = L @ U
            assert dpnp.allclose(LU, PA, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("shape", [(0, 0), (0, 2), (2, 0)])
    def test_empty_inputs(self, shape):
        a_dp = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")
        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        assert lu.shape == shape
        assert piv.shape == (min(shape),)

    @pytest.mark.parametrize(
        "sl",
        [
            (slice(None, None, 2), slice(None, None, 2)),
            (slice(None, None, -1), slice(None, None, -1)),
        ],
    )
    def test_strided(self, sl):
        base = self._make_nonsingular_np((7, 7), dpnp.default_float_type(), "F")
        a_np = base[sl]
        a_dp = dpnp.array(a_np)

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        L, U = self._split_lu(lu, *a_dp.shape)
        PA = self._apply_pivots_rows(a_dp, piv)
        LU = L @ U

        assert dpnp.allclose(LU, PA, rtol=1e-6, atol=1e-6)

    def test_singular_matrix(self):
        a_dp = dpnp.array([[1.0, 2.0], [2.0, 4.0]])
        with pytest.warns(RuntimeWarning, match="Singular matrix"):
            dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)

    @pytest.mark.parametrize("bad", [numpy.inf, -numpy.inf, numpy.nan])
    def test_check_finite_raises(self, bad):
        a_dp = dpnp.array([[1.0, 2.0], [3.0, bad]], order="F")
        assert_raises(
            ValueError, dpnp.scipy.linalg.lu_factor, a_dp, check_finite=True
        )


class TestLuFactorBatched:
    @staticmethod
    def _apply_pivots_rows(A_dp, piv_dp):
        m = A_dp.shape[0]

        if m == 0 or piv_dp.size == 0:
            return A_dp

        rows = list(range(m))
        piv_np = dpnp.asnumpy(piv_dp)
        for i, r in enumerate(piv_np):
            if i != r:
                rows[i], rows[r] = rows[r], rows[i]

        rows = dpnp.asarray(rows)
        return A_dp[rows]

    @staticmethod
    def _make_nonsingular_nd_np(shape, dtype, order):
        A = generate_random_numpy_array(shape, dtype, order)
        m, n = shape[-2], shape[-1]
        k = min(m, n)
        A3 = A.reshape((-1, m, n))
        for B in A3:
            for i in range(k):
                off = numpy.sum(numpy.abs(B[i, :n])) - numpy.abs(B[i, i])
                B[i, i] = A.dtype.type(off + 1.0)

        A = A3.reshape(shape)
        # Ensure reshapes did not break memory order
        A = numpy.array(A, order=order)
        return A

    @staticmethod
    def _split_lu(lu, m, n):
        L = dpnp.tril(lu, k=-1)
        dpnp.fill_diagonal(L, 1)
        L = L[:, : min(m, n)]
        U = dpnp.triu(lu)[: min(m, n), :]
        return L, U

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_bool=True),
            ["C", "F"],
            [(2, 2, 2), (3, 4, 4), (2, 3, 5, 2), (4, 1, 3)],
        )
        + [(None, "F", (4, 1, 3))],
    )
    def test_lu_factor_batched(self, shape, order, dtype):
        a_np = self._make_nonsingular_nd_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, check_finite=False, overwrite_a=False
        )

        assert lu.shape == a_dp.shape
        m, n = shape[-2], shape[-1]
        assert piv.shape == (*shape[:-2], min(m, n))
        assert piv.dtype == dpnp.int64

        a_3d = a_dp.reshape((-1, m, n))
        lu_3d = lu.reshape((-1, m, n))
        piv_2d = piv.reshape((-1, min(m, n)))
        for i in range(a_3d.shape[0]):
            L, U = self._split_lu(lu_3d[i], m, n)
            A_cast = a_3d[i].astype(L.dtype, copy=False)
            PA = self._apply_pivots_rows(A_cast, piv_2d[i])
            assert dpnp.allclose(L @ U, PA, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "order, dtype", zip_params(["C", "F"], get_float_complex_dtypes())
    )
    def test_overwrite(self, dtype, order):
        a_np = self._make_nonsingular_nd_np((3, 2, 2), dtype, order)
        a_dp = dpnp.array(a_np, order=order)
        a_dp_orig = a_dp.copy()
        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, overwrite_a=True, check_finite=False
        )

        assert lu is not a_dp
        assert dpnp.allclose(a_dp, a_dp_orig)

        m = n = 2
        lu_3d = lu.reshape((-1, m, n))
        a_3d = a_dp.reshape((-1, m, n))
        piv_2d = piv.reshape((-1, min(m, n)))
        for i in range(a_3d.shape[0]):
            L, U = self._split_lu(lu_3d[i], m, n)
            A_cast = a_3d[i].astype(L.dtype, copy=False)
            PA = self._apply_pivots_rows(A_cast, piv_2d[i])
            assert dpnp.allclose(L @ U, PA, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "shape", [(0, 2, 2), (2, 0, 2), (2, 2, 0), (0, 0, 0)]
    )
    def test_empty_inputs(self, shape):
        a = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")

        lu, piv = dpnp.scipy.linalg.lu_factor(a, check_finite=False)
        assert lu.shape == shape
        m, n = shape[-2:]
        assert piv.shape == (*shape[:-2], min(m, n))

    def test_strided(self):
        a_np = self._make_nonsingular_nd_np(
            (5, 3, 3), dpnp.default_float_type(), "F"
        )
        a_dp = dpnp.array(a_np, order="F")
        a_stride = a_dp[::2]
        lu, piv = dpnp.scipy.linalg.lu_factor(a_stride, check_finite=False)
        for i in range(a_stride.shape[0]):
            L, U = self._split_lu(lu[i], 3, 3)
            PA = self._apply_pivots_rows(
                a_stride[i].astype(L.dtype, copy=False), piv[i]
            )
            assert dpnp.allclose(L @ U, PA, rtol=1e-6, atol=1e-6)

    def test_singular_matrix(self):
        a = dpnp.zeros((3, 2, 2), dtype=dpnp.default_float_type())
        a[0] = dpnp.array([[1.0, 2.0], [2.0, 4.0]])
        a[1] = dpnp.eye(2)
        a[2] = dpnp.array([[1.0, 1.0], [1.0, 1.0]])
        with pytest.warns(RuntimeWarning, match="Singular matrix"):
            dpnp.scipy.linalg.lu_factor(a, check_finite=False)

    def test_check_finite_raises(self):
        a = dpnp.ones((2, 3, 3), dtype=dpnp.default_float_type(), order="F")
        a[1, 0, 0] = dpnp.nan
        assert_raises(
            ValueError, dpnp.scipy.linalg.lu_factor, a, check_finite=True
        )


class TestLuSolve:
    @staticmethod
    def _make_nonsingular_np(shape, dtype, order):
        A = generate_random_numpy_array(shape, dtype, order)
        m, n = shape
        k = min(m, n)
        for i in range(k):
            off = numpy.sum(numpy.abs(A[i, :n])) - numpy.abs(A[i, i])
            A[i, i] = A.dtype.type(off + 1.0)
        return A

    @pytest.mark.parametrize(
        "dtype, order, rhs_cols, shape",
        zip_params(
            get_all_dtypes(no_bool=True, no_none=True),
            ["C", "F"],
            [None, 1, 3],
            [(1, 1), (2, 2), (3, 3), (5, 5)],
        ),
    )
    def test_lu_solve(self, shape, rhs_cols, order, dtype):
        a_np = self._make_nonsingular_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        n = shape[0]
        if rhs_cols is None:
            b_np = generate_random_numpy_array((n,), dtype, order)
        else:
            b_np = generate_random_numpy_array((n, rhs_cols), dtype, order)
        b_dp = dpnp.array(b_np, order=order)

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, trans=0, overwrite_b=False, check_finite=False
        )

        # check A @ x = b
        Ax = a_dp @ x
        assert dpnp.allclose(Ax, b_dp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "dtype, trans", zip_params(get_float_complex_dtypes(), [0, 1, 2])
    )
    def test_trans(self, trans, dtype):
        n = 4
        a_np = self._make_nonsingular_np((n, n), dtype, order="F")
        a_dp = dpnp.array(a_np, order="F")
        b_dp = dpnp.array(generate_random_numpy_array((n, 2), dtype, "F"))

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, trans=trans, overwrite_b=False, check_finite=False
        )

        if trans == 0:
            lhs = a_dp @ x
        elif trans == 1:
            lhs = a_dp.T @ x
        else:  # trans == 2
            lhs = a_dp.conj().T @ x

        assert dpnp.allclose(lhs, b_dp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_overwrite_inplace(self, dtype):
        a_dp = dpnp.array([[4, 3], [6, 3]], dtype=dtype, order="F")
        b_dp = dpnp.array([1, 0], dtype=dtype, order="F")
        b_orig = b_dp.copy()

        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, overwrite_a=False, check_finite=False
        )
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, trans=0, overwrite_b=True, check_finite=False
        )

        assert x is b_dp
        assert x.data.ptr == b_dp.data.ptr
        assert dpnp.allclose(a_dp @ x, b_orig, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_overwrite_copy_special(self, dtype):
        a_dp = dpnp.array([[4, 3], [6, 3]], dtype=dtype, order="F")
        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)

        # F-contig but dtype != res_type
        b1 = dpnp.array([1, 0], dtype=dpnp.int32, order="F")
        x1 = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b1, overwrite_b=True, check_finite=False
        )
        assert x1 is not b1
        assert x1.data.ptr != b1.data.ptr

        # F-contig, match dtype but read-only input
        b2 = dpnp.array([1, 0], dtype=dtype, order="F")
        b2.flags["WRITABLE"] = False
        x2 = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b2, overwrite_b=True, check_finite=False
        )
        assert x2 is not b2
        assert x2.data.ptr != b2.data.ptr

        for x in (x1, x2):
            assert dpnp.allclose(
                a_dp @ x,
                dpnp.array([1, 0], dtype=x.dtype),
                rtol=1e-6,
                atol=1e-6,
            )

    @pytest.mark.parametrize(
        "dtype_b, dtype_a",
        zip_params(
            get_all_dtypes(no_bool=True, no_none=True)[1:]
            + get_all_dtypes(no_bool=True, no_none=True)[:1],
            get_all_dtypes(no_bool=True, no_none=True),
        ),
    )
    def test_diff_type(self, dtype_a, dtype_b):
        a_np = self._make_nonsingular_np((3, 3), dtype_a, order="F")
        a_dp = dpnp.array(a_np, order="F")

        b_np = generate_random_numpy_array((3,), dtype_b, order="F")
        b_dp = dpnp.array(b_np, order="F")

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve((lu, piv), b_dp, check_finite=False)
        assert dpnp.allclose(
            a_dp @ x, b_dp.astype(x.dtype, copy=False), rtol=1e-5, atol=1e-5
        )

    def test_strided_rhs(self):
        n = 7
        a_np = self._make_nonsingular_np(
            (n, n), dpnp.default_float_type(), order="F"
        )
        a_dp = dpnp.array(a_np, order="F")

        rhs_full = (
            dpnp.arange(n * n, dtype=dpnp.default_float_type()).reshape(
                n, n, order="F"
            )
            + 1.0
        )
        b_dp = rhs_full[:, ::2][:, :3]

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, overwrite_b=False, check_finite=False
        )

        assert dpnp.allclose(a_dp @ x, b_dp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "b_shape",
        [
            (4,),
            (4, 1),
            (4, 3),
        ],
    )
    def test_broadcast_rhs(self, b_shape):
        dtype = dpnp.default_float_type()

        a_np = self._make_nonsingular_np((4, 4), dtype, order="F")
        a_dp = dpnp.array(a_np, order="F")

        b_np = generate_random_numpy_array(b_shape, dtype, order="F")
        b_dp = dpnp.array(b_np, order="F")

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, overwrite_b=False, check_finite=False
        )

        assert x.shape == b_dp.shape

        assert dpnp.allclose(a_dp @ x, b_dp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "b_shape, a_shape", zip_params([(0,), (0, 0), (0, 5)], [(0, 0), (5, 5)])
    )
    def test_empty_shapes(self, a_shape, b_shape):
        a_dp = dpnp.empty(a_shape, dtype=dpnp.default_float_type(), order="F")
        n = a_shape[0]

        if n > 0:
            dpnp.fill_diagonal(a_dp, a_dp.dtype.type(1.0))
        b_dp = dpnp.empty(b_shape, dtype=dpnp.default_float_type(), order="F")

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve((lu, piv), b_dp, check_finite=False)

        assert x.shape == b_shape

    @pytest.mark.parametrize("bad", [numpy.inf, -numpy.inf, numpy.nan])
    def test_check_finite_raises(self, bad):
        a_dp = dpnp.array([[1.0, 0.0], [0.0, 1.0]], order="F")
        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)

        b_bad = dpnp.array([1.0, bad], order="F")
        assert_raises(
            ValueError,
            dpnp.scipy.linalg.lu_solve,
            (lu, piv),
            b_bad,
            check_finite=True,
        )


class TestLuSolveBatched:
    @staticmethod
    def _make_nonsingular_nd_np(shape, dtype, order):
        A = generate_random_numpy_array(shape, dtype, order)
        n = shape[-1]
        A3 = A.reshape((-1, n, n))
        for B in A3:
            off = numpy.sum(numpy.abs(B), axis=1) - numpy.abs(numpy.diag(B))
            B[numpy.arange(n), numpy.arange(n)] = A.dtype.type(off + 1.0)
        A = A3.reshape(shape)
        # Ensure reshapes did not break memory order
        A = numpy.array(A, order=order)
        return A

    @staticmethod
    def _expected_x_shape(a_shape, b_shape):
        n = a_shape[-1]
        assert a_shape[-2] == n

        a_batch = a_shape[:-2]
        if len(b_shape) >= 2 and b_shape[-2] == n:
            # b : (..., n, nrhs)
            k = b_shape[-1]
            b_batch = b_shape[:-2]
            exp_batch = numpy.broadcast_shapes(a_batch, b_batch)
            return exp_batch + (n, k)
        else:
            # b : (..., n)
            assert b_shape[-1] == n, "b's last dim must equal n"
            b_batch = b_shape[:-1]
            exp_batch = numpy.broadcast_shapes(a_batch, b_batch)
            return exp_batch + (n,)

    @pytest.mark.parametrize(
        "dtype, order, a_shape, b_shape",
        [
            (*t[:2], *t[2])
            for t in zip_params(
                get_all_dtypes(no_bool=True, no_none=True),
                ["C", "F"],
                [
                    ((1, 2, 2), (2,)),
                    ((2, 4, 4), (4,)),
                    ((2, 4, 4), (4, 3)),
                    ((2, 4, 4), (2, 4, 4)),
                    ((2, 4, 4), (1, 4, 3)),
                    ((2, 4, 4), (2, 4, 2)),
                    ((2, 3, 4, 4), (1, 3, 4, 2)),
                    ((2, 3, 4, 4), (2, 1, 4, 2)),
                    ((3, 4, 4), (1, 1, 4, 2)),
                ],
            )
        ]
        + [
            (get_complex_dtypes()[-1], "C", (2, 3, 4, 4), (1, 3, 4, 2)),
            (get_complex_dtypes()[-1], "C", (3, 4, 4), (1, 1, 4, 2)),
            (get_complex_dtypes()[-1], "C", (1, 2, 2), (2,)),
        ],
    )
    def test_lu_solve_batched(self, a_shape, b_shape, dtype, order):
        a_np = self._make_nonsingular_nd_np(a_shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        b_np = generate_random_numpy_array(b_shape, dtype, order)
        b_dp = dpnp.array(b_np, order=order)

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, overwrite_b=True, check_finite=False
        )

        exp_shape = self._expected_x_shape(a_shape, b_shape)
        assert x.shape == exp_shape

        if b_dp.ndim > 1:
            Ax = a_dp @ x
        else:
            Ax = (a_dp @ x[..., None])[..., 0]
        b_exp = dpnp.broadcast_to(b_dp, exp_shape)
        assert dpnp.allclose(Ax, b_exp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "dtype, order, trans",
        zip_params(get_float_complex_dtypes(), ["C", "F"], [0, 1, 2])
        + [(dpnp.float32, "F", 2)],
    )
    def test_trans(self, trans, order, dtype):
        a_shape = (3, 4, 4)
        b_shape = (3, 4, 2)

        a_np = self._make_nonsingular_nd_np(a_shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)
        b_dp = dpnp.array(
            generate_random_numpy_array(b_shape, dtype, order), order=order
        )

        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, overwrite_a=False, check_finite=False
        )
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, trans=trans, overwrite_b=False, check_finite=False
        )

        if trans == 0:
            lhs = a_dp @ x
        elif trans == 1:
            lhs = dpnp.swapaxes(a_dp, -1, -2) @ x
        else:  # trans == 2
            lhs = dpnp.conj(dpnp.swapaxes(a_dp, -1, -2)) @ x

        assert dpnp.allclose(lhs, b_dp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "order, dtype", zip_params(["C", "F"], get_float_complex_dtypes())
    )
    def test_overwrite(self, dtype, order):
        a_np = self._make_nonsingular_nd_np((2, 4, 4), dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        lu, piv = dpnp.scipy.linalg.lu_factor(
            a_dp, overwrite_a=False, check_finite=False
        )

        b_dp = dpnp.array(
            generate_random_numpy_array((2, 4, 2), dtype, "F"), order="F"
        )
        b_dp_orig = b_dp.copy()
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, overwrite_b=True, check_finite=False
        )

        assert x is not b_dp
        assert dpnp.allclose(b_dp, b_dp_orig)

        assert dpnp.allclose(a_dp @ x, b_dp, rtol=1e-5, atol=1e-5)

    def test_strided(self):
        n, B = 4, 6
        a_np = self._make_nonsingular_nd_np(
            (B, n, n), dpnp.default_float_type(), "F"
        )
        a_dp = dpnp.array(a_np, order="F")

        a_stride = a_dp[::2]
        rhs_full = (
            dpnp.arange(B * n * 3, dtype=dpnp.default_float_type()).reshape(
                B, n, 3, order="F"
            )
            + 1.0
        )
        b_dp = rhs_full[::2, :, ::-1]

        lu, piv = dpnp.scipy.linalg.lu_factor(a_stride, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve(
            (lu, piv), b_dp, overwrite_b=False, check_finite=False
        )

        assert dpnp.allclose(a_stride @ x, b_dp, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "b_shape, dtype_b, dtype_a",
        zip_params(
            [(4, 2), (1, 4, 2), (2, 4, 2)],
            get_all_dtypes(no_bool=True, no_none=True)[1:]
            + get_all_dtypes(no_bool=True, no_none=True)[:1],
            get_all_dtypes(no_bool=True, no_none=True),
        ),
    )
    def test_diff_type(self, dtype_a, dtype_b, b_shape):
        B, n, k = 2, 4, 2
        a_np = self._make_nonsingular_nd_np((B, n, n), dtype_a, "F")
        a_dp = dpnp.array(a_np, order="F")

        b_np = generate_random_numpy_array(b_shape, dtype_b, "F")
        b_dp = dpnp.array(b_np, order="F")

        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve((lu, piv), b_dp, check_finite=False)

        exp_shape = (B, n, k)
        assert x.shape == exp_shape

        b_exp = dpnp.broadcast_to(b_dp, exp_shape)
        assert dpnp.allclose(
            a_dp @ x, b_exp.astype(x.dtype, copy=False), rtol=1e-5, atol=1e-5
        )

    @pytest.mark.parametrize(
        "a_shape, b_shape",
        [
            ((0, 3, 3), (0, 3)),
            ((2, 0, 0), (2, 0)),
            ((0, 0, 0), (0, 0)),
        ],
    )
    def test_empty_shapes(self, a_shape, b_shape):
        a = dpnp.empty(a_shape, dtype=dpnp.default_float_type(), order="F")
        b = dpnp.empty(b_shape, dtype=dpnp.default_float_type(), order="F")

        lu, piv = dpnp.scipy.linalg.lu_factor(a, check_finite=False)
        x = dpnp.scipy.linalg.lu_solve((lu, piv), b, check_finite=False)

        assert x.shape == b_shape

    def test_check_finite_raises(self):
        B, n = 2, 3
        a_np = self._make_nonsingular_nd_np(
            (B, n, n), dpnp.default_float_type(), "F"
        )
        a_dp = dpnp.array(a_np, order="F")
        lu, piv = dpnp.scipy.linalg.lu_factor(a_dp, check_finite=False)

        b_bad = dpnp.ones((B, n), dtype=dpnp.default_float_type(), order="F")
        b_bad[1, 0] = dpnp.nan
        assert_raises(
            ValueError,
            dpnp.scipy.linalg.lu_solve,
            (lu, piv),
            b_bad,
            check_finite=True,
        )

    @pytest.mark.parametrize(
        "a_shape, b_shape",
        [
            ((2, 4, 4), (2,)),
            ((2, 4, 4), (2, 4)),
            ((2, 4, 4), (4, 4, 2)),
            ((2, 4, 4), (2, 3, 4, 2)),
            ((2, 3, 4, 4), (3, 4)),
            ((2, 3, 4, 4), (2, 4)),
            ((2, 3, 4, 4), (2, 3, 5, 2)),
        ],
    )
    def test_invalid_shapes(self, a_shape, b_shape):
        dtype = dpnp.default_float_type()
        a = dpnp.array(
            self._make_nonsingular_nd_np(a_shape, dtype, "F"), order="F"
        )
        b = dpnp.array(
            generate_random_numpy_array(b_shape, dtype, "F"), order="F"
        )

        lu, piv = dpnp.scipy.linalg.lu_factor(a, check_finite=False)
        with pytest.raises(ValueError):
            dpnp.scipy.linalg.lu_solve((lu, piv), b, check_finite=False)


class TestLu:
    @staticmethod
    def _make_nonsingular_np(shape, dtype, order):
        A = generate_random_numpy_array(shape, dtype, order)
        m, n = shape
        k = min(m, n)
        for i in range(k):
            off = numpy.sum(numpy.abs(A[i, :n])) - numpy.abs(A[i, i])
            A[i, i] = A.dtype.type(off + 1.0)
        return A

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_none=True, no_bool=True),
            ["C", "F"],
            [(1, 1), (2, 2), (3, 3), (1, 5), (5, 1), (2, 5), (5, 2)],
        ),
    )
    def test_lu_default(self, shape, order, dtype):
        a_np = self._make_nonsingular_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        P, L, U = dpnp.scipy.linalg.lu(a_dp)

        m, n = shape
        k = min(m, n)
        assert P.shape == (m, m)
        assert L.shape == (m, k)
        assert U.shape == (k, n)

        A_cast = a_dp.astype(L.dtype, copy=False)
        A_rec = P @ L @ U
        assert dpnp.allclose(A_rec, A_cast, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_none=True, no_bool=True),
            ["C", "F"],
            [(1, 1), (2, 2), (3, 3), (1, 5), (5, 1), (2, 5), (5, 2)],
        ),
    )
    def test_lu_permute_l(self, shape, order, dtype):
        a_np = self._make_nonsingular_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        PL, U = dpnp.scipy.linalg.lu(a_dp, permute_l=True)

        m, n = shape
        k = min(m, n)
        assert PL.shape == (m, k)
        assert U.shape == (k, n)

        A_cast = a_dp.astype(PL.dtype, copy=False)
        A_rec = PL @ U
        assert dpnp.allclose(A_rec, A_cast, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_none=True, no_bool=True),
            ["C", "F"],
            [(1, 1), (2, 2), (3, 3), (1, 5), (5, 1), (2, 5), (5, 2)],
        ),
    )
    def test_lu_p_indices(self, shape, order, dtype):
        a_np = self._make_nonsingular_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        p, L, U = dpnp.scipy.linalg.lu(a_dp, p_indices=True)

        m, n = shape
        k = min(m, n)
        assert p.shape == (m,)
        assert L.shape == (m, k)
        assert U.shape == (k, n)
        assert dpnp.issubdtype(p.dtype, dpnp.integer)

        A_rec = L[p] @ U
        A_cast = a_dp.astype(L.dtype, copy=False)
        assert dpnp.allclose(A_rec, A_cast, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("in_dtype", get_float_complex_dtypes())
    def test_p_matrix_dtype(self, in_dtype):
        expected_p_dtype = numpy.dtype(in_dtype).char.lower()

        a_np = self._make_nonsingular_np((4, 4), in_dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        P, L, U = dpnp.scipy.linalg.lu(a_dp)

        assert P.dtype == expected_p_dtype
        assert dpnp.issubdtype(P.dtype, dpnp.floating)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_p_indices_dtype(self, dtype):
        a_np = self._make_nonsingular_np((4, 4), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        p, _, _ = dpnp.scipy.linalg.lu(a_dp, p_indices=True)
        assert dpnp.issubdtype(p.dtype, dpnp.integer)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_l_structure(self, dtype):
        a_np = self._make_nonsingular_np((5, 5), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        _, L, _ = dpnp.scipy.linalg.lu(a_dp)
        L_np = dpnp.asnumpy(L)

        # unit diagonal
        diag_abs = numpy.abs(numpy.diag(L_np))
        assert_allclose(diag_abs, numpy.ones(5, dtype=diag_abs.dtype))
        # lower triangular
        assert_allclose(numpy.triu(L_np, 1), numpy.zeros_like(L_np))

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_u_upper_triangular(self, dtype):
        a_np = self._make_nonsingular_np((5, 5), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        _, _, U = dpnp.scipy.linalg.lu(a_dp)
        U_np = dpnp.asnumpy(U)
        assert_allclose(numpy.tril(U_np, -1), numpy.zeros_like(U_np))

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_p_is_permutation(self, dtype):
        a_np = self._make_nonsingular_np((5, 5), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        P, _, _ = dpnp.scipy.linalg.lu(a_dp)
        P_np = dpnp.asnumpy(P)

        assert_allclose(P_np.sum(axis=0), numpy.ones(5, dtype=P_np.dtype))
        assert_allclose(P_np.sum(axis=1), numpy.ones(5, dtype=P_np.dtype))
        assert_allclose(
            P_np.T @ P_np, numpy.eye(5, dtype=P_np.dtype), atol=1e-15
        )

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_modes_consistency(self, dtype):
        a_np = self._make_nonsingular_np((5, 5), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")

        P, L, U = dpnp.scipy.linalg.lu(a_dp)
        PL, U2 = dpnp.scipy.linalg.lu(a_dp, permute_l=True)
        p, L3, U3 = dpnp.scipy.linalg.lu(a_dp, p_indices=True)

        A_cast = a_dp.astype(L.dtype, copy=False)
        A1 = P @ L @ U
        A2 = PL @ U2
        p_np = dpnp.asnumpy(p)
        A3_np = dpnp.asnumpy(L3)[p_np] @ dpnp.asnumpy(U3)

        assert dpnp.allclose(A1, A_cast, rtol=1e-6, atol=1e-6)
        assert dpnp.allclose(A2, A_cast, rtol=1e-6, atol=1e-6)
        assert_allclose(A3_np, dpnp.asnumpy(A_cast), rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_p_times_l_equals_pl(self, dtype):
        a_np = self._make_nonsingular_np((5, 5), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        P, L, _ = dpnp.scipy.linalg.lu(a_dp)
        PL, _ = dpnp.scipy.linalg.lu(a_dp, permute_l=True)
        assert dpnp.allclose(P @ L, PL, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_p_indices_to_matrix(self, dtype):
        a_np = self._make_nonsingular_np((5, 5), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")
        P, _, _ = dpnp.scipy.linalg.lu(a_dp)
        p, _, _ = dpnp.scipy.linalg.lu(a_dp, p_indices=True)
        P_from_idx = dpnp.eye(5, dtype=P.dtype)[p]
        assert dpnp.allclose(P_from_idx, P, rtol=1e-15, atol=1e-15)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_overwrite_a_false(self, dtype):
        a_dp = dpnp.array([[4, 3], [6, 3]], dtype=dtype, order="F")
        a_dp_orig = a_dp.copy()
        dpnp.scipy.linalg.lu(a_dp, overwrite_a=False)
        assert dpnp.allclose(a_dp, a_dp_orig)

    @pytest.mark.parametrize("shape", [(0, 0), (0, 2), (2, 0)])
    def test_empty_inputs(self, shape):
        a_dp = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")
        P, L, U = dpnp.scipy.linalg.lu(a_dp)
        m, n = shape
        k = min(m, n)
        assert P.shape == (m, m)
        assert L.shape == (m, k)
        assert U.shape == (k, n)

    @pytest.mark.parametrize("shape", [(0, 0), (0, 2), (2, 0)])
    def test_empty_permute_l(self, shape):
        a_dp = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")
        PL, U = dpnp.scipy.linalg.lu(a_dp, permute_l=True)
        m, n = shape
        k = min(m, n)
        assert PL.shape == (m, k)
        assert U.shape == (k, n)

    @pytest.mark.parametrize("shape", [(0, 0), (0, 2), (2, 0)])
    def test_empty_p_indices(self, shape):
        a_dp = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")
        p, L, U = dpnp.scipy.linalg.lu(a_dp, p_indices=True)
        m, n = shape
        k = min(m, n)
        assert p.shape == (m,)
        assert L.shape == (m, k)
        assert U.shape == (k, n)

    @pytest.mark.parametrize(
        "sl",
        [
            (slice(None, None, 2), slice(None, None, 2)),
            (slice(None, None, -1), slice(None, None, -1)),
        ],
    )
    def test_strided(self, sl):
        base = self._make_nonsingular_np((7, 7), dpnp.default_float_type(), "F")
        a_np = base[sl]
        a_dp = dpnp.array(a_np)

        P, L, U = dpnp.scipy.linalg.lu(a_dp)
        A_rec = P @ L @ U
        assert dpnp.allclose(A_rec, a_dp, rtol=1e-6, atol=1e-6)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_singular_matrix(self):
        a_np = numpy.array([[1.0, 2.0], [2.0, 4.0]])
        a_dp = dpnp.array(a_np)
        P, L, U = dpnp.scipy.linalg.lu(a_dp)
        A_rec = dpnp.asnumpy(P @ L @ U)
        assert_allclose(A_rec, a_np, atol=1e-12)

    def test_identity_matrix(self):
        n = 4
        I_dp = dpnp.eye(n, dtype=dpnp.default_float_type())
        P, L, U = dpnp.scipy.linalg.lu(I_dp)
        I_np = numpy.eye(n)
        assert_allclose(dpnp.asnumpy(P), I_np, atol=1e-15)
        assert_allclose(dpnp.asnumpy(L), I_np, atol=1e-15)
        assert_allclose(dpnp.asnumpy(U), I_np, atol=1e-15)

    def test_1d_input_raises(self):
        a_dp = dpnp.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            dpnp.scipy.linalg.lu(a_dp)

    @pytest.mark.parametrize("bad", [numpy.inf, -numpy.inf, numpy.nan])
    def test_check_finite_raises(self, bad):
        a_dp = dpnp.array([[1.0, 2.0], [3.0, bad]], order="F")
        assert_raises(ValueError, dpnp.scipy.linalg.lu, a_dp, check_finite=True)

    @pytest.mark.parametrize("bad", [numpy.inf, -numpy.inf, numpy.nan])
    def test_check_finite_raises_scalar(self, bad):
        # Covers the 1x1 scalar fast path in dpnp_lu
        a_dp = dpnp.array([[bad]])
        assert_raises(ValueError, dpnp.scipy.linalg.lu, a_dp, check_finite=True)

    def test_check_finite_disabled(self):
        a_dp = dpnp.array([[1.0, numpy.nan], [3.0, 4.0]])
        result = dpnp.scipy.linalg.lu(a_dp, check_finite=False)
        assert len(result) == 3


class TestLuBatched:
    @staticmethod
    def _make_nonsingular_nd_np(shape, dtype, order):
        A = generate_random_numpy_array(shape, dtype, order)
        m, n = shape[-2], shape[-1]
        k = min(m, n)
        A3 = A.reshape((-1, m, n))
        for B in A3:
            for i in range(k):
                off = numpy.sum(numpy.abs(B[i, :n])) - numpy.abs(B[i, i])
                B[i, i] = A.dtype.type(off + 1.0)
        A = A3.reshape(shape)
        A = numpy.array(A, order=order)
        return A

    @staticmethod
    def _reconstruct_p_indices(p, L, U):
        """Reconstruct A from (p, L, U) for batched p_indices mode."""
        idx = dpnp.expand_dims(p, axis=-1)
        idx = dpnp.broadcast_to(idx, L.shape).copy()
        PL = dpnp.take_along_axis(L, idx, axis=-2)
        return PL @ U

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_bool=True),
            ["C", "F"],
            [(2, 2, 2), (3, 4, 4), (2, 3, 5, 2), (4, 1, 3)],
        ),
    )
    def test_lu_default_batched(self, shape, order, dtype):
        a_np = self._make_nonsingular_nd_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        P, L, U = dpnp.scipy.linalg.lu(a_dp)

        m, n = shape[-2], shape[-1]
        k = min(m, n)
        assert P.shape == (*shape[:-2], m, m)
        assert L.shape == (*shape[:-2], m, k)
        assert U.shape == (*shape[:-2], k, n)

        A_cast = a_dp.astype(L.dtype, copy=False)
        A_rec = P @ L @ U
        assert dpnp.allclose(A_rec, A_cast, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_bool=True),
            ["C", "F"],
            [(2, 2, 2), (3, 4, 4), (2, 3, 5, 2), (4, 1, 3)],
        ),
    )
    def test_lu_permute_l_batched(self, shape, order, dtype):
        a_np = self._make_nonsingular_nd_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        PL, U = dpnp.scipy.linalg.lu(a_dp, permute_l=True)

        m, n = shape[-2], shape[-1]
        k = min(m, n)
        assert PL.shape == (*shape[:-2], m, k)
        assert U.shape == (*shape[:-2], k, n)

        A_cast = a_dp.astype(PL.dtype, copy=False)
        A_rec = PL @ U
        assert dpnp.allclose(A_rec, A_cast, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "dtype, order, shape",
        zip_params(
            get_all_dtypes(no_bool=True),
            ["C", "F"],
            [(2, 2, 2), (3, 4, 4), (2, 3, 5, 2), (4, 1, 3)],
        ),
    )
    def test_lu_p_indices_batched(self, shape, order, dtype):
        a_np = self._make_nonsingular_nd_np(shape, dtype, order)
        a_dp = dpnp.array(a_np, order=order)

        p, L, U = dpnp.scipy.linalg.lu(a_dp, p_indices=True)

        m, n = shape[-2], shape[-1]
        k = min(m, n)
        assert p.shape == (*shape[:-2], m)
        assert L.shape == (*shape[:-2], m, k)
        assert U.shape == (*shape[:-2], k, n)
        assert dpnp.issubdtype(p.dtype, dpnp.integer)

        A_cast = a_dp.astype(L.dtype, copy=False)
        A_rec = self._reconstruct_p_indices(p, L, U)
        assert dpnp.allclose(A_rec, A_cast, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "order, dtype", zip_params(["C", "F"], get_float_complex_dtypes())
    )
    def test_overwrite_a(self, dtype, order):
        a_np = self._make_nonsingular_nd_np((3, 2, 2), dtype, order)
        a_dp = dpnp.array(a_np, order=order)
        a_dp_orig = a_dp.copy()

        dpnp.scipy.linalg.lu(a_dp, overwrite_a=False)
        assert dpnp.allclose(a_dp, a_dp_orig)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_modes_consistency_batched(self, dtype):
        a_np = self._make_nonsingular_nd_np((3, 4, 4), dtype, "F")
        a_dp = dpnp.array(a_np, order="F")

        P, L, U = dpnp.scipy.linalg.lu(a_dp)
        PL, U2 = dpnp.scipy.linalg.lu(a_dp, permute_l=True)
        p, L3, U3 = dpnp.scipy.linalg.lu(a_dp, p_indices=True)

        A1 = P @ L @ U
        A2 = PL @ U2
        A3 = self._reconstruct_p_indices(p, L3, U3)

        A_cast2 = a_dp.astype(L.dtype, copy=False)
        assert dpnp.allclose(A1, A_cast2, rtol=1e-6, atol=1e-6)
        assert dpnp.allclose(A2, A_cast2, rtol=1e-6, atol=1e-6)
        assert dpnp.allclose(A3, A_cast2, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize(
        "shape", [(0, 2, 2), (2, 0, 2), (2, 2, 0), (0, 0, 0)]
    )
    def test_empty_inputs(self, shape):
        a = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")

        P, L, U = dpnp.scipy.linalg.lu(a)
        m, n = shape[-2:]
        k = min(m, n)
        assert P.shape == (*shape[:-2], m, m)
        assert L.shape == (*shape[:-2], m, k)
        assert U.shape == (*shape[:-2], k, n)

    @pytest.mark.parametrize(
        "shape", [(0, 2, 2), (2, 0, 2), (2, 2, 0), (0, 0, 0)]
    )
    def test_empty_permute_l(self, shape):
        a = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")

        PL, U = dpnp.scipy.linalg.lu(a, permute_l=True)
        m, n = shape[-2:]
        k = min(m, n)
        assert PL.shape == (*shape[:-2], m, k)
        assert U.shape == (*shape[:-2], k, n)

    @pytest.mark.parametrize(
        "shape", [(0, 2, 2), (2, 0, 2), (2, 2, 0), (0, 0, 0)]
    )
    def test_empty_p_indices(self, shape):
        a = dpnp.empty(shape, dtype=dpnp.default_float_type(), order="F")

        p, L, U = dpnp.scipy.linalg.lu(a, p_indices=True)
        m, n = shape[-2:]
        k = min(m, n)
        assert p.shape == (*shape[:-2], m)
        assert L.shape == (*shape[:-2], m, k)
        assert U.shape == (*shape[:-2], k, n)

    def test_strided(self):
        a_np = self._make_nonsingular_nd_np(
            (5, 3, 3), dpnp.default_float_type(), "F"
        )
        a_dp = dpnp.array(a_np, order="F")
        a_stride = a_dp[::2]

        P, L, U = dpnp.scipy.linalg.lu(a_stride)
        for i in range(a_stride.shape[0]):
            A_rec = dpnp.asnumpy(P[i] @ L[i] @ U[i])
            A_orig = dpnp.asnumpy(a_stride[i].astype(L.dtype, copy=False))
            assert_allclose(A_rec, A_orig, rtol=1e-6, atol=1e-6)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_singular_matrix(self):
        a = dpnp.zeros((3, 2, 2), dtype=dpnp.default_float_type())
        a[0] = dpnp.array([[1.0, 2.0], [2.0, 4.0]])
        a[1] = dpnp.eye(2)
        a[2] = dpnp.array([[1.0, 1.0], [1.0, 1.0]])

        P, L, U = dpnp.scipy.linalg.lu(a)
        A_rec = P @ L @ U
        assert dpnp.allclose(A_rec, a, rtol=1e-6, atol=1e-6)

    def test_check_finite_raises(self):
        a = dpnp.ones((2, 3, 3), dtype=dpnp.default_float_type(), order="F")
        a[1, 0, 0] = dpnp.nan
        assert_raises(ValueError, dpnp.scipy.linalg.lu, a, check_finite=True)


class TestMatrixPower:
    @pytest.mark.parametrize(
        "dtype, data, power",
        [
            (*t[:1], *t[1])
            for t in zip_params(
                get_all_dtypes(),
                [
                    (
                        numpy.block(
                            [
                                [numpy.eye(2), numpy.zeros((2, 2))],
                                [numpy.zeros((2, 2)), numpy.eye(2) * 2],
                            ]
                        ),
                        3,
                    ),  # Block-diagonal matrix
                    (
                        numpy.eye(3, k=1) + numpy.eye(3),
                        3,
                    ),  # Non-diagonal matrix
                    (
                        numpy.eye(3, k=1) + numpy.eye(3),
                        -3,
                    ),  # Inverse of non-diagonal matrix
                ],
            )
        ],
    )
    def test_matrix_power(self, data, power, dtype):
        a = data.astype(dtype)
        a_dp = dpnp.array(a)

        result = dpnp.linalg.matrix_power(a_dp, power)
        expected = numpy.linalg.matrix_power(a, power)

        assert_dtype_allclose(result, expected)

    def test_matrix_power_errors(self):
        a_dp = dpnp.eye(4, dtype="float32")

        # unsupported type `a`
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.matrix_power, a_np, 2)

        # unsupported type `power`
        assert_raises(TypeError, dpnp.linalg.matrix_power, a_dp, 1.5)
        assert_raises(TypeError, dpnp.linalg.matrix_power, a_dp, [2])

        # not invertible
        noninv = dpnp.array([[1, 0], [0, 0]])
        assert_raises(
            dpnp.linalg.LinAlgError, dpnp.linalg.matrix_power, noninv, -1
        )


class TestMatrixRank:
    @pytest.mark.parametrize(
        "data, dtype",
        zip_params(
            [
                numpy.eye(4),
                numpy.diag([1, 1, 1, 0]),
                numpy.zeros((4, 4)),
                numpy.array([1, 0, 0, 0]),
                numpy.zeros((4,)),
                numpy.array(1),
            ],
            get_all_dtypes(no_none=True),
        ),
    )
    def test_basic(self, data, dtype):
        a = data.astype(dtype)
        a_dp = dpnp.array(a)

        np_rank = numpy.linalg.matrix_rank(a)
        dp_rank = dpnp.linalg.matrix_rank(a_dp)
        assert dp_rank.asnumpy() == np_rank

    @pytest.mark.parametrize(
        "data, dtype",
        zip_params(
            [
                numpy.eye(4),
                numpy.ones((4, 4)),
                numpy.zeros((4, 4)),
                numpy.diag([1, 1, 1, 0]),
            ],
            get_all_dtypes(no_none=True),
        ),
    )
    def test_hermitian(self, data, dtype):
        a = data.astype(dtype)
        a_dp = dpnp.array(a)

        np_rank = numpy.linalg.matrix_rank(a, hermitian=True)
        dp_rank = dpnp.linalg.matrix_rank(a_dp, hermitian=True)
        assert dp_rank.asnumpy() == np_rank

    @pytest.mark.parametrize(
        "high_tol, low_tol",
        [
            (0.99e-6, 1.01e-6),
            (numpy.array(0.99e-6), numpy.array(1.01e-6)),
            (numpy.array([0.99e-6]), numpy.array([1.01e-6])),
        ],
        ids=["float", "0-D array", "1-D array"],
    )
    def test_tolerance(self, high_tol, low_tol):
        a = numpy.eye(4)
        a[-1, -1] = 1e-6
        a_dp = dpnp.array(a)

        if isinstance(high_tol, numpy.ndarray):
            dp_high_tol = dpnp.array(
                high_tol, usm_type=a_dp.usm_type, sycl_queue=a_dp.sycl_queue
            )
            dp_low_tol = dpnp.array(
                low_tol, usm_type=a_dp.usm_type, sycl_queue=a_dp.sycl_queue
            )
        else:
            dp_high_tol = high_tol
            dp_low_tol = low_tol

        np_rank_high_tol = numpy.linalg.matrix_rank(
            a, hermitian=True, tol=high_tol
        )
        dp_rank_high_tol = dpnp.linalg.matrix_rank(
            a_dp, hermitian=True, tol=dp_high_tol
        )
        assert dp_rank_high_tol.asnumpy() == np_rank_high_tol

        np_rank_low_tol = numpy.linalg.matrix_rank(
            a, hermitian=True, tol=low_tol
        )
        dp_rank_low_tol = dpnp.linalg.matrix_rank(
            a_dp, hermitian=True, tol=dp_low_tol
        )
        assert dp_rank_low_tol.asnumpy() == np_rank_low_tol

    # rtol kwarg was added in numpy 2.0
    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize(
        "tol",
        [0.99e-6, numpy.array(1.01e-6), numpy.ones(4) * [0.99e-6]],
        ids=["float", "0-D array", "1-D array"],
    )
    def test_tol(self, tol):
        a = numpy.zeros((4, 3, 2))
        a_dp = dpnp.array(a)

        if isinstance(tol, numpy.ndarray):
            dp_tol = dpnp.array(
                tol, usm_type=a_dp.usm_type, sycl_queue=a_dp.sycl_queue
            )
        else:
            dp_tol = tol

        expected = numpy.linalg.matrix_rank(a, rtol=tol)
        result = dpnp.linalg.matrix_rank(a_dp, rtol=dp_tol)
        assert_dtype_allclose(result, expected)

        expected = numpy.linalg.matrix_rank(a, tol=tol)
        result = dpnp.linalg.matrix_rank(a_dp, tol=dp_tol)
        assert_dtype_allclose(result, expected)

    def test_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 4]], dtype="float32")

        # unsupported type `a`
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.matrix_rank, a_np)

        # unsupported type `tol`
        tol = numpy.array(0.5, dtype="float32")
        assert_raises(TypeError, dpnp.linalg.matrix_rank, a_dp, tol)
        assert_raises(TypeError, dpnp.linalg.matrix_rank, a_dp, [0.5])

        # diffetent queue
        a_queue = dpctl.SyclQueue()
        tol_queue = dpctl.SyclQueue()
        a_dp_q = dpnp.array(a_dp, sycl_queue=a_queue)
        tol_dp_q = dpnp.array([0.5], dtype="float32", sycl_queue=tol_queue)
        assert_raises(
            ExecutionPlacementError,
            dpnp.linalg.matrix_rank,
            a_dp_q,
            tol_dp_q,
        )

        # both tol and rtol are given
        assert_raises(
            ValueError, dpnp.linalg.matrix_rank, a_dp, tol=1e-06, rtol=1e-04
        )

    @testing.with_requires("numpy>=2.4.5")
    @pytest.mark.parametrize(
        "shape",
        [
            (0, 0),
            (0, 5),
            (5, 0),
            (0, 5, 5),
            (3, 0, 5),
            (2, 0, 0),
            (2, 5, 0),
            (2, 3, 0, 4),
        ],
    )
    def test_empty(self, shape):
        a = numpy.zeros(shape)
        ia = dpnp.array(a)

        result = dpnp.linalg.matrix_rank(ia)
        expected = numpy.linalg.matrix_rank(a)
        assert_array_equal(result, expected, strict=True)

        # Also test with hermitian=True
        if len(shape) >= 2 and shape[-2] == shape[-1]:
            result = dpnp.linalg.matrix_rank(ia, hermitian=True)
            assert_array_equal(result, expected, strict=True)


# numpy.linalg.matrix_transpose() is available since numpy >= 2.0
@testing.with_requires("numpy>=2.0")
# dpnp.linalg.matrix_transpose() calls dpnp.matrix_transpose()
# 1 test to increase code coverage
def test_matrix_transpose():
    a = numpy.arange(6).reshape((2, 3))
    a_dp = dpnp.array(a)

    expected = numpy.linalg.matrix_transpose(a)
    result = dpnp.linalg.matrix_transpose(a_dp)

    assert_allclose(result, expected)

    with assert_raises_regex(
        ValueError, "array must be at least 2-dimensional"
    ):
        dpnp.linalg.matrix_transpose(a_dp[:, 0])


class TestNorm:
    @pytest.mark.usefixtures("suppress_divide_numpy_warnings")
    @pytest.mark.parametrize(
        "keepdims, axis, ord, shape",
        zip_params(
            [True, False],
            [0, None],
            [None, -2, -1, 0, 1, 2, 3],
            [(0,), (5, 0), (2, 0, 3)],
        ),
    )
    def test_empty(self, shape, ord, axis, keepdims):
        a = numpy.empty(shape)
        ia = dpnp.array(a)
        kwarg = {"ord": ord, "axis": axis, "keepdims": keepdims}

        if axis is None and a.ndim > 1 and ord in [0, 3]:
            # Invalid norm order for matrices (a.ndim == 2) or
            # Improper number of dimensions to norm (a.ndim>2)
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        elif axis is None and a.ndim > 2 and ord is not None:
            # Improper number of dimensions to norm
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        elif (
            axis is None
            and ord is not None
            and a.ndim != 1
            and a.shape[-1] == 0
        ):
            if ord in [-2, -1, 0, 3]:
                # reduction cannot be performed over zero-size axes
                assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
                assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
            else:
                if numpy_version() >= "2.3.0":
                    result = dpnp.linalg.norm(ia, **kwarg)
                    expected = numpy.linalg.norm(a, **kwarg)
                    assert_dtype_allclose(result, expected)
                else:
                    assert_equal(
                        dpnp.linalg.norm(ia, **kwarg), 0.0, strict=False
                    )
        else:
            result = dpnp.linalg.norm(ia, **kwarg)
            expected = numpy.linalg.norm(a, **kwarg)
            assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "axis, ord",
        zip_params([0, None], [None, -dpnp.inf, -2, -1, 0, 1, 2, 3, dpnp.inf])
        + [(0, -1)],
    )
    def test_0D(self, ord, axis):
        a = numpy.array(2)
        ia = dpnp.array(a)
        if axis is None and ord is not None:
            # Improper number of dimensions to norm
            assert_raises(ValueError, dpnp.linalg.norm, ia, ord=ord, axis=axis)
            assert_raises(ValueError, numpy.linalg.norm, a, ord=ord, axis=axis)
        elif axis is not None:
            assert_raises(IndexError, dpnp.linalg.norm, ia, ord=ord, axis=axis)
            assert_raises(AxisError, numpy.linalg.norm, a, ord=ord, axis=axis)
        else:
            result = dpnp.linalg.norm(ia, ord=ord, axis=axis)
            expected = numpy.linalg.norm(a, ord=ord, axis=axis)
            assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures("suppress_divide_numpy_warnings")
    @pytest.mark.parametrize(
        "keepdims, axis, ord, dtype",
        zip_params(
            [True, False],
            [0, None],
            [None, -dpnp.inf, -2, -1, 0, 1, 2, 3.5, dpnp.inf],
            get_all_dtypes(no_none=True),
        )
        + [(True, None, None, dpnp.float32)],
    )
    def test_1D(self, dtype, ord, axis, keepdims):
        a = generate_random_numpy_array(10, dtype)
        ia = dpnp.array(a)

        result = dpnp.linalg.norm(ia, ord=ord, axis=axis, keepdims=keepdims)
        expected = numpy.linalg.norm(a, ord=ord, axis=axis, keepdims=keepdims)
        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures("suppress_divide_numpy_warnings")
    @pytest.mark.parametrize(
        "keepdims, axis, ord, dtype",
        zip_params(
            [True, False],
            [0, 1, (1, 0), None],
            [None, -dpnp.inf, -2, -1, 1, 2, 3, dpnp.inf, "fro", "nuc"],
            get_all_dtypes(no_none=True),
        )
        + [
            (False, (1, 0), -dpnp.inf, dpnp.bool),
            (False, (1, 0), 1, dpnp.bool),
            (True, (1, 0), dpnp.inf, dpnp.float32),
            (False, (1, 0), -1, dpnp.complex64),
        ],
    )
    def test_2D(self, dtype, ord, axis, keepdims):
        a = generate_random_numpy_array((3, 5), dtype)
        ia = dpnp.array(a)
        kwarg = {"ord": ord, "axis": axis, "keepdims": keepdims}

        if (axis in [-1, 0, 1] and ord in ["nuc", "fro"]) or (
            (isinstance(axis, tuple) or axis is None) and ord == 3
        ):
            # Invalid norm order for vectors
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        else:
            result = dpnp.linalg.norm(ia, **kwarg)
            expected = numpy.linalg.norm(a, **kwarg)
            assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures("suppress_divide_numpy_warnings")
    @pytest.mark.parametrize(
        "keepdims, axis, ord, dtype",
        zip_params(
            [True, False],
            [-1, 0, 1, (0, 1), (-1, -2), None],
            [None, -dpnp.inf, -2, -1, 1, 2, 3, dpnp.inf, "fro", "nuc"],
            get_all_dtypes(no_none=True),
        )
        + [
            (True, (0, 1), -2, get_complex_dtypes()[-1]),
            (True, None, None, dpnp.float32),
        ],
    )
    def test_ND(self, dtype, ord, axis, keepdims):
        a = generate_random_numpy_array((2, 3, 4, 5), dtype)
        ia = dpnp.array(a)
        kwarg = {"ord": ord, "axis": axis, "keepdims": keepdims}

        if (axis in [-1, 0, 1] and ord in ["nuc", "fro"]) or (
            isinstance(axis, tuple) and ord == 3
        ):
            # Invalid norm order for vectors
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        elif axis is None and ord is not None:
            # Improper number of dimensions to norm
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        else:
            result = dpnp.linalg.norm(ia, **kwarg)
            expected = numpy.linalg.norm(a, **kwarg)
            assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures("suppress_divide_numpy_warnings")
    @pytest.mark.parametrize(
        "keepdims, axis, ord, dtype",
        zip_params(
            [True, False],
            [-1, 0, 1, (0, 1), (-2, -1), None],
            [None, -dpnp.inf, -2, -1, 1, 2, 3, dpnp.inf, "fro", "nuc"],
            get_all_dtypes(no_none=True),
        )
        + [
            (False, (-2, -1), -1, dpnp.bool),
            (False, (0, 1), -2, dpnp.float32),
            (False, -1, dpnp.inf, get_complex_dtypes()[-1]),
            (True, (0, 1), -2, dpnp.complex64),
            (True, None, None, dpnp.float32),
        ],
    )
    def test_usm_ndarray(self, dtype, ord, axis, keepdims):
        a = generate_random_numpy_array((2, 3, 4, 5), dtype)
        ia = dpt.asarray(a)
        kwarg = {"ord": ord, "axis": axis, "keepdims": keepdims}

        if (axis in [-1, 0, 1] and ord in ["nuc", "fro"]) or (
            isinstance(axis, tuple) and ord == 3
        ):
            # Invalid norm order for vectors
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        elif axis is None and ord is not None:
            # Improper number of dimensions to norm
            assert_raises(ValueError, dpnp.linalg.norm, ia, **kwarg)
            assert_raises(ValueError, numpy.linalg.norm, a, **kwarg)
        else:
            result = dpnp.linalg.norm(ia, **kwarg)
            expected = numpy.linalg.norm(a, **kwarg)
            assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("stride", [3, -1, -5])
    def test_strided_1D(self, stride):
        a = numpy.arange(25)
        ia = dpnp.array(a)

        result = dpnp.linalg.norm(ia[::stride])
        expected = numpy.linalg.norm(a[::stride])
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "stride, axis",
        zip_params([(-2, -4), (2, 4), (-3, 5), (3, -1)], [-1, 0, (0, 1), None]),
    )
    def test_strided_2D(self, axis, stride):
        A = numpy.random.rand(20, 30)
        B = dpnp.asarray(A)
        slices = tuple(slice(None, None, stride[i]) for i in range(A.ndim))
        a, b = A[slices], B[slices]

        result = dpnp.linalg.norm(b, axis=axis)
        expected = numpy.linalg.norm(a, axis=axis)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "stride, axis",
        zip_params(
            [(-2, -3, -1, -4), (-2, 4, -3, 5), (2, 3, 1, 4)],
            [-1, 0, 1, 2, (0, 1), (-2, -1)],
        ),
    )
    def test_strided_ND(self, axis, stride):
        A = numpy.random.rand(12, 16, 20, 24)
        B = dpnp.asarray(A)
        slices = tuple(slice(None, None, stride[i]) for i in range(A.ndim))
        a, b = A[slices], B[slices]

        result = dpnp.linalg.norm(b, axis=axis)
        expected = numpy.linalg.norm(a, axis=axis)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize(
        "keepdims, ord",
        zip_params(
            [True, False],
            [None, -dpnp.inf, -2, -1, 1, 2, dpnp.inf, "fro", "nuc"],
        ),
    )
    def test_matrix_norm(self, ord, keepdims):
        a = generate_random_numpy_array((3, 5))
        ia = dpnp.array(a)

        result = dpnp.linalg.matrix_norm(ia, ord=ord, keepdims=keepdims)
        expected = numpy.linalg.matrix_norm(a, ord=ord, keepdims=keepdims)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.3")
    @pytest.mark.parametrize(
        "keepdims, ord, dtype, shape, axis",
        [
            (*t[:3], *t[3])
            for t in zip_params(
                [True, False],
                [None, "fro", "nuc", 1, 2, dpnp.inf],
                [dpnp.float32, dpnp.int32],
                [[(2, 0), None], [(2, 0), (0, 1)], [(0, 2), (0, 1)]],
            )
        ]
        + [(False, "fro", dpnp.float32, (2, 0), None)],
    )
    def test_matrix_norm_empty(self, dtype, shape, axis, ord, keepdims):
        a = numpy.zeros(shape, dtype=dtype)
        ia = dpnp.array(a)
        result = dpnp.linalg.norm(ia, axis=axis, ord=ord, keepdims=keepdims)
        expected = numpy.linalg.norm(a, axis=axis, ord=ord, keepdims=keepdims)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.3")
    @pytest.mark.parametrize(
        "keepdims, ord, axis, dtype",
        zip_params(
            [True, False],
            [None, 1, 2, dpnp.inf],
            [None, 0],
            [dpnp.float32, dpnp.int32],
        )
        + [(True, dpnp.inf, 0, dpnp.float32)],
    )
    def test_vector_norm_empty(self, dtype, axis, ord, keepdims):
        a = numpy.zeros(0, dtype=dtype)
        ia = dpnp.array(a)
        result = dpnp.linalg.vector_norm(
            ia, axis=axis, ord=ord, keepdims=keepdims
        )
        expected = numpy.linalg.vector_norm(
            a, axis=axis, ord=ord, keepdims=keepdims
        )
        assert_dtype_allclose(result, expected)
        if keepdims:
            # norm and vector_norm have different paths in dpnp when keepdims=True,
            # to cover both of them test with norm as well
            result = dpnp.linalg.norm(ia, axis=axis, ord=ord, keepdims=keepdims)
            assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize(
        "ord", [None, -dpnp.inf, -2, -1, 0, 1, 2, 3.5, dpnp.inf]
    )
    def test_vector_norm_0D(self, ord):
        a = numpy.array(2)
        ia = dpnp.array(a)

        result = dpnp.linalg.vector_norm(ia, ord=ord)
        expected = numpy.linalg.vector_norm(a, ord=ord)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize(
        "keepdims, axis, ord",
        zip_params(
            [True, False],
            [0, None],
            [None, -dpnp.inf, -2, -1, 0, 1, 2, 3.5, dpnp.inf],
        )
        + [(True, None, 2)],
    )
    def test_vector_norm_1D(self, ord, axis, keepdims):
        a = generate_random_numpy_array(10)
        ia = dpnp.array(a)
        kwarg = {"ord": ord, "axis": axis, "keepdims": keepdims}

        result = dpnp.linalg.vector_norm(ia, **kwarg)
        expected = numpy.linalg.vector_norm(a, **kwarg)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.usefixtures("suppress_divide_numpy_warnings")
    @pytest.mark.parametrize(
        "keepdims, axis, ord",
        zip_params(
            [True, False],
            [-1, 0, (0, 1), (-1, -2), (0, 1, -2, -1), None],
            [None, -dpnp.inf, -2, -1, 1, 2, 3.5, dpnp.inf],
        )
        + [(True, None, 2)],
    )
    def test_vector_norm_ND(self, ord, axis, keepdims):
        a = numpy.arange(120).reshape(2, 3, 4, 5)
        ia = dpnp.array(a)
        kwarg = {"ord": ord, "axis": axis, "keepdims": keepdims}

        result = dpnp.linalg.vector_norm(ia, **kwarg)
        expected = numpy.linalg.vector_norm(a, **kwarg)
        assert_dtype_allclose(result, expected)

    def test_error(self):
        a = numpy.arange(120).reshape(2, 3, 4, 5)
        ia = dpnp.array(a)

        # Duplicate axes given
        assert_raises(ValueError, dpnp.linalg.norm, ia, axis=(2, 2))
        assert_raises(ValueError, numpy.linalg.norm, a, axis=(2, 2))

        #'axis' must be None, an integer or a tuple of integers
        assert_raises(TypeError, dpnp.linalg.norm, ia, axis=[2])
        assert_raises(TypeError, numpy.linalg.norm, a, axis=[2])

        # Invalid norm order for vectors
        assert_raises(ValueError, dpnp.linalg.norm, ia, axis=1, ord=[3])


class TestQr:
    @pytest.mark.parametrize(
        "mode, shape, dtype",
        zip_params(
            ["complete", "reduced", "r", "raw"],
            [
                (2, 1),
                (2, 2),
                (3, 4),
                (5, 3),
                (16, 16),
                (3, 3, 1),
                (2, 2, 2),
                (2, 4, 2),
                (2, 2, 4),
            ],
            get_float_complex_dtypes(),
        )
        + [
            ("complete", (2, 1), get_complex_dtypes()[-1]),
            ("complete", (2, 4, 2), get_complex_dtypes()[-1]),
            ("raw", (2, 4, 2), dpnp.float32),
        ],
    )
    def test_qr(self, dtype, shape, mode):
        a = generate_random_numpy_array(shape, dtype, seed_value=81)
        ia = dpnp.array(a, dtype=dtype)

        check_qr(a, ia, mode, dpnp)

    @pytest.mark.parametrize(
        "mode, shape, dtype",
        zip_params(
            ["complete", "reduced", "r", "raw"],
            [(32, 32), (8, 16, 16)],
            get_float_complex_dtypes(),
        )
        + [("complete", (8, 16, 16), dpnp.complex64)],
    )
    def test_qr_large(self, dtype, shape, mode):
        a = generate_random_numpy_array(shape, dtype, seed_value=81)
        ia = dpnp.array(a)

        check_qr(a, ia, mode, dpnp)

    @pytest.mark.parametrize(
        "mode, shape, dtype",
        zip_params(
            ["complete", "reduced", "r", "raw"],
            [(0, 0), (0, 2), (2, 0), (2, 0, 3), (2, 3, 0), (0, 2, 3)],
            get_float_complex_dtypes(),
        ),
    )
    def test_qr_empty(self, dtype, shape, mode):
        a = numpy.empty(shape, dtype=dtype)
        ia = dpnp.array(a)

        check_qr(a, ia, mode, dpnp)

    @pytest.mark.parametrize("mode", ["complete", "reduced", "r", "raw"])
    def test_qr_strides(self, mode):
        a = generate_random_numpy_array((5, 5))
        ia = dpnp.array(a)

        # positive strides
        check_qr(a[::2, ::2], ia[::2, ::2], mode, dpnp)
        # negative strides
        check_qr(a[::-2, ::-2], ia[::-2, ::-2], mode, dpnp)

    def test_qr_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 5]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.qr, a_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.qr, a_dp_ndim_1)

        # invalid mode
        assert_raises(ValueError, dpnp.linalg.qr, a_dp, "c")


class TestSolve:
    @pytest.mark.parametrize("dtype", get_all_dtypes(no_bool=True))
    def test_solve(self, dtype):
        a_np = numpy.array([[1, 0.5], [0.5, 1]], dtype=dtype)
        a_dp = dpnp.array(a_np)

        expected = numpy.linalg.solve(a_np, a_np)
        result = dpnp.linalg.solve(a_dp, a_dp)

        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize(
        "dtype, a_shape, b_shape",
        [
            (*t[:1], *t[1])
            for t in zip_params(
                get_float_complex_dtypes(),
                [
                    ((4, 4), (2, 2, 4, 3)),
                    ((2, 5, 5), (1, 5, 3)),
                    ((2, 4, 4), (2, 2, 4, 2)),
                    ((3, 2, 2), (3, 1, 2, 1)),
                    ((2, 2, 2, 2, 2), (2,)),
                    ((2, 2, 2, 2, 2), (2, 3)),
                ],
            )
        ]
        + [
            (dpnp.complex64, (3, 2, 2), (3, 1, 2, 1)),
            (dpnp.float32, (3, 2, 2), (3, 1, 2, 1)),
            (get_float_dtypes()[-1], (3, 2, 2), (3, 1, 2, 1)),
            (get_complex_dtypes()[-1], (2, 2, 2, 2, 2), (2,)),
        ],
    )
    def test_solve_broadcast(self, a_shape, b_shape, dtype):
        a_np = generate_random_numpy_array(a_shape, dtype)
        b_np = generate_random_numpy_array(b_shape, dtype)

        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        expected = numpy.linalg.solve(a_np, b_np)
        result = dpnp.linalg.solve(a_dp, b_dp)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_all_dtypes(no_bool=True))
    def test_solve_nrhs_greater_n(self, dtype):
        # Test checking the case when nrhs > n for
        # for a.shape == (n x n) and b.shape == (n x nrhs).
        a_np = numpy.array([[1, 2], [3, 5]], dtype=dtype)
        b_np = numpy.array([[1, 1, 1], [2, 2, 2]], dtype=dtype)

        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        expected = numpy.linalg.solve(a_np, b_np)
        result = dpnp.linalg.solve(a_dp, b_dp)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "b_dtype, a_dtype",
        zip_params(
            get_all_dtypes(no_bool=True)[1:] + get_all_dtypes(no_bool=True)[:1],
            get_all_dtypes(no_bool=True),
        )
        + [
            (get_complex_dtypes()[-1], None),
            (get_complex_dtypes()[-1], dpnp.float32),
        ],
    )
    def test_solve_diff_type(self, a_dtype, b_dtype):
        a_np = generate_random_numpy_array((2, 2), a_dtype)
        b_np = generate_random_numpy_array(2, b_dtype)
        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        expected = numpy.linalg.solve(a_np, b_np)
        result = dpnp.linalg.solve(a_dp, b_dp)

        assert_dtype_allclose(result, expected)

    def test_solve_strides(self):
        a_np = numpy.array(
            [
                [2, 3, 1, 4, 5],
                [5, 6, 7, 8, 9],
                [9, 7, 7, 2, 3],
                [1, 4, 5, 1, 8],
                [8, 9, 8, 5, 3],
            ]
        )
        b_np = numpy.array([5, 8, 9, 2, 1])

        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        # positive strides
        expected = numpy.linalg.solve(a_np[::2, ::2], b_np[::2])
        result = dpnp.linalg.solve(a_dp[::2, ::2], b_dp[::2])
        assert_dtype_allclose(result, expected)

        # negative strides
        expected = numpy.linalg.solve(a_np[::-2, ::-2], b_np[::-2])
        result = dpnp.linalg.solve(a_dp[::-2, ::-2], b_dp[::-2])
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "matrix, vector",
        [
            ([[1, 2], [2, 4]], [1, 2]),
            ([[0, 0], [0, 0]], [0, 0]),
            ([[1, 1], [1, 1]], [2, 2]),
            ([[2, 4], [1, 2]], [3, 1.5]),
            ([[1, 2], [0, 0]], [3, 0]),
            ([[1, 0], [2, 0]], [3, 4]),
        ],
        ids=[
            "Linearly dependent rows",
            "Zero matrix",
            "Identical rows",
            "Linearly dependent columns",
            "Zero row",
            "Zero column",
        ],
    )
    def test_solve_singular_matrix(self, matrix, vector):
        a_np = numpy.array(matrix, dtype="float32")
        b_np = numpy.array(vector, dtype="float32")

        a_dp = dpnp.array(a_np)
        b_dp = dpnp.array(b_np)

        assert_raises(numpy.linalg.LinAlgError, numpy.linalg.solve, a_np, b_np)
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.solve, a_dp, b_dp)

    def test_solve_errors(self):
        a_dp = dpnp.array([[1, 0.5], [0.5, 1]], dtype="float32")
        b_dp = dpnp.array(a_dp, dtype="float32")

        # diffetent queue
        a_queue = dpctl.SyclQueue()
        b_queue = dpctl.SyclQueue()
        a_dp_q = dpnp.array(a_dp, sycl_queue=a_queue)
        b_dp_q = dpnp.array(b_dp, sycl_queue=b_queue)
        assert_raises(ValueError, dpnp.linalg.solve, a_dp_q, b_dp_q)

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        b_np = dpnp.asnumpy(b_dp)
        assert_raises(TypeError, dpnp.linalg.solve, a_np, b_dp)
        assert_raises(TypeError, dpnp.linalg.solve, a_dp, b_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(
            dpnp.linalg.LinAlgError, dpnp.linalg.solve, a_dp_ndim_1, b_dp
        )

        # b.ndim == 0
        b_dp_ndim_0 = dpnp.array(2)
        assert_raises(ValueError, dpnp.linalg.solve, a_dp, b_dp_ndim_0)


class TestSlogdet:
    @pytest.mark.parametrize("dtype", get_all_dtypes(no_bool=True))
    def test_slogdet_2d(self, dtype):
        a_np = numpy.array([[1, 2], [3, 4]], dtype=dtype)
        a_dp = dpnp.array(a_np)

        sign_expected, logdet_expected = numpy.linalg.slogdet(a_np)
        result = dpnp.linalg.slogdet(a_dp)
        sign_result, logdet_result = result.sign, result.logabsdet

        assert_allclose(sign_result, sign_expected)
        assert_allclose(logdet_result, logdet_expected)

    @pytest.mark.parametrize("dtype", get_all_dtypes(no_bool=True))
    def test_slogdet_3d(self, dtype):
        a_np = numpy.array(
            [
                [[1, 2], [3, 4]],
                [[1, 2], [2, 1]],
                [[1, 3], [3, 1]],
            ],
            dtype=dtype,
        )
        a_dp = dpnp.array(a_np)

        sign_expected, logdet_expected = numpy.linalg.slogdet(a_np)
        result = dpnp.linalg.slogdet(a_dp)
        sign_result, logdet_result = result.sign, result.logabsdet

        assert_allclose(sign_result, sign_expected)
        assert_allclose(logdet_result, logdet_expected)

    def test_slogdet_strides(self):
        a_np = numpy.array(
            [
                [2, 3, 1, 4, 5],
                [5, 6, 7, 8, 9],
                [9, 7, 7, 2, 3],
                [1, 4, 5, 1, 8],
                [8, 9, 8, 5, 3],
            ]
        )

        a_dp = dpnp.array(a_np)

        # positive strides
        sign_expected, logdet_expected = numpy.linalg.slogdet(a_np[::2, ::2])
        result = dpnp.linalg.slogdet(a_dp[::2, ::2])
        sign_result, logdet_result = result.sign, result.logabsdet
        assert_allclose(sign_result, sign_expected)
        assert_allclose(logdet_result, logdet_expected)

        # negative strides
        sign_expected, logdet_expected = numpy.linalg.slogdet(a_np[::-2, ::-2])
        result = dpnp.linalg.slogdet(a_dp[::-2, ::-2])
        sign_result, logdet_result = result.sign, result.logabsdet
        assert_allclose(sign_result, sign_expected)
        assert_allclose(logdet_result, logdet_expected)

    @pytest.mark.parametrize(
        "matrix",
        [
            [[1, 2], [2, 4]],
            [[0, 0], [0, 0]],
            [[1, 1], [1, 1]],
            [[2, 4], [1, 2]],
            [[1, 2], [0, 0]],
            [[1, 0], [2, 0]],
        ],
        ids=[
            "Linearly dependent rows",
            "Zero matrix",
            "Identical rows",
            "Linearly dependent columns",
            "Zero row",
            "Zero column",
        ],
    )
    def test_slogdet_singular_matrix(self, matrix):
        a_np = numpy.array(matrix, dtype="float32")
        a_dp = dpnp.array(a_np)

        sign_expected, logdet_expected = numpy.linalg.slogdet(a_np)
        result = dpnp.linalg.slogdet(a_dp)
        sign_result, logdet_result = result.sign, result.logabsdet

        assert_allclose(sign_result, sign_expected)
        assert_allclose(logdet_result, logdet_expected)

    def test_slogdet_singular_matrix_3D(self):
        a_np = numpy.array(
            [[[1, 2], [3, 4]], [[1, 2], [1, 2]], [[1, 3], [3, 1]]]
        )
        a_dp = dpnp.array(a_np)

        sign_expected, logdet_expected = numpy.linalg.slogdet(a_np)
        result = dpnp.linalg.slogdet(a_dp)
        sign_result, logdet_result = result.sign, result.logabsdet

        assert_allclose(sign_result, sign_expected)
        assert_allclose(logdet_result, logdet_expected)

    def test_slogdet_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 5]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.slogdet, a_np)


class TestSvd:
    def get_tol(self, dtype):
        tol = 1e-06
        if dtype in (dpnp.float32, dpnp.complex64):
            tol = 1e-03
        elif not has_support_aspect64() and (
            dtype is None or dpnp.issubdtype(dtype, dpnp.integer)
        ):
            tol = 1e-03
        self._tol = tol

    # Checks the accuracy of singular value decomposition (SVD).
    # Compares the reconstructed matrix from the decomposed components
    # with the original matrix.
    # Additionally checks for equality of singular values
    # between dpnp and numpy decompositions
    def check_decomposition(
        self, dp_a, dp_u, dp_s, dp_vt, np_u, np_s, np_vt, compute_vt=False
    ):
        tol = self._tol
        if compute_vt:
            dpnp_diag_s = dpnp.zeros_like(dp_a, dtype=dp_s.dtype)
            for i in range(min(dp_a.shape[-2], dp_a.shape[-1])):
                dpnp_diag_s[..., i, i] = dp_s[..., i]
                reconstructed = dpnp.dot(dp_u, dpnp.dot(dpnp_diag_s, dp_vt))

            assert dpnp.allclose(dp_a, reconstructed, rtol=tol, atol=1e-4)

        assert_allclose(dp_s, np_s, rtol=tol, atol=1e-03)

        if compute_vt:
            for i in range(min(dp_a.shape[-2], dp_a.shape[-1])):
                if np_u[..., 0, i] * dpnp.asnumpy(dp_u[..., 0, i]) < 0:
                    np_u[..., :, i] = -np_u[..., :, i]
                    np_vt[..., i, :] = -np_vt[..., i, :]
            for i in range(numpy.count_nonzero(np_s > tol)):
                assert_allclose(
                    dp_u[..., :, i],
                    np_u[..., :, i],
                    rtol=tol,
                    atol=tol,
                )
                assert_allclose(
                    dp_vt[..., i, :],
                    np_vt[..., i, :],
                    rtol=tol,
                    atol=tol,
                )

    @pytest.mark.parametrize(
        "shape, dtype",
        zip_params([(2, 2), (3, 4), (5, 3), (16, 16)], ALL_DTYPES_NO_BOOL),
    )
    def test_basic(self, dtype, shape):
        a = numpy.arange(shape[0] * shape[1], dtype=dtype).reshape(shape)
        dp_a = dpnp.array(a)

        np_u, np_s, np_vh = numpy.linalg.svd(a)
        result = dpnp.linalg.svd(dp_a)
        dp_u, dp_s, dp_vh = result.U, result.S, result.Vh

        self.get_tol(dtype)
        self.check_decomposition(
            dp_a, dp_u, dp_s, dp_vh, np_u, np_s, np_vh, True
        )

    @pytest.mark.parametrize(
        "shape, compute_vt, dtype",
        zip_params(
            [(2, 2), (16, 16)], [True, False], get_float_complex_dtypes()
        ),
    )
    def test_hermitian(self, dtype, compute_vt, shape):
        a = generate_random_numpy_array(shape, dtype, hermitian=True)
        dp_a = dpnp.array(a)

        if compute_vt:
            np_u, np_s, np_vh = numpy.linalg.svd(
                a, compute_uv=compute_vt, hermitian=True
            )
            result = dpnp.linalg.svd(
                dp_a, compute_uv=compute_vt, hermitian=True
            )
            dp_u, dp_s, dp_vh = result.U, result.S, result.Vh
        else:
            np_s = numpy.linalg.svd(a, compute_uv=compute_vt, hermitian=True)
            dp_s = dpnp.linalg.svd(dp_a, compute_uv=compute_vt, hermitian=True)
            np_u = np_vh = dp_u = dp_vh = None

        self.get_tol(dtype)

        self.check_decomposition(
            dp_a, dp_u, dp_s, dp_vh, np_u, np_s, np_vh, compute_vt
        )

    @testing.with_requires("numpy>=2.5")
    def test_hermitian_singular(self):
        a = numpy.array([[1, 0], [0, 0]])
        dp_a = dpnp.array(a)

        np_u, _, np_vh = numpy.linalg.svd(a, hermitian=True)
        u, _, vh = dpnp.linalg.svd(dp_a, hermitian=True)
        assert_allclose(u, np_u)
        assert_allclose(vh, np_vh)

    def test_svd_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 4]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.svd, a_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.svd, a_dp_ndim_1)


# numpy.linalg.svdvals() is available since numpy >= 2.0
@testing.with_requires("numpy>=2.0")
class TestSvdvals:
    @pytest.mark.parametrize(
        "shape, dtype",
        zip_params(
            [(3, 5), (4, 2), (2, 3, 3), (3, 5, 2)], get_all_dtypes(no_bool=True)
        ),
    )
    def test_svdvals(self, dtype, shape):
        a = numpy.arange(numpy.prod(shape), dtype=dtype).reshape(shape)
        dp_a = dpnp.array(a)

        expected = numpy.linalg.svdvals(a)
        result = dpnp.linalg.svdvals(dp_a)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "shape",
        [(0, 0), (1, 0, 0), (0, 2, 2)],
        ids=["(0, 0)", "(1, 0, 0)", "(0, 2, 2)"],
    )
    def test_svdvals_empty(self, shape):
        a = generate_random_numpy_array(shape, dpnp.default_float_type())
        dp_a = dpnp.array(a)

        expected = numpy.linalg.svdvals(a)
        result = dpnp.linalg.svdvals(dp_a)

        assert_dtype_allclose(result, expected)

    def test_svdvals_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 4]], dtype="float32")

        # unsupported type
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.svdvals, a_np)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.svdvals, a_dp_ndim_1)


class TestPinv:
    def get_tol(self, dtype):
        tol = 1e-06
        if dtype in (dpnp.float32, dpnp.complex64):
            tol = 1e-03
        elif not has_support_aspect64() and (
            dtype is None or dpnp.issubdtype(dtype, dpnp.integer)
        ):
            tol = 1e-03
        self._tol = tol

    @pytest.mark.parametrize(
        "shape, dtype",
        zip_params(
            [(2, 2), (3, 4), (5, 3), (16, 16), (2, 2, 2), (2, 4, 2), (2, 2, 4)],
            get_all_dtypes(no_bool=True),
        )
        + [
            ((2, 2, 2), get_complex_dtypes()[-1]),
            ((2, 2, 2), dpnp.float32),
            ((3, 4), None),
        ],
    )
    def test_pinv(self, dtype, shape):
        a = generate_random_numpy_array(shape, dtype, seed_value=81)
        a_dp = dpnp.array(a)

        B = numpy.linalg.pinv(a)
        B_dp = dpnp.linalg.pinv(a_dp)

        self.get_tol(dtype)
        tol = self._tol
        assert_allclose(B_dp, B, rtol=tol, atol=tol)

        if a.ndim == 2:
            reconstructed = dpnp.dot(a_dp, dpnp.dot(B_dp, a_dp))
        else:  # a.ndim > 2
            reconstructed = dpnp.matmul(a_dp, dpnp.matmul(B_dp, a_dp))

        assert dpnp.allclose(reconstructed, a_dp, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "shape, dtype",
        zip_params([(2, 2), (16, 16)], get_float_complex_dtypes()),
    )
    def test_pinv_hermitian(self, dtype, shape):
        a = generate_random_numpy_array(
            shape, dtype, hermitian=True, seed_value=64, low=-5, high=5
        )
        a_dp = dpnp.array(a)

        B = numpy.linalg.pinv(a, hermitian=True)
        B_dp = dpnp.linalg.pinv(a_dp, hermitian=True)

        self.get_tol(dtype)
        tol = self._tol

        reconstructed = dpnp.dot(dpnp.dot(a_dp, B_dp), a_dp)
        assert dpnp.allclose(reconstructed, a_dp, rtol=tol, atol=tol)

    # rtol kwarg was added in numpy 2.0
    @testing.with_requires("numpy>=2.0")
    def test_pinv_rtol(self):
        a = numpy.ones((2, 2))
        a_dp = dpnp.array(a)

        expected = numpy.linalg.pinv(a, rtol=1e-15)
        result = dpnp.linalg.pinv(a_dp, rtol=1e-15)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_pinv_rtol_none(self, dtype):
        # singular value 1e-9 is cut off for single precision only
        a = numpy.diag([1.0, 1e-9]).astype(dtype)
        a_dp = dpnp.array(a)

        expected = numpy.linalg.pinv(a, rtol=None)
        result = dpnp.linalg.pinv(a_dp, rtol=None)
        assert_dtype_allclose(result, expected)

    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize("dtype", get_integer_dtypes() + [dpnp.bool])
    def test_pinv_rtol_none_non_inexact(self, dtype):
        a = numpy.array([[1, 2, 3], [4, 1, 1], [2, 3, 1]]).astype(dtype)
        a_dp = dpnp.array(a)

        # NumPy < 2.6.0 raises ValueError for non-inexact input
        expected = numpy.linalg.pinv(a.astype(numpy.float64), rtol=None)
        result = dpnp.linalg.pinv(a_dp, rtol=None)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "shape, dtype",
        zip_params(
            [(0, 0), (0, 2), (2, 0), (2, 0, 3), (2, 3, 0), (0, 2, 3)],
            get_all_dtypes(),
        ),
    )
    def test_pinv_empty(self, dtype, shape):
        a = numpy.empty(shape, dtype=dtype)
        a_dp = dpnp.array(a)

        B = numpy.linalg.pinv(a)
        if numpy_version() < "2.6.0" and a.dtype.kind in "biu":
            # NumPy < 2.6.0 returns the input dtype for empty int/bool input
            B = B.astype(numpy.float64)
        B_dp = dpnp.linalg.pinv(a_dp)

        assert_dtype_allclose(B_dp, B)

    def test_pinv_strides(self):
        a = generate_random_numpy_array((5, 5))
        a_dp = dpnp.array(a)

        # positive strides
        B = numpy.linalg.pinv(a[::2, ::2])
        B_dp = dpnp.linalg.pinv(a_dp[::2, ::2])
        assert_allclose(B_dp, B, rtol=1e-6, atol=1e-6)

        # negative strides
        B = numpy.linalg.pinv(a[::-2, ::-2])
        B_dp = dpnp.linalg.pinv(a_dp[::-2, ::-2])
        assert_allclose(B_dp, B, rtol=1e-6, atol=1e-6)

    def test_pinv_errors(self):
        a_dp = dpnp.array([[1, 2], [3, 4]], dtype="float32")

        # unsupported type `a`
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.pinv, a_np)

        # unsupported type `rcond`
        rcond = numpy.array(0.5, dtype="float32")
        assert_raises(TypeError, dpnp.linalg.pinv, a_dp, rcond)
        assert_raises(TypeError, dpnp.linalg.pinv, a_dp, [0.5])

        # non-broadcastable `rcond`
        rcond_dp = dpnp.array([0.5], dtype="float32")
        assert_raises(ValueError, dpnp.linalg.pinv, a_dp, rcond_dp)

        # a.ndim < 2
        a_dp_ndim_1 = a_dp.flatten()
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.pinv, a_dp_ndim_1)

        # diffetent queue
        a_queue = dpctl.SyclQueue()
        rcond_queue = dpctl.SyclQueue()
        a_dp_q = dpnp.array(a_dp, sycl_queue=a_queue)
        rcond_dp_q = dpnp.array([0.5], dtype="float32", sycl_queue=rcond_queue)
        assert_raises(ValueError, dpnp.linalg.pinv, a_dp_q, rcond_dp_q)

        # both rcond and rtol are given
        assert_raises(
            ValueError, dpnp.linalg.pinv, a_dp, rcond=1e-06, rtol=1e-04
        )


class TestTensorinv:
    @pytest.mark.parametrize(
        "dtype, shape, ind",
        [
            (*t[:1], *t[1])
            for t in zip_params(
                get_all_dtypes(), [((4, 6, 8, 3), 2), ((24, 8, 3), 1)]
            )
        ],
    )
    def test_tensorinv(self, dtype, shape, ind):
        a = numpy.eye(24, dtype=dtype).reshape(shape)
        a_dp = dpnp.array(a)

        ainv = numpy.linalg.tensorinv(a, ind=ind)
        ainv_dp = dpnp.linalg.tensorinv(a_dp, ind=ind)

        assert ainv.shape == ainv_dp.shape
        assert_dtype_allclose(ainv_dp, ainv)

    def test_test_tensorinv_errors(self):
        a_dp = dpnp.eye(24, dtype="float32").reshape(4, 6, 8, 3)

        # unsupported type `a`
        a_np = dpnp.asnumpy(a_dp)
        assert_raises(TypeError, dpnp.linalg.pinv, a_np)

        # unsupported type `ind`
        assert_raises(TypeError, dpnp.linalg.tensorinv, a_dp, 2.0)
        assert_raises(TypeError, dpnp.linalg.tensorinv, a_dp, [2.0])
        assert_raises(ValueError, dpnp.linalg.tensorinv, a_dp, -1)

        # non-square
        assert_raises(dpnp.linalg.LinAlgError, dpnp.linalg.tensorinv, a_dp, 1)


class TestTensorsolve:
    @pytest.mark.parametrize(
        "axes, dtype", zip_params([None, (1,), (2,)], get_all_dtypes())
    )
    def test_tensorsolve_axes(self, dtype, axes):
        a = numpy.eye(12).reshape(12, 3, 4).astype(dtype)
        b = numpy.ones(a.shape[0], dtype=dtype)

        a_dp = dpnp.array(a)
        b_dp = dpnp.array(b)

        res_np = numpy.linalg.tensorsolve(a, b, axes=axes)
        res_dp = dpnp.linalg.tensorsolve(a_dp, b_dp, axes=axes)

        assert res_np.shape == res_dp.shape
        assert_dtype_allclose(res_dp, res_np)

    def test_tensorsolve_errors(self):
        a_dp = dpnp.eye(24, dtype="float32").reshape(4, 6, 8, 3)
        b_dp = dpnp.ones(a_dp.shape[:2], dtype="float32")

        # unsupported type `a` and `b`
        a_np = dpnp.asnumpy(a_dp)
        b_np = dpnp.asnumpy(b_dp)
        assert_raises(TypeError, dpnp.linalg.tensorsolve, a_np, b_dp)
        assert_raises(TypeError, dpnp.linalg.tensorsolve, a_dp, b_np)

        # unsupported type `axes`
        assert_raises(TypeError, dpnp.linalg.tensorsolve, a_dp, 2.0)
        assert_raises(TypeError, dpnp.linalg.tensorsolve, a_dp, -2)

        # incorrect axes
        assert_raises(
            dpnp.linalg.LinAlgError, dpnp.linalg.tensorsolve, a_dp, b_dp, (1,)
        )
