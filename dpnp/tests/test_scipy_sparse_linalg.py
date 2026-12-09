import warnings

import numpy
import pytest
from numpy.testing import (
    assert_allclose,
    assert_raises,
)

import dpnp
import dpnp.tensor as dpt
from dpnp.scipy.sparse import csr_matrix
from dpnp.scipy.sparse.linalg import (
    LinearOperator,
    aslinearoperator,
    cg,
    gmres,
    minres,
)

from .helper import (
    assert_dtype_allclose,
    generate_random_numpy_array,
    get_complex_dtypes,
    get_float_complex_dtypes,
    has_support_aspect64,
    zip_params,
)
from .third_party.cupy.testing import with_requires


# Helpers for constructing SPD, diagonally dominant, and symmetric
# indefinite test matrices.
def _spd_matrix(n, dtype, seed=42):
    rng = numpy.random.default_rng(seed)
    is_complex = numpy.issubdtype(numpy.dtype(dtype), numpy.complexfloating)
    if is_complex:
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        a = a.conj().T @ a + n * numpy.eye(n)
    else:
        a = rng.standard_normal((n, n))
        a = a.T @ a + n * numpy.eye(n)
    return dpnp.asarray(a.astype(dtype))


def _diag_dominant(n, dtype, seed=81):
    rng = numpy.random.default_rng(seed)
    is_complex = numpy.issubdtype(numpy.dtype(dtype), numpy.complexfloating)
    if is_complex:
        a = 0.05 * (
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        )
    else:
        a = 0.05 * rng.standard_normal((n, n))
    a = a + float(n) * numpy.eye(n)
    return dpnp.asarray(a.astype(dtype))


def _sym_indefinite(n, dtype, seed=99):
    rng = numpy.random.default_rng(seed)
    is_complex = numpy.issubdtype(numpy.dtype(dtype), numpy.complexfloating)
    if is_complex:
        # Random Hermitian indefinite: A = (M + M^H) / 2 with M complex.
        m_raw = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        m = 0.5 * (m_raw + m_raw.conj().T)
    else:
        a = rng.standard_normal((n, n))
        q, _ = numpy.linalg.qr(a)
        d = rng.standard_normal(n)
        # Force at least one positive and one negative eigenvalue so
        # the matrix is guaranteed indefinite even when standard_normal
        # happens to draw same-sign values for tiny n.
        d[0] = -abs(d[0]) - 0.1
        d[-1] = abs(d[-1]) + 0.1
        m = q @ numpy.diag(d) @ q.T
    return dpnp.asarray(m.astype(dtype))


def _rhs(n, dtype, seed=7):
    rng = numpy.random.default_rng(seed)
    is_complex = numpy.issubdtype(numpy.dtype(dtype), numpy.complexfloating)
    if is_complex:
        b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    else:
        b = rng.standard_normal(n)
    b /= numpy.linalg.norm(b)
    return dpnp.asarray(b.astype(dtype))


def _rtol_for(dtype):
    if dtype in (dpnp.float32, dpnp.complex64, numpy.float32, numpy.complex64):
        return 1e-5
    return 1e-8


def _res_bound(dtype):
    if dtype in (dpnp.float32, dpnp.complex64, numpy.float32, numpy.complex64):
        return 1e-3
    return 1e-5


# --- CSR stress-test generators ----------------------------------------
#
# These build raw CSR component triples on the host with deliberately
# adversarial structure (unsorted / reversed / shuffled per-row column
# indices, empty and dense rows, explicit stored zeros) so the component
# constructor path -- and the per-row index sort it performs -- is
# exercised against a trusted SciPy oracle. Column indices are unique per
# row (duplicate columns are not supported).
def _np_idx_dtype(idx_dtype):
    return numpy.int32 if idx_dtype == "int32" else numpy.int64


def _random_csr_components(
    nrows,
    ncols,
    density,
    dtype,
    order="sorted",
    idx_dtype="int64",
    seed=0,
):
    """Build raw (data, indices, indptr) host arrays plus a SciPy oracle.

    ``order`` controls per-row column ordering: 'sorted', 'reversed', or
    'shuffled'. Returns ``(data_np, indices_np, indptr_np, scipy_csr)``.
    """
    import scipy.sparse as sp

    rng = numpy.random.default_rng(seed)
    is_complex = numpy.issubdtype(numpy.dtype(dtype), numpy.complexfloating)
    np_idx = _np_idx_dtype(idx_dtype)

    rows_data = []
    rows_cols = []
    indptr = [0]
    for r in range(nrows):
        # Mix empty, single-nonzero, and density-driven rows.
        if ncols == 0:
            k = 0
        elif r % 7 == 0:
            k = 0
        elif r % 5 == 0:
            k = 1
        else:
            k = max(1, int(round(density * ncols)))
            k = min(k, ncols)

        if k == 0:
            indptr.append(indptr[-1])
            continue

        cols = rng.choice(ncols, size=k, replace=False).astype(np_idx)
        cols = numpy.sort(cols)
        vals = rng.standard_normal(k)
        if is_complex:
            vals = vals + 1j * rng.standard_normal(k)

        # Occasional explicit stored zero on an existing entry.
        if r % 11 == 0:
            vals[0] = 0.0

        perm = numpy.arange(cols.shape[0])
        if order == "reversed":
            perm = perm[::-1]
        elif order == "shuffled":
            rng.shuffle(perm)
        cols = cols[perm]
        vals = vals[perm]

        rows_cols.append(cols)
        rows_data.append(vals)
        indptr.append(indptr[-1] + cols.shape[0])

    if rows_cols:
        indices_np = numpy.concatenate(rows_cols).astype(np_idx)
        data_np = numpy.concatenate(rows_data).astype(dtype)
    else:
        indices_np = numpy.empty(0, dtype=np_idx)
        data_np = numpy.empty(0, dtype=dtype)
    indptr_np = numpy.asarray(indptr, dtype=np_idx)

    scipy_csr = sp.csr_matrix(
        (data_np, indices_np, indptr_np), shape=(nrows, ncols)
    )
    return data_np, indices_np, indptr_np, scipy_csr


def _dpnp_csr_from_components(data_np, indices_np, indptr_np, shape):
    data = dpnp.asarray(data_np)
    indices = dpnp.asarray(indices_np)
    indptr = dpnp.asarray(indptr_np)
    return csr_matrix((data, indices, indptr), shape=shape)


class TestImports:
    def test_all_symbols_importable(self):
        from dpnp.scipy.sparse.linalg import (  # noqa: F401
            LinearOperator,
            aslinearoperator,
            cg,
            gmres,
            minres,
        )

        for sym in (LinearOperator, aslinearoperator, cg, gmres, minres):
            assert callable(sym)

    def test_all_in_dunder_all(self):
        import dpnp.scipy.sparse.linalg as mod

        for name in (
            "LinearOperator",
            "aslinearoperator",
            "cg",
            "gmres",
            "minres",
        ):
            assert name in mod.__all__


class TestLinearOperator:
    @pytest.mark.parametrize(
        "shape",
        [(5, 5), (7, 3), (3, 7)],
        ids=["(5, 5)", "(7, 3)", "(3, 7)"],
    )
    def test_shape(self, shape):
        m, n = shape
        lo = LinearOperator(
            shape,
            matvec=lambda x: dpnp.zeros(m, dtype=dpnp.float32),
            dtype=dpnp.float32,
        )
        assert lo.shape == (m, n)
        assert lo.ndim == 2

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_dtype_explicit(self, dtype):
        n = 4
        a = dpnp.eye(n, dtype=dtype)
        lo = LinearOperator(
            (n, n),
            matvec=lambda x: (a @ x.astype(dtype)).astype(dtype),
            dtype=dtype,
        )
        assert lo.dtype == dtype

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_dtype_inference_preserves_source(self, dtype):
        # _init_dtype probes matvec with an int8 vector (the lowest
        # precedence numeric dtype), so the matvec's natural output
        # dtype survives unchanged -- a float32 operator stays
        # float32 instead of being widened to float64. Mirrors
        # scipy/cupyx LinearOperator semantics.
        n = 4
        a = dpnp.eye(n, dtype=dtype)
        lo = LinearOperator((n, n), matvec=lambda x: a @ x)
        assert lo.dtype == dpnp.dtype(dtype)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_matvec(self, dtype):
        n = 6
        a = generate_random_numpy_array((n, n), dtype, seed_value=42)
        ia = dpnp.array(a)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        x = generate_random_numpy_array((n,), dtype, seed_value=1)
        ix = dpnp.array(x)
        result = lo.matvec(ix)
        expected = a @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_rmatvec(self, dtype):
        n = 5
        a = generate_random_numpy_array((n, n), dtype, seed_value=12)
        ia = dpnp.array(a)
        lo = LinearOperator(
            (n, n),
            matvec=lambda x: ia @ x,
            rmatvec=lambda x: dpnp.conj(ia.T) @ x,
            dtype=dtype,
        )
        x = generate_random_numpy_array((n,), dtype, seed_value=3)
        ix = dpnp.array(x)
        result = lo.rmatvec(ix)
        expected = a.conj().T @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_matmat_fallback_loop(self, dtype):
        n, k = 5, 3
        a = generate_random_numpy_array((n, n), dtype, seed_value=55)
        ia = dpnp.array(a)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        x = generate_random_numpy_array((n, k), dtype, seed_value=9)
        ix = dpnp.array(x)
        result = lo.matmat(ix)
        expected = a @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_matmul_1d(self, dtype):
        # lo @ x dispatches to matvec
        n = 6
        a = generate_random_numpy_array((n, n), dtype, seed_value=42)
        ia = dpnp.array(a)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        x = generate_random_numpy_array((n,), dtype, seed_value=2)
        ix = dpnp.array(x)
        result = lo @ ix
        expected = a @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_matmul_2d(self, dtype):
        # lo @ X dispatches to matmat
        n, k = 5, 3
        a = generate_random_numpy_array((n, n), dtype, seed_value=42)
        ia = dpnp.array(a)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        x = generate_random_numpy_array((n, k), dtype, seed_value=5)
        ix = dpnp.array(x)
        result = lo @ ix
        expected = a @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_call_alias(self):
        n = 4
        ia = dpnp.eye(n, dtype=dpnp.float64)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dpnp.float64)
        ix = dpnp.ones(n, dtype=dpnp.float64)
        assert_allclose(dpnp.asnumpy(lo(ix)), numpy.ones(n), atol=1e-12)

    def test_repr(self):
        lo = LinearOperator(
            (3, 4),
            matvec=lambda x: dpnp.zeros(3, dtype=dpnp.float32),
            dtype=dpnp.float32,
        )
        r = repr(lo)
        assert "LinearOperator" in r
        assert "3x4" in r or "(3, 4)" in r

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_subclass_custom_matmat(self, dtype):
        n, k = 7, 4
        a = generate_random_numpy_array((n, n), dtype, seed_value=42)
        ia = dpnp.array(a)

        class MyOp(LinearOperator):
            def __init__(self):
                super().__init__(dtype=dtype, shape=(n, n))
                self._a = ia

            def _matvec(self, x):
                return self._a @ x

            def _matmat(self, X):
                return self._a @ X

        op = MyOp()
        x = generate_random_numpy_array((n, k), dtype, seed_value=9)
        ix = dpnp.array(x)
        result = op.matmat(ix)
        expected = a @ x
        assert_dtype_allclose(result, expected)

    def test_linear_operator_errors(self):
        lo = LinearOperator(
            (3, 5),
            matvec=lambda x: dpnp.zeros(3, dtype=dpnp.float32),
            dtype=dpnp.float32,
        )
        # matvec with wrong shape
        assert_raises(ValueError, lo.matvec, dpnp.ones(4, dtype=dpnp.float32))

        # rmatvec not provided
        lo2 = LinearOperator(
            (3, 3),
            matvec=lambda x: dpnp.zeros(3, dtype=dpnp.float32),
            dtype=dpnp.float32,
        )
        assert_raises(
            (NotImplementedError, ValueError),
            lo2.rmatvec,
            dpnp.zeros(3, dtype=dpnp.float32),
        )

        # matmat with 1-D input
        assert_raises(ValueError, lo2.matmat, dpnp.ones(3, dtype=dpnp.float32))

        # negative shape
        assert_raises(
            ValueError,
            LinearOperator,
            (-1, 3),
            matvec=lambda x: x,
            dtype=dpnp.float32,
        )

        # shape with wrong ndim
        assert_raises(
            ValueError,
            LinearOperator,
            (3,),
            matvec=lambda x: x,
            dtype=dpnp.float32,
        )

    def test_array_ufunc_opt_out(self):
        # LinearOperator must opt out of NumPy's ufunc dispatch so
        # expressions like `numpy_scalar * lo` route through __rmul__
        # instead of NumPy attempting (and failing) to broadcast lo.
        n = 3
        dt = dpnp.default_float_type()
        lo = LinearOperator((n, n), matvec=lambda x: x, dtype=dt)
        assert getattr(lo, "__array_ufunc__", "missing") is None

    def test_numpy_scalar_times_linop_dispatches_to_rmul(self):
        n = 3
        dt = dpnp.default_float_type()
        lo = LinearOperator((n, n), matvec=lambda x: x, dtype=dt)
        scaled = numpy.float64(2.0) * lo
        assert isinstance(scaled, LinearOperator)
        x = dpnp.ones(n, dtype=dt)
        res = scaled.matvec(x)
        # declared dtype must match what matvec yields on this device
        assert scaled.dtype == res.dtype
        assert_allclose(dpnp.asnumpy(res), 2.0 * numpy.ones(n))

    def test_subclass_matmat_only_accepts_column_vector(self):
        # Regression: base _matvec must not add a second axis when the
        # input is already a 2-D (N, 1) column (found via the CuPy-style
        # third-party parity suite).
        n = 4
        dt = dpnp.default_float_type()
        a = dpnp.eye(n, dtype=dt) * 2.0

        class MatmatOnly(LinearOperator):
            def __init__(self):
                super().__init__(dtype=dt, shape=(n, n))

            def _matmat(self, X):
                return a @ X

        lo = MatmatOnly()
        x_col = dpnp.ones((n, 1), dtype=dt)
        result = lo.matvec(x_col)
        assert result.shape == (n, 1)
        assert_allclose(dpnp.asnumpy(result), 2.0 * numpy.ones((n, 1)))

    def test_dot_rejects_numpy_array(self):
        # dpnp's strict-coercion contract forbids LinearOperator.dot
        # (and its @ / * aliases) from silently host->device uploading
        # a numpy.ndarray.
        n = 4
        dt = dpnp.default_float_type()
        lo = LinearOperator((n, n), matvec=lambda x: x, dtype=dt)
        host_vec = numpy.ones(n, dtype=numpy.float64)
        with pytest.raises(TypeError, match="numpy.ndarray"):
            lo.dot(host_vec)
        with pytest.raises(TypeError, match="numpy.ndarray"):
            lo @ host_vec
        with pytest.raises(TypeError, match="numpy.ndarray"):
            lo * host_vec


class TestLinearOperatorAlgebra:
    # Coverage for the operator-algebra combinators wrapped by
    # LinearOperator: sum (A + B), product (A @ B), scaled (alpha * A),
    # power (A**k), adjoint involution ((A.H).H), and the cached SpMV
    # fast path that csr_matrix exposes through aslinearoperator.

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_sum_linear_operator(self, dtype):
        n = 5
        a = generate_random_numpy_array((n, n), dtype, seed_value=11)
        b = generate_random_numpy_array((n, n), dtype, seed_value=22)
        ia = dpnp.array(a)
        ib = dpnp.array(b)
        lo_a = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        lo_b = LinearOperator((n, n), matvec=lambda x: ib @ x, dtype=dtype)
        lo_sum = lo_a + lo_b
        x = generate_random_numpy_array((n,), dtype, seed_value=33)
        ix = dpnp.array(x)
        result = lo_sum.matvec(ix)
        expected = (a + b) @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_product_linear_operator(self, dtype):
        n = 5
        a = generate_random_numpy_array((n, n), dtype, seed_value=11)
        b = generate_random_numpy_array((n, n), dtype, seed_value=22)
        ia = dpnp.array(a)
        ib = dpnp.array(b)
        lo_a = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        lo_b = LinearOperator((n, n), matvec=lambda x: ib @ x, dtype=dtype)
        # `lo_a * lo_b` composes via _ProductLinearOperator: the result
        # of lo_b.matvec(x) feeds lo_a.matvec(...).
        lo_prod = lo_a * lo_b
        x = generate_random_numpy_array((n,), dtype, seed_value=33)
        ix = dpnp.array(x)
        result = lo_prod.matvec(ix)
        expected = a @ (b @ x)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_scaled_linear_operator(self, dtype):
        n = 4
        a = generate_random_numpy_array((n, n), dtype, seed_value=44)
        ia = dpnp.array(a)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        alpha = 2.5
        scaled = alpha * lo
        x = generate_random_numpy_array((n,), dtype, seed_value=55)
        ix = dpnp.array(x)
        result = scaled.matvec(ix)
        expected = alpha * (a @ x)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_power_linear_operator(self, dtype):
        # (A ** k).matvec(x) == A.matvec(A.matvec(... k times ... x))
        n = 4
        a = generate_random_numpy_array((n, n), dtype, seed_value=66)
        ia = dpnp.array(a)
        lo = LinearOperator((n, n), matvec=lambda x: ia @ x, dtype=dtype)
        powered = lo**3
        x = generate_random_numpy_array((n,), dtype, seed_value=77)
        ix = dpnp.array(x)
        result = powered.matvec(ix)
        expected = a @ (a @ (a @ x))
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_adjoint_involution(self, dtype):
        # (A.H).H must act as A on a probe vector. We compare matvec
        # outputs rather than object identity because the adjoint
        # operator is a fresh _AdjointLinearOperator.
        n = 5
        a = generate_random_numpy_array((n, n), dtype, seed_value=88)
        ia = dpnp.array(a)
        lo = LinearOperator(
            (n, n),
            matvec=lambda x: ia @ x,
            rmatvec=lambda x: dpnp.conj(ia.T) @ x,
            dtype=dtype,
        )
        lo_hh = lo.H.H
        x = generate_random_numpy_array((n,), dtype, seed_value=99)
        ix = dpnp.array(x)
        assert_dtype_allclose(lo_hh.matvec(ix), lo.matvec(ix))

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("dtype", [dpnp.float32, dpnp.float64])
    def test_aslinearoperator_csr_matrix(self, dtype):
        # csr_matrix wrapped via aslinearoperator must reproduce the
        # dense matvec result. The wrapper routes through the cached
        # oneMKL SpMV handle on the device; this test indirectly
        # verifies that fast path is wired and produces correct
        # numerics.
        n = 6
        a_dense = generate_random_numpy_array((n, n), dtype, seed_value=42)
        # Zero out a fraction so the CSR representation is non-trivial.
        mask = generate_random_numpy_array((n, n), dtype, seed_value=7)
        a_dense[numpy.abs(mask) < 0.3] = 0
        ia_dense = dpnp.array(a_dense)
        ia_csr = dpnp.scipy.sparse.csr_matrix(ia_dense)
        lo = aslinearoperator(ia_csr)
        x = generate_random_numpy_array((n,), dtype, seed_value=13)
        ix = dpnp.array(x)
        result = lo.matvec(ix)
        expected = a_dense @ x
        assert_dtype_allclose(result, expected)


class TestAsLinearOperator:
    def test_identity_if_already_linearoperator(self):
        lo = LinearOperator((3, 3), matvec=lambda x: x, dtype=dpnp.float32)
        assert aslinearoperator(lo) is lo

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_dense_dpnp_array_matvec(self, dtype):
        n = 6
        a = generate_random_numpy_array((n, n), dtype, seed_value=42)
        ia = dpnp.array(a)
        lo = aslinearoperator(ia)
        assert lo.shape == (n, n)
        x = generate_random_numpy_array((n,), dtype, seed_value=1)
        ix = dpnp.array(x)
        result = lo.matvec(ix)
        expected = a @ x
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("wrap", [dpnp.asarray, dpt.asarray])
    def test_dense_array_types_matvec(self, wrap):
        # aslinearoperator + matvec accept both dpnp.ndarray and
        # usm_ndarray dense inputs.
        n = 5
        a = generate_random_numpy_array((n, n), dpnp.float32, seed_value=42)
        lo = aslinearoperator(wrap(a))
        assert lo.shape == (n, n)
        x = generate_random_numpy_array((n,), dpnp.float32, seed_value=1)
        result = lo.matvec(wrap(x))
        assert_dtype_allclose(result, a @ x)

    def test_dense_numpy_array_rejected(self):
        # aslinearoperator must NOT silently host -> device upload a
        # numpy.ndarray: dpnp's strict-coercion contract forbids
        # implicit transfers across the host / device boundary. The
        # user has to call dpnp.asarray() explicitly.
        n = 5
        a = generate_random_numpy_array((n, n), numpy.float64, seed_value=42)
        with pytest.raises(TypeError, match="numpy.ndarray"):
            aslinearoperator(a)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_rmatvec_from_dpnp_dense(self):
        n = 5
        a = generate_random_numpy_array((n, n), numpy.float64, seed_value=42)
        ia = dpnp.array(a)
        lo = aslinearoperator(ia)
        x = generate_random_numpy_array((n,), numpy.float64, seed_value=2)
        ix = dpnp.array(x)
        result = lo.rmatvec(ix)
        expected = a.conj().T @ x
        assert_allclose(dpnp.asnumpy(result), expected, atol=1e-12)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_duck_type_with_shape_and_matvec(self):
        n = 4

        class DuckOp:
            shape = (n, n)
            dtype = numpy.dtype(numpy.float64)

            def matvec(self, x):
                return x * 2.0

            def rmatvec(self, x):
                return x * 2.0

        lo = aslinearoperator(DuckOp())
        ix = dpnp.ones(n, dtype=dpnp.float64)
        result = lo.matvec(ix)
        assert_allclose(dpnp.asnumpy(result), numpy.full(n, 2.0), atol=1e-12)

    def test_aslinearoperator_errors(self):
        assert_raises(TypeError, aslinearoperator, "nope")


class TestCg:
    n = 30

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_cg_converges_spd(self, dtype):
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype)
        x, info = cg(ia, ib, rtol=_rtol_for(dtype), maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @with_requires("scipy")
    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_cg_matches_scipy(self, dtype):
        import scipy.sparse.linalg as scipy_sla

        # rtol must respect the dtype's noise floor; asking scipy for
        # 1e-8 on float32/complex64 may make the reference itself
        # return info != 0 because the residual cannot drop further
        # than O(eps * sqrt(n)).
        req_rtol = _rtol_for(dtype)
        a = dpnp.asnumpy(_spd_matrix(self.n, dtype))
        b = dpnp.asnumpy(_rhs(self.n, dtype))
        try:
            x_ref, info_ref = scipy_sla.cg(a, b, rtol=req_rtol, maxiter=500)
        except TypeError:  # scipy < 1.12
            x_ref, info_ref = scipy_sla.cg(a, b, tol=req_rtol, maxiter=500)
        assert info_ref == 0
        x_dp, info = cg(
            dpnp.array(a), dpnp.array(b), rtol=req_rtol, maxiter=500
        )
        assert info == 0
        cmp_tol = 5e-4 if dtype in (dpnp.float32, dpnp.complex64) else 1e-8
        assert_allclose(dpnp.asnumpy(x_dp), x_ref, rtol=cmp_tol, atol=cmp_tol)

    @pytest.mark.parametrize("dtype", [dpnp.float32, dpnp.float64])
    def test_cg_x0_warm_start(self, dtype):
        if not has_support_aspect64() and dtype == dpnp.float64:
            pytest.skip("fp64 is required")
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype)
        x0 = dpnp.ones(self.n, dtype=dtype)
        x, info = cg(ia, ib, x0=x0, rtol=_rtol_for(dtype), maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @pytest.mark.parametrize("dtype", [dpnp.float32, dpnp.float64])
    def test_cg_b_2dim(self, dtype):
        # b with shape (n, 1) must be accepted and flattened internally
        if not has_support_aspect64() and dtype == dpnp.float64:
            pytest.skip("fp64 is required")
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype).reshape(self.n, 1)
        _, info = cg(ia, ib, rtol=1e-8, maxiter=500)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_b_zero(self):
        ia = _spd_matrix(10, dpnp.float64)
        ib = dpnp.zeros(10, dtype=dpnp.float64)
        x, info = cg(ia, ib, rtol=1e-8)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x), numpy.zeros(10), atol=1e-14)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_callback(self):
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        residuals = []

        def cb(xk):
            # cg passes the current iterate as a dpnp array of the
            # full system size.
            assert isinstance(xk, dpnp.ndarray)
            assert xk.shape == (self.n,)
            residuals.append(float(dpnp.linalg.norm(ia @ xk - ib)))

        cg(ia, ib, callback=cb, rtol=1e-10, maxiter=200)
        assert len(residuals) > 0
        # cg residual should be (loosely) non-increasing; allow some
        # slack for floating-point noise and the algorithm's natural
        # roundoff oscillation near convergence.
        for i in range(1, len(residuals)):
            assert residuals[i] <= residuals[i - 1] * 2.0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_atol(self):
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        x, _ = cg(ia, ib, rtol=0.0, atol=1e-1, maxiter=500)
        assert float(dpnp.linalg.norm(ia @ x - ib)) < 1.0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_exact_solution(self):
        # x0 == true solution must return info == 0 immediately
        n = 10
        ia = _spd_matrix(n, dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        x_true = dpnp.array(
            numpy.linalg.solve(dpnp.asnumpy(ia), dpnp.asnumpy(ib))
        )
        _, info = cg(ia, ib, x0=x_true, rtol=1e-12)
        assert info == 0

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_cg_via_linear_operator(self, dtype):
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype)
        lo = aslinearoperator(ia)
        x, info = cg(lo, ib, rtol=_rtol_for(dtype), maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_maxiter_nonconvergence(self):
        ia = _spd_matrix(50, dpnp.float64)
        ib = _rhs(50, dpnp.float64)
        _, info = cg(ia, ib, rtol=1e-15, atol=0.0, maxiter=1)
        assert info != 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_breakdown_rank_deficient_returns_positive_info(self):
        # Rank-deficient A (PSD but not PD: row/col 0 is zero) causes
        # CG to break down rather than simply fail to converge within
        # maxiter. info must still be a positive, non-zero code.
        n = 8
        a = numpy.eye(n, dtype=numpy.float64)
        a[0, 0] = 0.0
        ia = dpnp.asarray(a)
        ib = dpnp.ones(n, dtype=dpnp.float64)
        _, info = cg(ia, ib, rtol=1e-12, atol=0.0, maxiter=20)
        assert info > 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_diag_preconditioner(self):
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        M = aslinearoperator(dpnp.diag(1.0 / dpnp.diag(ia)))
        _, info = cg(ia, ib, M=M, rtol=1e-8, maxiter=500)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_empty_matrix(self):
        # 0x0 matrix is a degenerate edge case scipy handles cleanly;
        # dpnp should too without crashing.
        a = dpnp.empty((0, 0), dtype=dpnp.float64)
        b = dpnp.empty(0, dtype=dpnp.float64)
        x, info = cg(a, b)
        assert info == 0
        assert x.shape == (0,)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_errors(self):
        # Mirrors scipy.sparse.linalg's test_invalid coverage for the
        # validations dpnp's cg / _make_system perform: non-square A,
        # 1-D and 3-D A, b shape, x0 shape, M shape. Each case must
        # surface a clean exception rather than producing garbage.
        ia = _spd_matrix(5, dpnp.float64)
        ib = _rhs(5, dpnp.float64)

        # b length mismatch
        with pytest.raises(ValueError):
            cg(ia, dpnp.ones(6, dtype=dpnp.float64), maxiter=1)

        # 1-D A (not a matrix)
        with pytest.raises(ValueError):
            cg(dpnp.ones(5, dtype=dpnp.float64), ib)

        # non-square A
        with pytest.raises(ValueError):
            cg(dpnp.ones((5, 6), dtype=dpnp.float64), ib)

        # x0 length mismatch
        with pytest.raises(ValueError):
            cg(ia, ib, x0=dpnp.ones(6, dtype=dpnp.float64))

        # b passed as a non-dpnp host array must be rejected
        with pytest.raises(TypeError):
            cg(ia, numpy.ones(5, dtype=numpy.float64))

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_cg_tol_kwarg_compat(self):
        # SciPy deprecated `tol` in favour of `rtol` in 1.12; dpnp's cg
        # keeps `tol` as a back-compat alias. A test ensures the
        # alias is honoured and is not silently ignored.
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        # Use `tol` kwarg explicitly; it must emit a DeprecationWarning
        # yet still produce the same result as `rtol`.
        with pytest.warns(DeprecationWarning):
            x_tol, info_tol = cg(ia, ib, tol=1e-8, maxiter=500)
        x_rtol, info_rtol = cg(ia, ib, rtol=1e-8, maxiter=500)
        assert info_tol == 0
        assert info_rtol == 0
        assert_allclose(
            dpnp.asnumpy(x_tol), dpnp.asnumpy(x_rtol), rtol=1e-12, atol=1e-12
        )


class TestGmres:
    n = 30

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_gmres_converges_diag_dominant(self, dtype):
        ia = _diag_dominant(self.n, dtype)
        ib = _rhs(self.n, dtype)
        x, _ = gmres(
            ia,
            ib,
            rtol=_rtol_for(dtype),
            maxiter=200,
            restart=self.n,
        )
        # Check actual residual rather than info: GMRES with restart
        # can return info > 0 even when the final residual meets rtol.
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @with_requires("scipy")
    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_gmres_matches_scipy(self, dtype):
        import scipy.sparse.linalg as scipy_sla

        a = dpnp.asnumpy(_diag_dominant(self.n, dtype))
        b = dpnp.asnumpy(_rhs(self.n, dtype))
        # Same dtype-aware rtol rationale as test_cg_matches_scipy.
        req_rtol = _rtol_for(dtype)
        # Symmetric maxiter on both sides so a missed convergence on
        # one side is a real discrepancy, not an iteration-budget gap.
        common_maxiter = 200
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                x_ref, _ = scipy_sla.gmres(
                    a,
                    b,
                    rtol=req_rtol,
                    restart=self.n,
                    maxiter=common_maxiter,
                )
            except TypeError:  # scipy < 1.12
                x_ref, _ = scipy_sla.gmres(
                    a,
                    b,
                    tol=req_rtol,
                    restart=self.n,
                    maxiter=common_maxiter,
                )
        x_dp, info = gmres(
            dpnp.array(a),
            dpnp.array(b),
            rtol=req_rtol,
            restart=self.n,
            maxiter=common_maxiter,
        )
        assert info == 0
        cmp_tol = 5e-3 if dtype in (dpnp.float32, dpnp.complex64) else 1e-7
        assert_allclose(dpnp.asnumpy(x_dp), x_ref, rtol=cmp_tol, atol=cmp_tol)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("restart", [None, 5, 15], ids=["None", "5", "15"])
    def test_gmres_restart_values(self, restart):
        ia = _diag_dominant(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        _, info = gmres(ia, ib, rtol=1e-8, restart=restart, maxiter=100)
        assert info == 0

    @pytest.mark.parametrize("dtype", [dpnp.float32, dpnp.float64])
    def test_gmres_x0_warm_start(self, dtype):
        if not has_support_aspect64() and dtype == dpnp.float64:
            pytest.skip("fp64 is required")
        ia = _diag_dominant(self.n, dtype)
        ib = _rhs(self.n, dtype)
        x0 = dpnp.ones(self.n, dtype=dtype)
        x, _ = gmres(
            ia,
            ib,
            x0=x0,
            rtol=_rtol_for(dtype),
            restart=self.n,
            maxiter=200,
        )
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_b_2dim(self):
        ia = _diag_dominant(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64).reshape(self.n, 1)
        _, info = gmres(ia, ib, rtol=1e-8, restart=self.n, maxiter=100)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_b_zero(self):
        ia = _diag_dominant(10, dpnp.float64)
        ib = dpnp.zeros(10, dtype=dpnp.float64)
        x, info = gmres(ia, ib, rtol=1e-8)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x), numpy.zeros(10), atol=1e-14)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_callback_x(self):
        ia = _diag_dominant(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        captured = []

        def cb(xk):
            # callback_type="x" delivers the current iterate as a
            # dpnp array of full system size.
            assert isinstance(xk, dpnp.ndarray)
            assert xk.shape == (self.n,)
            captured.append(xk)

        gmres(
            ia,
            ib,
            callback=cb,
            callback_type="x",
            rtol=1e-10,
            maxiter=20,
            restart=self.n,
        )
        assert len(captured) > 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_callback_pr_norm(self):
        ia = _diag_dominant(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        values = []

        def cb(r):
            # callback_type="pr_norm" delivers a scalar relative
            # residual; float() must work without an implicit
            # device sync (the solver hands it over as a host value).
            values.append(float(r))

        gmres(
            ia,
            ib,
            callback=cb,
            callback_type="pr_norm",
            rtol=1e-10,
            maxiter=20,
            restart=self.n,
        )
        assert len(values) > 0
        assert all(v >= 0 for v in values)
        # GMRES is monotone in the preconditioned residual; permit a
        # small slack to absorb roundoff near machine precision.
        for i in range(1, len(values)):
            assert values[i] <= values[i - 1] * 2.0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_atol(self):
        ia = _diag_dominant(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        x, _ = gmres(
            ia,
            ib,
            rtol=0.0,
            atol=1e-6,
            restart=self.n,
            maxiter=50,
        )
        assert float(dpnp.linalg.norm(ia @ x - ib)) < 1e-4

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_gmres_via_linear_operator(self, dtype):
        ia = _diag_dominant(self.n, dtype)
        ib = _rhs(self.n, dtype)
        lo = aslinearoperator(ia)
        x, _ = gmres(
            lo,
            ib,
            rtol=_rtol_for(dtype),
            restart=self.n,
            maxiter=200,
        )
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_nonconvergence(self):
        # Ill-conditioned Hilbert matrix + tiny restart must not converge
        n = 48
        idx = numpy.arange(n, dtype=numpy.float64)
        a = 1.0 / (idx[:, None] + idx[None, :] + 1.0)
        rng = numpy.random.default_rng(5)
        b = rng.standard_normal(n)
        ia = dpnp.array(a)
        ib = dpnp.array(b)
        x, info = gmres(ia, ib, rtol=1e-15, atol=0.0, restart=2, maxiter=2)
        rel = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert rel > 1e-12
        assert info != 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_complex_system(self):
        n = 15
        ia = _diag_dominant(n, dpnp.complex128)
        ib = _rhs(n, dpnp.complex128)
        x, _ = gmres(ia, ib, rtol=1e-8, restart=n, maxiter=200)
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < 1e-5

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_empty_matrix(self):
        a = dpnp.empty((0, 0), dtype=dpnp.float64)
        b = dpnp.empty(0, dtype=dpnp.float64)
        x, info = gmres(a, b)
        assert info == 0
        assert x.shape == (0,)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_errors(self):
        # Same coverage shape as test_cg_errors, plus gmres-specific
        # callback_type validation.
        ia = _diag_dominant(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)

        # unknown callback_type
        assert_raises(ValueError, gmres, ia, ib, callback_type="garbage")

        # b length mismatch
        with pytest.raises(ValueError):
            gmres(ia, dpnp.ones(self.n + 1, dtype=dpnp.float64))

        # 1-D A
        with pytest.raises(ValueError):
            gmres(dpnp.ones(self.n, dtype=dpnp.float64), ib)

        # non-square A
        with pytest.raises(ValueError):
            gmres(dpnp.ones((self.n, self.n + 1), dtype=dpnp.float64), ib)

        # x0 length mismatch
        with pytest.raises(ValueError):
            gmres(ia, ib, x0=dpnp.ones(self.n + 1, dtype=dpnp.float64))

        # b passed as a non-dpnp host array must be rejected
        with pytest.raises(TypeError):
            gmres(ia, numpy.ones(self.n, dtype=numpy.float64))

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_restart_clamped_to_n(self):
        # SciPy / dpnp clamp `restart` to min(restart, n). Passing a
        # restart larger than the system size must not error or
        # produce wrong results.
        n = 8
        ia = _diag_dominant(n, dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        x, info = gmres(ia, ib, restart=100, rtol=1e-8, maxiter=200)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < 1e-7

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_x0_exact_solution(self):
        # If x0 already satisfies A @ x0 == b, gmres must report
        # convergence immediately without iterating.
        n = 8
        ia = _diag_dominant(n, dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        x_true = dpnp.array(
            numpy.linalg.solve(dpnp.asnumpy(ia), dpnp.asnumpy(ib))
        )
        _, info = gmres(ia, ib, x0=x_true, rtol=1e-12, restart=n)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_gmres_happy_breakdown(self):
        # A = 2*I: the exact solution x = b / 2 is reachable in a single
        # Krylov step, so the Arnoldi subdiagonal H[1, 0] is zero (happy
        # breakdown). The solver must detect this, truncate the
        # Hessenberg system to the built columns, and return the exact
        # solution instead of feeding a zero/NaN column to lstsq.
        n = 4
        ia = dpnp.diag(dpnp.full(n, 2.0, dtype=dpnp.float64))
        ib = dpnp.ones(n, dtype=dpnp.float64)
        x, info = gmres(ia, ib, restart=n, maxiter=20)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x), numpy.full(n, 0.5), atol=1e-12)


class TestMinres:
    n = 30

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_minres_converges_spd(self, dtype):
        # Covers real symmetric and complex Hermitian positive-definite
        # systems. The complex path exercises the Hermitian (conjugated)
        # Lanczos inner products; a plain, non-conjugated inner product
        # would leave a complex beta1 that float() cannot cast.
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype)
        rtol = _rtol_for(dtype)
        x, info = minres(ia, ib, rtol=rtol, maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_converges_sym_indefinite(self):
        ia = _sym_indefinite(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        x, _ = minres(ia, ib, rtol=1e-8, maxiter=1000)
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < 1e-3

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_complex_hermitian_2x2(self):
        # Pinned regression from the PR review. SciPy's minres is
        # real-symmetric only, so numpy.linalg.solve is the CPU reference.
        a = numpy.array(
            [[2.0 + 0j, 1.0 - 1j], [1.0 + 1j, 3.0 + 0j]],
            dtype=numpy.complex128,
        )
        b = numpy.array([1.0 + 0j, 2.0 + 0j], dtype=numpy.complex128)
        x_ref = numpy.linalg.solve(a, b)

        x_dp, info = minres(dpnp.array(a), dpnp.array(b), rtol=1e-12)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x_dp), x_ref, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("dtype", get_complex_dtypes())
    def test_minres_complex_matches_direct(self, dtype):
        # SciPy's minres is real-symmetric only, so a dense host direct
        # solve is the CPU reference for complex Hermitian systems.
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype)
        x_ref = numpy.linalg.solve(dpnp.asnumpy(ia), dpnp.asnumpy(ib))

        x_dp, info = minres(ia, ib, rtol=_rtol_for(dtype), maxiter=500)
        assert info == 0
        cmp_tol = 5e-4 if dtype == dpnp.complex64 else 1e-8
        assert_allclose(dpnp.asnumpy(x_dp), x_ref, rtol=cmp_tol, atol=cmp_tol)

    @pytest.mark.parametrize("dtype", get_complex_dtypes())
    def test_minres_complex_via_linear_operator(self, dtype):
        ia = _spd_matrix(self.n, dtype)
        ib = _rhs(self.n, dtype)
        lo = aslinearoperator(ia)
        x, info = minres(lo, ib, rtol=_rtol_for(dtype), maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @with_requires("scipy")
    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_matches_scipy(self):
        # Real only: SciPy's minres does not support complex Hermitian
        # systems. Complex coverage is in test_minres_complex_matches_direct.
        import scipy.sparse.linalg as scipy_sla

        a = dpnp.asnumpy(_spd_matrix(self.n, dpnp.float64))
        b = dpnp.asnumpy(_rhs(self.n, dpnp.float64))
        try:
            x_ref, _ = scipy_sla.minres(a, b, rtol=1e-8)
        except TypeError:
            x_ref, _ = scipy_sla.minres(a, b, tol=1e-8)
        x_dp, info = minres(dpnp.array(a), dpnp.array(b), rtol=1e-8)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x_dp), x_ref, rtol=1e-5, atol=1e-6)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_x0_warm_start(self):
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        x0 = dpnp.zeros(self.n, dtype=dpnp.float64)
        _, info = minres(ia, ib, x0=x0, rtol=1e-8)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_shift(self):
        # shift != 0 solves (A - shift*I) x = b
        a = dpnp.asnumpy(_spd_matrix(self.n, dpnp.float64))
        b = dpnp.asnumpy(_rhs(self.n, dpnp.float64))
        shift = 0.5
        x_dp, info = minres(
            dpnp.array(a), dpnp.array(b), shift=shift, rtol=1e-8
        )
        assert info == 0
        a_shifted = a - shift * numpy.eye(self.n)
        res = numpy.linalg.norm(
            a_shifted @ dpnp.asnumpy(x_dp) - b
        ) / numpy.linalg.norm(b)
        assert res < 1e-4

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_b_zero(self):
        ia = _spd_matrix(10, dpnp.float64)
        ib = dpnp.zeros(10, dtype=dpnp.float64)
        x, info = minres(ia, ib, rtol=1e-8)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x), numpy.zeros(10), atol=1e-14)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_via_linear_operator(self):
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        lo = aslinearoperator(ia)
        _, info = minres(lo, ib, rtol=1e-8)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_callback(self):
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)
        captured = []

        def cb(xk):
            # minres passes the current iterate as a dpnp array of
            # full system size on every Lanczos step.
            assert isinstance(xk, dpnp.ndarray)
            assert xk.shape == (self.n,)
            captured.append(xk)

        minres(ia, ib, callback=cb, rtol=1e-10)
        assert len(captured) > 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_empty_matrix(self):
        a = dpnp.empty((0, 0), dtype=dpnp.float64)
        b = dpnp.empty(0, dtype=dpnp.float64)
        x, info = minres(a, b)
        assert info == 0
        assert x.shape == (0,)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_b_2dim(self):
        # b with shape (n, 1) must be accepted and flattened internally
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64).reshape(self.n, 1)
        _, info = minres(ia, ib, rtol=1e-8, maxiter=500)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_x0_exact_solution(self):
        # If x0 already satisfies A @ x0 == b, minres must report
        # convergence immediately.
        n = 8
        ia = _spd_matrix(n, dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        x_true = dpnp.array(
            numpy.linalg.solve(dpnp.asnumpy(ia), dpnp.asnumpy(ib))
        )
        _, info = minres(ia, ib, x0=x_true, rtol=1e-12)
        assert info == 0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_x0_null_space(self):
        # Large x0 in null(A) with a tiny b: ||A||*||x||*eps >= ||r0||
        # by ~2**27, so the eps stopping test (istop=3) is always hit
        ia = dpnp.array([[1.0, 0.0], [0.0, 0.0]])
        ib = dpnp.full(2, 2.0**-40)
        x0 = dpnp.array([0.0, 2.0**40])
        x, info = minres(ia, ib, x0=x0)
        assert info == 0
        assert_allclose(x.asnumpy(), [2.0**-40, 2.0**40])

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_minres_errors(self):
        # Mirrors test_cg_errors / test_gmres_errors. minres does not
        # accept atol or callback_type, so those are not exercised.
        ia = _spd_matrix(self.n, dpnp.float64)
        ib = _rhs(self.n, dpnp.float64)

        # non-square operator
        lo = aslinearoperator(dpnp.ones((4, 5), dtype=dpnp.float64))
        assert_raises(ValueError, minres, lo, dpnp.ones(4, dtype=dpnp.float64))

        # b length mismatch
        with pytest.raises(ValueError):
            minres(ia, dpnp.ones(self.n + 1, dtype=dpnp.float64))

        # 1-D A
        with pytest.raises(ValueError):
            minres(dpnp.ones(self.n, dtype=dpnp.float64), ib)

        # x0 length mismatch
        with pytest.raises(ValueError):
            minres(ia, ib, x0=dpnp.ones(self.n + 1, dtype=dpnp.float64))

        # b passed as a non-dpnp host array must be rejected
        with pytest.raises(TypeError):
            minres(ia, numpy.ones(self.n, dtype=numpy.float64))


class TestSolversIntegration:
    # Cross-cuts cg / gmres / minres against aslinearoperator(dense)
    # for a few representative sizes, pairing sizes with dtypes.

    @pytest.mark.parametrize(
        "dtype, n", zip_params(get_float_complex_dtypes(), [10, 30, 50])
    )
    def test_cg_spd_via_linearoperator(self, n, dtype):
        ia = _spd_matrix(n, dtype)
        lo = aslinearoperator(ia)
        ib = _rhs(n, dtype)
        x, info = cg(lo, ib, rtol=_rtol_for(dtype), maxiter=n * 10)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @pytest.mark.parametrize(
        "dtype, n", zip_params(get_float_complex_dtypes(), [10, 30])
    )
    def test_gmres_nonsymmetric_via_linearoperator(self, n, dtype):
        ia = _diag_dominant(n, dtype)
        lo = aslinearoperator(ia)
        ib = _rhs(n, dtype)
        x, _ = gmres(lo, ib, rtol=_rtol_for(dtype), restart=n, maxiter=200)
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < _res_bound(dtype)

    @with_requires("scipy")
    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("n", [10, 30])
    def test_minres_spd_via_linearoperator(self, n):
        ia = _spd_matrix(n, dpnp.float64)
        lo = aslinearoperator(ia)
        ib = _rhs(n, dpnp.float64)
        x, info = minres(lo, ib, rtol=1e-8)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < 1e-4


class TestSolversEdgeCases:
    # Sanity-floor checks that fall outside the regular convergence
    # / correctness suites: identity-matrix degenerate-1-iter case,
    # wide-spectrum diagonal matrix (numerical-stability probe),
    # matvec callable that raises (error must propagate cleanly),
    # and the smallest possible n=1 / n=2 systems.

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("solver", [cg, gmres, minres])
    def test_identity_system_one_iter(self, solver):
        # A = I and b arbitrary; the exact solution is x = b and any
        # iterative solver should reach it in at most n iterations
        # (Krylov subspace is trivial). For gmres, A = I triggers an
        # Arnoldi happy breakdown at j=1 (A @ v_1 == v_1 so H[2, 1] = 0);
        # this is detected after the Arnoldi loop from the host-side
        # Hessenberg subdiagonal and the system is truncated to the
        # built columns, so gmres also converges here.
        n = 6
        ia = dpnp.eye(n, dtype=dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        x, info = solver(ia, ib, rtol=1e-12)
        assert info == 0
        assert_allclose(dpnp.asnumpy(x), dpnp.asnumpy(ib), atol=1e-10)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("solver", [cg, minres])
    def test_wide_spectrum_diagonal(self, solver):
        # Diagonal SPD matrix whose eigenvalues span 3 orders of
        # magnitude (cond ~ 1e3) is a stability probe that fits
        # within the typical sqrt(cond) ~ 32 CG iterations for
        # n=30; broader spectra need maxiter > 1000 and are not
        # useful for a smoke test.
        #
        # The assertion uses each solver's own contractual stopping
        # criterion rather than a single ``||r|| / ||b||`` bound:
        # CG (and SciPy's cg) tests ``||r|| / ||b|| <= rtol``, while
        # MINRES (matching SciPy) tests ``||r|| / (||A|| ||x||) <=
        # rtol``. With ||A|| ~ 1e2 on this matrix the two ratios
        # differ by ~||A|| ||x|| / ||b|| ~ 1.4e2, so asserting a
        # single ``||r|| / ||b||`` bound that holds for both would
        # require either tightening ``rtol`` (more iterations for no
        # algorithmic benefit) or a slack constant that hides real
        # regressions. Using the solver's own criterion with a small
        # safety factor catches genuine accuracy drift without
        # baking in the ||A|| ||x|| / ||b|| ratio of this particular
        # input. Verified against SciPy 1.15: both solvers stop at
        # iter 48 (cg) and iter 40 (minres) with the residuals below.
        n = 30
        diag = numpy.logspace(-1, 2, n, dtype=numpy.float64)
        ia = dpnp.asarray(numpy.diag(diag))
        ib = _rhs(n, dpnp.float64)
        rtol = 1e-7
        x, info = solver(ia, ib, rtol=rtol, maxiter=2 * n)
        assert info == 0
        r_norm = float(dpnp.linalg.norm(ia @ x - ib))
        if solver is cg:
            # cg checks ||r|| / ||b||; SciPy reaches ~7e-9 at rtol=1e-7.
            b_norm = float(dpnp.linalg.norm(ib))
            assert r_norm / b_norm < 10 * rtol
        else:
            # minres checks ||r|| / (||A|| ||x||); SciPy reaches ~2e-7.
            # ``ia`` is diagonal here, so ||A||_2 == max(|diag|);
            # computing it that way avoids an unnecessary 30x30 SVD.
            A_norm = float(diag.max())
            x_norm = float(dpnp.linalg.norm(x))
            assert r_norm / (A_norm * x_norm) < 10 * rtol

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("solver", [cg, gmres, minres])
    def test_matvec_callable_raises_propagates(self, solver):
        # A LinearOperator whose matvec raises must surface the
        # exception cleanly rather than being silently swallowed by
        # the solver's loop.
        n = 4

        def bad_matvec(x):
            raise RuntimeError("matvec sentinel")

        lo = LinearOperator((n, n), matvec=bad_matvec, dtype=dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        with pytest.raises(RuntimeError, match="matvec sentinel"):
            solver(lo, ib, rtol=1e-8, maxiter=10)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize(
        "solver, n",
        [
            (cg, 1),
            (cg, 2),
            (minres, 1),
            (minres, 2),
            (gmres, 2),
        ],
    )
    def test_tiny_system(self, solver, n):
        # Smoke test for the smallest possible square systems; many
        # solvers have off-by-one footguns at n == 1. gmres is only
        # exercised at n=2: an n=1 system is mathematically degenerate
        # (x = b / A[0,0], the Krylov subspace is a single point) and
        # the Arnoldi step in _make_compute_hu calls oneMKL gemv with
        # a length-1 vector whose dpctl-reported stride is 0, which
        # the BLAS spec forbids. n=2 still exercises the smallest
        # non-trivial Arnoldi iteration.
        ia = _spd_matrix(n, dpnp.float64)
        ib = _rhs(n, dpnp.float64)
        x, info = solver(ia, ib, rtol=1e-10, maxiter=10)
        assert info == 0
        res = float(dpnp.linalg.norm(ia @ x - ib) / dpnp.linalg.norm(ib))
        assert res < 1e-8


class TestCsrMatrix:
    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_copy_true_does_not_alias_source(self):
        indices = dpnp.array([0, 1, 2, 3], dtype=dpnp.int64)
        indptr = dpnp.arange(5, dtype=dpnp.int64)
        data = dpnp.ones(4, dtype=dpnp.float32)
        m = csr_matrix(
            (data, indices, indptr),
            shape=(4, 4),
            dtype=dpnp.float64,
            copy=True,
        )

        indices[0] = 999
        indptr[1] = 999
        data[0] = 999.0
        assert int(m.indices[0]) == 0
        assert int(m.indptr[1]) == 1
        assert float(m.data[0]) == 1.0

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_copy_false_shares_source(self):
        indices = dpnp.array([0, 1, 2, 3], dtype=dpnp.int64)
        indptr = dpnp.arange(5, dtype=dpnp.int64)
        data = dpnp.ones(4, dtype=dpnp.float64)
        m = csr_matrix((data, indices, indptr), shape=(4, 4), copy=False)

        indices[0] = 999
        assert int(m.indices[0]) == 999

    def test_components_stored_verbatim(self):
        # Matching scipy: components are stored as given, not sorted at
        # construction; has_sorted_indices reports the unsorted state.
        data = dpnp.array([1.0, 2.0, 3.0], dtype=dpnp.float32)
        indices = dpnp.array([2, 0, 1], dtype=dpnp.int64)
        indptr = dpnp.array([0, 3], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(1, 3))
        assert list(dpnp.asnumpy(m.indices)) == [2, 0, 1]
        assert not m.has_sorted_indices

    def test_sort_indices_in_place(self):
        data = dpnp.array([1.0, 2.0, 3.0], dtype=dpnp.float32)
        indices = dpnp.array([2, 0, 1], dtype=dpnp.int64)
        indptr = dpnp.array([0, 3], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(1, 3))
        m.sort_indices()
        assert m.has_sorted_indices
        assert list(dpnp.asnumpy(m.indices)) == [0, 1, 2]
        assert list(dpnp.asnumpy(m.data)) == [2.0, 3.0, 1.0]

    def test_dense_construction_is_sorted(self):
        dense = dpnp.asarray(
            numpy.array([[0.0, 5.0, 0.0], [7.0, 0.0, 3.0]], dtype=numpy.float32)
        )
        m = csr_matrix(dense)
        assert m.has_sorted_indices

    @with_requires("scipy")
    def test_sort_indices_multirow(self):
        import scipy.sparse as sp

        # 3 rows, columns shuffled per row.
        data = dpnp.array([3, 1, 2, 5, 4, 6], dtype=dpnp.float32)
        indices = dpnp.array([2, 0, 1, 3, 1, 4], dtype=dpnp.int64)
        indptr = dpnp.array([0, 3, 4, 6], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(3, 5))
        m.sort_indices()

        ref = sp.csr_matrix(
            (
                numpy.array([3, 1, 2, 5, 4, 6], dtype=numpy.float64),
                numpy.array([2, 0, 1, 3, 1, 4]),
                numpy.array([0, 3, 4, 6]),
            ),
            shape=(3, 5),
        )
        ref.sort_indices()
        assert m.has_sorted_indices
        assert list(dpnp.asnumpy(m.indices)) == list(ref.indices)
        assert list(dpnp.asnumpy(m.data)) == list(ref.data)

    def test_sort_indices_idempotent(self):
        data = dpnp.array([1.0, 2.0, 3.0], dtype=dpnp.float32)
        indices = dpnp.array([2, 0, 1], dtype=dpnp.int64)
        indptr = dpnp.array([0, 3], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(1, 3))
        m.sort_indices()
        idx_after = list(dpnp.asnumpy(m.indices))
        data_after = list(dpnp.asnumpy(m.data))
        m.sort_indices()
        assert m.has_sorted_indices
        assert list(dpnp.asnumpy(m.indices)) == idx_after
        assert list(dpnp.asnumpy(m.data)) == data_after

    def test_sort_indices_int32_key_overflow(self):
        # Indices fit int32, but row * ncols + col does not.
        data = dpnp.array([1.0, 2.0, 3.0, 4.0], dtype=dpnp.float32)
        indices = dpnp.array([7, 5, 9, 2], dtype=dpnp.int32)
        indptr = numpy.full(3002, 2, dtype=numpy.int32)
        indptr[:2] = 0
        indptr[-1] = 4
        m = csr_matrix(
            (data, indices, dpnp.asarray(indptr)), shape=(3001, 10**6)
        )
        m.sort_indices()
        assert m.indices.dtype == dpnp.int32
        assert list(dpnp.asnumpy(m.indices)) == [5, 7, 2, 9]
        assert list(dpnp.asnumpy(m.data)) == [2.0, 1.0, 4.0, 3.0]

    @pytest.mark.parametrize(
        "shape",
        [(7, (2**63 - 1) // 7), (2, 2**62), (3, 2**62)],
        ids=["below-int64-key", "at-int64-key", "above-int64-key"],
    )
    def test_sort_indices_huge_shape(self, shape):
        nrows, ncols = shape
        data = dpnp.array([1.0, 2.0, 3.0, 4.0], dtype=dpnp.float32)
        indices = dpnp.array([ncols - 1, 5, ncols - 2, 0], dtype=dpnp.int64)
        indptr = numpy.full(nrows + 1, 2, dtype=numpy.int64)
        indptr[0] = 0
        indptr[-1] = 4
        m = csr_matrix((data, indices, dpnp.asarray(indptr)), shape=shape)
        m.sort_indices()
        assert list(dpnp.asnumpy(m.indices)) == [5, ncols - 1, 0, ncols - 2]
        assert list(dpnp.asnumpy(m.data)) == [2.0, 1.0, 4.0, 3.0]

    def test_check_sorted_detects_sorted_components(self):
        # Already-sorted components; lazy _check_sorted must report True.
        data = dpnp.array([1.0, 2.0, 3.0, 4.0], dtype=dpnp.default_float_type())
        indices = dpnp.array([0, 2, 1, 3], dtype=dpnp.int64)
        indptr = dpnp.array([0, 2, 4], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(2, 4))
        assert m.has_sorted_indices

    @pytest.mark.parametrize("wrap", [dpnp.asarray, dpt.asarray])
    def test_construct_from_dense_array_types(self, wrap):
        # Dense construction accepts both dpnp.ndarray and usm_ndarray.
        a = numpy.array([[0.0, 5.0, 0.0], [7.0, 0.0, 3.0]], dtype=numpy.float32)
        m = csr_matrix(wrap(a))
        assert m.shape == (2, 3)
        assert_allclose(dpnp.asnumpy(m.toarray()), a)

    @pytest.mark.parametrize("wrap", [dpnp.asarray, dpt.asarray])
    def test_construct_from_component_array_types(self, wrap):
        # Component construction accepts both dpnp.ndarray and usm_ndarray.
        data = wrap(numpy.array([1.0, 2.0, 3.0], dtype=numpy.float32))
        indices = wrap(numpy.array([0, 1, 2], dtype=numpy.int64))
        indptr = wrap(numpy.array([0, 2, 3], dtype=numpy.int64))
        m = csr_matrix((data, indices, indptr), shape=(2, 3))
        expected = numpy.array(
            [[1.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=numpy.float32
        )
        assert_allclose(dpnp.asnumpy(m.toarray()), expected)

    @pytest.mark.parametrize("wrap", [dpnp.asarray, dpt.asarray])
    def test_dot_accepts_usm_ndarray(self, wrap):
        a = numpy.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=numpy.float32)
        m = csr_matrix(dpnp.asarray(a))
        x = numpy.array([1.0, 2.0, 3.0], dtype=numpy.float32)
        y = m.dot(wrap(x))
        assert_allclose(dpnp.asnumpy(y), a @ x)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_dot_noncontiguous_x(self):
        # Regression test: a strided x (e.g. a sliced view) must be
        # packed to contiguous before reaching oneMKL, not read with
        # its native stride. Exact repro from the PR review comment:
        # a sliced ``x = dpnp.arange(6)[::2]`` fed to a 3x3 csr_matrix
        # used to silently read the wrong elements of the underlying
        # length-6 buffer instead of the logical length-3 vector.
        a = numpy.array(
            [[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]],
            dtype=numpy.float64,
        )
        m = csr_matrix(dpnp.asarray(a))
        x_full = dpnp.arange(6, dtype=dpnp.float64)
        x = x_full[::2]
        assert not x.flags.c_contiguous
        y = m.dot(x)
        expected = a @ numpy.arange(6, dtype=numpy.float64)[::2]
        assert_allclose(dpnp.asnumpy(y), expected)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_dot_noncontiguous_x_larger_stride(self):
        # Same hazard with a coarser stride and a rectangular matrix,
        # so the fix isn't just verified for stride 2 / square shape.
        a = numpy.array(
            [[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 4.0]], dtype=numpy.float64
        )
        m = csr_matrix(dpnp.asarray(a))
        x_full = dpnp.arange(12, dtype=dpnp.float64)
        x = x_full[::3]
        assert x.shape[0] == 4
        assert not x.flags.c_contiguous
        y = m.dot(x)
        expected = a @ numpy.arange(12, dtype=numpy.float64)[::3]
        assert_allclose(dpnp.asnumpy(y), expected)

    def test_dot_unsupported_dtype_raises(self):
        # No dense fallback: an unsupported value dtype must raise.
        data = dpnp.ones(2, dtype=dpnp.int32)
        indices = dpnp.array([0, 1], dtype=dpnp.int64)
        indptr = dpnp.array([0, 1, 2], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(2, 2))
        x = dpnp.ones(2, dtype=dpnp.int32)
        with pytest.raises(TypeError):
            m.dot(x)

    def test_spmv_compute_rejects_nontrivial_alpha_beta(self):
        # Single cached alpha/beta slot per handle: only 1.0/0.0 accepted.
        import dpctl.utils as dpu

        from dpnp.libtensor import _sparse_impl as si

        n = 4
        dt = dpnp.default_float_type()
        m = csr_matrix(dpnp.eye(n, dtype=dt))
        info = m._ensure_spmv_handle()
        assert info is not None
        _, handle, val_type_id, exec_q = info
        mgr = dpu.SequentialOrderManager[exec_q]
        x = dpnp.ones(n, dtype=dt)
        y = dpnp.empty(n, dtype=dt)
        x_u = dpnp.get_usm_ndarray(x)
        y_u = dpnp.get_usm_ndarray(y)
        depends = mgr.submitted_events
        with pytest.raises(ValueError, match="alpha=1.0"):
            si._sparse_gemv_compute(
                exec_q,
                handle,
                val_type_id,
                0,
                2.0,
                x_u,
                0.0,
                y_u,
                n,
                n,
                depends,
            )
        with pytest.raises(ValueError, match="alpha=1.0"):
            si._sparse_gemv_compute(
                exec_q,
                handle,
                val_type_id,
                0,
                1.0,
                x_u,
                1.0,
                y_u,
                n,
                n,
                depends,
            )
        _, comp_ev = si._sparse_gemv_compute(
            exec_q,
            handle,
            val_type_id,
            0,
            1.0,
            x_u,
            0.0,
            y_u,
            n,
            n,
            depends,
        )
        comp_ev.wait()
        assert_allclose(dpnp.asnumpy(y), numpy.ones(n))

    def test_dot_2d_raises(self):
        a = numpy.eye(3, dtype=numpy.float32)
        m = csr_matrix(dpnp.asarray(a))
        x = dpnp.ones((3, 2), dtype=dpnp.float32)
        with pytest.raises(NotImplementedError):
            m.dot(x)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_construct_empty_by_shape_default_dtype(self):
        m = csr_matrix((5, 3))
        assert m.shape == (5, 3)
        assert m.nnz == 0
        assert m.dtype == dpnp.float64
        assert_allclose(dpnp.asnumpy(m.toarray()), numpy.zeros((5, 3)))

    def test_construct_empty_by_shape_explicit_dtype(self):
        m = csr_matrix((4, 4), dtype=dpnp.float32)
        assert m.shape == (4, 4)
        assert m.nnz == 0
        assert m.dtype == dpnp.float32

    def test_construct_components_shape_inferred(self):
        data = dpnp.array([1.0, 2.0, 3.0], dtype=dpnp.float32)
        indices = dpnp.array([0, 2, 1], dtype=dpnp.int64)
        indptr = dpnp.array([0, 2, 3], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr))
        # 2 rows from indptr; 3 cols from max(indices)+1.
        assert m.shape == (2, 3)
        expected = numpy.array(
            [[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=numpy.float32
        )
        assert_allclose(dpnp.asnumpy(m.toarray()), expected)

    @pytest.mark.parametrize(
        "op",
        [
            lambda m: m[0],
            lambda m: m + m,
            lambda m: m - m,
            lambda m: m * 2,
            lambda m: m.transpose(),
            lambda m: m.T,
            lambda m: m.conj(),
            lambda m: m.conjugate(),
            lambda m: m.sum(),
            lambda m: m.tocsc(),
            lambda m: m.tocoo(),
            lambda m: m.todok(),
        ],
    )
    def test_unsupported_operations_raise(self, op):
        data = dpnp.ones(2, dtype=dpnp.float32)
        indices = dpnp.array([0, 1], dtype=dpnp.int64)
        indptr = dpnp.array([0, 1, 2], dtype=dpnp.int64)
        m = csr_matrix((data, indices, indptr), shape=(2, 2))
        with pytest.raises(NotImplementedError):
            op(m)

    # Cached-handle reuse must stay correct across matvecs.
    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_dot_handle_reuse_multiple_matvecs(self, dtype):
        n = 32
        a = generate_random_numpy_array((n, n), dtype, seed_value=42)
        mask = generate_random_numpy_array((n, n), dtype, seed_value=7)
        a[numpy.abs(mask) < 0.5] = 0
        m = csr_matrix(dpnp.asarray(a))
        for i in range(32):
            x = generate_random_numpy_array((n,), dtype, seed_value=100 + i)
            y = m.dot(dpnp.asarray(x))
            # SpMV accumulates in a different order than the dense
            # reference; loosen the resolution factor accordingly.
            assert_dtype_allclose(y, a @ x, factor=64)

    def test_sparse_rmatvec_not_implemented(self):
        # Adjoint / rmatvec is not supported for sparse csr operators.
        n = 8
        a = generate_random_numpy_array((n, n), dpnp.float32, seed_value=11)
        lo = aslinearoperator(csr_matrix(dpnp.asarray(a)))
        x = dpnp.asarray(generate_random_numpy_array((n,), dpnp.float32))
        with pytest.raises(NotImplementedError):
            lo.rmatvec(x)


@with_requires("scipy")
class TestCsrStress:
    # Cross-validate device SpMV against a SciPy CSR oracle over an
    # adversarial matrix population (unsorted / degenerate structure).
    # See _random_csr_components for the generator contract.
    SIZES = [
        (1, 1),
        (1, 8),
        (8, 1),
        (16, 16),
        (24, 8),
        (8, 24),
        (100, 100),
    ]

    # Fully crossed over dtypes and the widest complex type over sizes for
    # int32 / reversed indices; the rest is paired.
    _SPMV_CASES = (
        zip_params(
            ["int64"],
            ["sorted", "shuffled"],
            [SIZES[1]] + SIZES[3:6],
            get_float_complex_dtypes(),
        )
        + zip_params(
            ["int32"], ["reversed"], [SIZES[2]], get_float_complex_dtypes()
        )
        + zip_params(
            ["int32"],
            ["reversed"],
            [SIZES[0], SIZES[6]],
            get_float_complex_dtypes()[-1:],
        )
    )

    @pytest.mark.parametrize("idx_dtype, order, shape, dtype", _SPMV_CASES)
    def test_spmv_structural(self, dtype, shape, order, idx_dtype):
        nrows, ncols = shape
        data_np, indices_np, indptr_np, ref = _random_csr_components(
            nrows,
            ncols,
            density=0.1,
            dtype=dtype,
            order=order,
            idx_dtype=idx_dtype,
            seed=nrows * 131 + ncols,
        )
        m = _dpnp_csr_from_components(data_np, indices_np, indptr_np, shape)
        x = generate_random_numpy_array((ncols,), dtype, seed_value=17)
        y = m.dot(dpnp.asarray(x))
        # SpMV accumulation order differs from the dense reference.
        assert_dtype_allclose(y, ref @ x, factor=64)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    def test_reuse_on_adversarial_input(self, dtype):
        # Reuse stress on the hardest structural input:
        # 100x100, shuffled columns + stored zeros.
        n = 100
        data_np, indices_np, indptr_np, ref = _random_csr_components(
            n,
            n,
            density=0.05,
            dtype=dtype,
            order="shuffled",
            idx_dtype="int64",
            seed=4242,
        )
        m = _dpnp_csr_from_components(data_np, indices_np, indptr_np, (n, n))
        for i in range(32):
            x = generate_random_numpy_array((n,), dtype, seed_value=700 + i)
            assert_dtype_allclose(m.dot(dpnp.asarray(x)), ref @ x, factor=64)


@with_requires("scipy")
class TestCsrSolverStress:
    # End-to-end: iterative solvers over sparse systems, exercising the
    # full SpMV-through-solver stack rather than isolated matvecs.
    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("solver", [cg, minres])
    @pytest.mark.parametrize("dtype", [dpnp.float64])
    def test_symmetric_solver_sparse(self, solver, dtype):
        import scipy.sparse as sp

        n = 100
        dense = _spd_matrix(n, dtype, seed=321)
        a_np = dpnp.asnumpy(dense)
        a_np[numpy.abs(a_np) < 0.15] = 0
        # Re-symmetrize and reinforce the diagonal so the sparsified
        # system stays SPD / symmetric for cg / minres.
        a_np = 0.5 * (a_np + a_np.T)
        a_np += n * numpy.eye(n)
        ref = sp.csr_matrix(a_np)
        m = csr_matrix(dpnp.asarray(a_np))
        b = _rhs(n, dtype, seed=9)
        x, info = solver(m, b, rtol=1e-10, maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(m.dot(x) - b) / dpnp.linalg.norm(b))
        assert res < 1e-6

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("dtype", [dpnp.float64])
    def test_gmres_general_sparse(self, dtype):
        n = 100
        dense = _diag_dominant(n, dtype, seed=654)
        a_np = dpnp.asnumpy(dense)
        a_np[numpy.abs(a_np) < 0.01] = 0
        a_np += n * numpy.eye(n)
        m = csr_matrix(dpnp.asarray(a_np))
        b = _rhs(n, dtype, seed=13)
        x, info = gmres(m, b, rtol=1e-10, maxiter=500)
        assert info == 0
        res = float(dpnp.linalg.norm(m.dot(x) - b) / dpnp.linalg.norm(b))
        assert res < 1e-6
