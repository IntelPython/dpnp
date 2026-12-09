import numpy
import pytest
from numpy.testing import assert_allclose, assert_equal

import dpnp

from .helper import (
    assert_dtype_allclose,
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_dtypes,
    has_support_aspect64,
    zip_params,
)
from .third_party.cupy.testing import installed, with_requires

_COMMON_FUNCS = ["erf", "erfc", "erfcx"]
_INVERSE_FUNCS = ["erfinv", "erfcinv", "ndtri"]


def _dtype_func_cases(funcs):
    # bool and float32 are crossed with every function, the other dtypes are
    # paired with them
    crossed = [dpnp.bool, dpnp.float32]
    rest = [
        dt
        for dt in get_all_dtypes(
            no_none=True, no_float16=False, no_complex=True
        )
        if dt not in crossed
    ]
    return [(dt, f) for dt in crossed for f in funcs] + zip_params(rest, funcs)


@with_requires("scipy")
class TestCommon:
    @pytest.mark.parametrize("dt, func", _dtype_func_cases(_COMMON_FUNCS))
    def test_basic(self, func, dt):
        import scipy.special

        a = generate_random_numpy_array((2, 5), dtype=dt)
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)

        # scipy >= 0.16.0 returns float64, but dpnp returns float32
        to_float32 = dpnp.result_type(dt, dpnp.float32) == dpnp.float32
        only_type_kind = installed("scipy>=0.16.0") and to_float32
        assert_dtype_allclose(
            result, expected, check_only_type_kind=only_type_kind
        )

    @pytest.mark.parametrize("func", _COMMON_FUNCS)
    def test_nan_inf(self, func):
        import scipy.special

        a = numpy.array([numpy.nan, -numpy.inf, numpy.inf])
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("func", _COMMON_FUNCS)
    def test_zeros(self, func):
        import scipy.special

        a = numpy.array([0.0, -0.0])
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)
        assert_allclose(result, expected)
        assert_equal(dpnp.signbit(result), numpy.signbit(expected))

    @pytest.mark.parametrize(
        "dt, func", zip_params(get_complex_dtypes(), _COMMON_FUNCS)
    )
    def test_complex(self, func, dt):
        x = dpnp.empty(5, dtype=dt)
        with pytest.raises(ValueError):
            getattr(dpnp.scipy.special, func)(x)


@with_requires("scipy")
@pytest.mark.parametrize("inverse", [True, False])
class TestConsistency:

    tol = 8 * dpnp.finfo(dpnp.default_float_type()).resolution

    def _check_variant_func(
        self, inverse, func, other_func, rtol, atol=0, data=None
    ):
        if data is not None:
            a = data
        else:
            # TODO: replace with dpnp.random.RandomState, once pareto is added
            rng = numpy.random.RandomState(1234)
            n = 10000
            a = rng.pareto(0.02, n) * (2 * rng.randint(0, 2, n) - 1)
            a = dpnp.array(a)

        if inverse:
            # select either ufunc or vm implementation (SYCL or oneMKL call)
            a = a[::-1]

        res = other_func(a)
        mask = dpnp.isfinite(res)
        a = a[mask]

        x, y = func(a), res[mask]
        if not dpnp.allclose(x, y, rtol=rtol, atol=atol):
            # calling numpy testing func, because it's more verbose
            assert_allclose(x.asnumpy(), y.asnumpy(), rtol=rtol, atol=atol)

    @pytest.mark.usefixtures(
        "suppress_overflow_encountered_in_cast_numpy_warnings"
    )
    def test_erfc(self, inverse):
        self._check_variant_func(
            inverse,
            dpnp.scipy.special.erfc,
            lambda z: 1 - dpnp.scipy.special.erf(z),
            rtol=self.tol,
            atol=self.tol,
        )

    @pytest.mark.usefixtures(
        "suppress_overflow_encountered_in_cast_numpy_warnings"
    )
    def test_erfcx(self, inverse):
        self._check_variant_func(
            inverse,
            dpnp.scipy.special.erfcx,
            lambda z: dpnp.exp(z * z) * dpnp.scipy.special.erfc(z),
            rtol=10 * self.tol,
        )

    def test_erfinv(self, inverse):
        self._check_variant_func(
            inverse,
            dpnp.scipy.special.erfinv,
            lambda z: dpnp.scipy.special.erfcinv(1 - z),
            rtol=self.tol,
            data=dpnp.linspace(-1, 1, 101),
        )

    def test_ndtri(self, inverse):
        self._check_variant_func(
            inverse,
            dpnp.scipy.special.ndtri,
            lambda z: -numpy.sqrt(2) * dpnp.scipy.special.erfcinv(2 * z),
            rtol=10 * self.tol,
            data=dpnp.linspace(0, 1, 101),
        )


@with_requires("scipy")
class TestInverse:

    @pytest.mark.parametrize("dt, func", _dtype_func_cases(_INVERSE_FUNCS))
    def test_literal_values(self, func, dt):
        import scipy.special

        a = numpy.array(
            [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=dt
        )
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("func", _INVERSE_FUNCS)
    def test_bound_values(self, func):
        import scipy.special

        a = numpy.array([-1, 0, 1, -100, 100, 0, 1, 2, -100, 100])
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("func", _INVERSE_FUNCS)
    def test_small_values(self, func):
        import scipy.special

        a = numpy.array(
            [1e-20, 1e-15, 1e-14, 1e-10, 1e-8, 0.9e-7, 1.1e-7, 1e-6]
        )
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "dt, func", zip_params(get_complex_dtypes(), _INVERSE_FUNCS)
    )
    def test_complex(self, func, dt):
        x = dpnp.empty(5, dtype=dt)
        with pytest.raises(ValueError):
            getattr(dpnp.scipy.special, func)(x)

    @pytest.mark.parametrize("func", _INVERSE_FUNCS)
    def test_nan_inf(self, func):
        import scipy.special

        a = numpy.array([numpy.nan, -numpy.inf, numpy.inf])
        ia = dpnp.array(a)

        result = getattr(dpnp.scipy.special, func)(ia)
        expected = getattr(scipy.special, func)(a)
        assert_allclose(result, expected)


@with_requires("scipy")
class TestNdtri:
    tol = 100 * dpnp.finfo(dpnp.default_float_type()).eps

    @pytest.mark.skipif(
        not has_support_aspect64(), reason="1e-300 and 1 - 1e-12 need fp64"
    )
    @pytest.mark.parametrize("strided", [False, True])
    def test_tails(self, strided):
        import scipy.special

        # 1e-300 and 1 - 1e-12 are only resolved by the tail expansions
        a = numpy.array([1e-300, 1e-100, 1e-16, 1e-8, 1 - 1e-8, 1 - 1e-12])
        ia = dpnp.array(a)
        if strided:
            # a reversed view skips the oneMKL VM path and runs the kernel
            a, ia = a[::-1], ia[::-1]

        result = dpnp.scipy.special.ndtri(ia)
        expected = scipy.special.ndtri(a)
        assert_dtype_allclose(result, expected)

    def test_symmetry(self):
        a = dpnp.linspace(0.01, 0.49, 25)
        result = dpnp.scipy.special.ndtri(1 - a)
        expected = -dpnp.scipy.special.ndtri(a)
        assert_allclose(result, expected, rtol=self.tol)

    def test_inverse_of_cdf(self):
        # beyond |x| = 3 a float32 p can't resolve x to tol
        x = dpnp.linspace(-3, 3, 25)
        p = 0.5 * (1 + dpnp.scipy.special.erf(x / numpy.sqrt(2)))
        result = dpnp.scipy.special.ndtri(p)
        assert_allclose(result, x, rtol=self.tol, atol=self.tol)

    def test_out(self):
        a = dpnp.linspace(0.1, 0.9, 5)
        out = dpnp.empty_like(a)
        result = dpnp.scipy.special.ndtri(a, out=out)
        assert result is out
        assert_allclose(out, dpnp.scipy.special.ndtri(a))


@with_requires("scipy")
@pytest.mark.parametrize("dt", get_float_dtypes())
# a negative step takes the SYCL kernel instead of oneMKL VM
@pytest.mark.parametrize("step", [1, -1])
class TestErfinv:
    def test_near_zero_and_one(self, dt, step):
        import scipy.special

        eps = numpy.finfo(dt).epsneg
        a = numpy.array(
            [2e-7, -2e-7, 1e-6, 1e-4, 1 - eps, 1 - 3 * eps, eps - 1], dtype=dt
        )
        ia = dpnp.array(a)[::step]

        result = dpnp.scipy.special.erfinv(ia)
        expected = scipy.special.erfinv(a)[::step]
        # relative only: an absolute tolerance would hide the small values
        assert_allclose(result, expected, rtol=8 * numpy.finfo(dt).resolution)

    def test_small(self, dt, step):
        import scipy.special

        # below the threshold of the series used near 0
        a = numpy.array([5e-8, -5e-8, 9e-8, -9e-8], dtype=dt)
        ia = dpnp.array(a)[::step]

        result = dpnp.scipy.special.erfinv(ia)
        expected = scipy.special.erfinv(a)[::step]
        assert_allclose(result, expected, rtol=4 * numpy.finfo(dt).eps)


@with_requires("scipy")
class TestErfcinv:
    @pytest.mark.parametrize("step", [1, -1])
    def test_float32_subnormal(self, step):
        import scipy.special

        # the smallest float32 subnormal and odd multiples of it
        a = numpy.array([1, 3, 5, 2**20 + 1], dtype=numpy.uint32)
        a = a.view(numpy.float32)
        # a negative step takes the SYCL kernel instead of oneMKL VM
        ia = dpnp.array(a)[::step]

        result = dpnp.scipy.special.erfcinv(ia)
        expected = scipy.special.erfcinv(a)[::step]
        tol = 8 * numpy.finfo(numpy.float32).resolution
        assert_allclose(result, expected, rtol=tol)
