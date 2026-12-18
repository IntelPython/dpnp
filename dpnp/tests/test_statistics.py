import itertools

import dpctl
import numpy
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_raises,
    assert_raises_regex,
)

import dpnp
import dpnp.libtensor._statistics_impl as statistics_ext
import dpnp.tensor as dpt
from dpnp.exceptions import ExecutionPlacementError, USMAllocationError

from .helper import (
    assert_dtype_allclose,
    factor_to_tol,
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_complex_dtypes,
    get_float_dtypes,
    get_integer_dtypes,
    has_support_aspect64,
    numpy_version,
    zip_params,
)
from .third_party.cupy.testing import with_requires

_RANDOM_DTYPES = get_all_dtypes(no_none=True)


def _dtype_pairs(dtypes):
    # same-dtype pairs plus a rotation to get mixed-dtype pairs
    return zip_params(dtypes, dtypes) + zip_params(
        dtypes, dtypes[1:] + dtypes[:1]
    )


def _random_cases(dtypes, extra):
    # every method runs on all size pairs, `extra` adds the size-dependent
    # paths of the "auto" method
    sizes = [(a, v) for a in [1, 100, 10000] for v in [1, 100, 10000]]
    modes = ["full", "valid", "same"]
    cases = [
        (method, *case)
        for method in ["auto", "direct", "fft"]
        for case in zip_params(dtypes, modes, *zip(*sizes))
    ] + extra
    return list(dict.fromkeys(cases))


class TestAverage:
    @pytest.mark.parametrize(
        "dtype, axis, returned",
        zip_params(get_all_dtypes(no_none=True), [None, 0, 1], [True, False]),
    )
    def test_avg_no_wgt(self, dtype, axis, returned):
        a = generate_random_numpy_array((2, 3), dtype)
        ia = dpnp.array(a)

        result = dpnp.average(ia, axis=axis, returned=returned)
        expected = numpy.average(a, axis=axis, returned=returned)
        if returned:
            assert_dtype_allclose(result[0], expected[0])
            assert_dtype_allclose(result[1], expected[1])
        else:
            assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "dtype, axis, returned",
        zip_params(
            get_all_dtypes(no_none=True), [None, 0, 1, (0, 1)], [True, False]
        ),
    )
    def test_avg(self, dtype, axis, returned):
        a = generate_random_numpy_array((2, 3), dtype)
        w = generate_random_numpy_array((2, 3), dtype, low=0, high=10)
        ia = dpnp.array(a)
        iw = dpnp.array(w)

        result = dpnp.average(ia, axis=axis, weights=iw, returned=returned)
        expected = numpy.average(a, axis=axis, weights=w, returned=returned)

        if returned:
            assert_dtype_allclose(result[0], expected[0])
            assert_dtype_allclose(result[1], expected[1])
        else:
            assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "weight",
        [[[3, 1, 2], [3, 4, 2]], ((3, 1, 2), (3, 4, 2))],
        ids=["list", "tuple"],
    )
    def test_avg_weight_array_like(self, weight):
        ia = dpnp.array([[1, 1, 2], [3, 4, 5]])
        a = dpnp.asnumpy(ia)

        res = dpnp.average(ia, weights=weight)
        exp = numpy.average(a, weights=weight)
        assert_dtype_allclose(res, exp)

    def test_avg_weight_1D(self):
        ia = dpnp.arange(12).reshape(3, 4)
        wgt = [1, 2, 3]
        a = dpnp.asnumpy(ia)

        res = dpnp.average(ia, axis=0, weights=wgt)
        exp = numpy.average(a, axis=0, weights=wgt)
        assert_dtype_allclose(res, exp)

    @pytest.mark.parametrize("dtype", get_all_dtypes(no_bool=True))
    def test_avg_strided(self, dtype):
        a = generate_random_numpy_array(20, dtype)
        w = generate_random_numpy_array(20, dtype)
        ia = dpnp.array(a)
        iw = dpnp.array(w)

        result = dpnp.average(ia[::-1], weights=iw[::-1])
        expected = numpy.average(a[::-1], weights=w[::-1])
        assert_dtype_allclose(result, expected)

        result = dpnp.average(ia[::2], weights=iw[::2])
        expected = numpy.average(a[::2], weights=w[::2])
        assert_dtype_allclose(result, expected)

    def test_avg_error(self):
        a = dpnp.arange(5)
        w = dpnp.zeros(5)
        # Weights sum to zero
        with pytest.raises(ZeroDivisionError):
            dpnp.average(a, weights=w)

        a = dpnp.arange(12).reshape(3, 4)
        w = dpnp.ones(12)
        # Axis must be specified when shapes of input array and weights differ
        with pytest.raises(TypeError):
            dpnp.average(a, weights=w)

        a = dpnp.arange(12).reshape(3, 4)
        w = dpnp.ones(12).reshape(2, 6)
        # 1D weights expected when shapes of input array and weights differ.
        with pytest.raises(TypeError):
            dpnp.average(a, axis=0, weights=w)

        a = dpnp.arange(12).reshape(3, 4)
        w = dpnp.ones(12)
        # Length of weights not compatible with specified axis.
        with pytest.raises(ValueError):
            dpnp.average(a, axis=0, weights=w)

        a = dpnp.arange(12, sycl_queue=dpctl.SyclQueue())
        w = dpnp.ones(12, sycl_queue=dpctl.SyclQueue())
        # Execution placement can not be unambiguously inferred
        with pytest.raises(ValueError):
            dpnp.average(a, axis=0, weights=w)


class TestConvolve:
    DT = get_all_dtypes(no_bool=True)

    @staticmethod
    def _get_kwargs(mode=None, method=None):
        dpnp_kwargs = {}
        numpy_kwargs = {}
        if mode is not None:
            dpnp_kwargs["mode"] = mode
            numpy_kwargs["mode"] = mode
        if method is not None:
            dpnp_kwargs["method"] = method
        return dpnp_kwargs, numpy_kwargs

    @pytest.mark.parametrize(
        "a, v, mode, dtype, method",
        zip_params(
            [[1], [1, 2, 3], [1, 2, 3]],
            [[1, 2, 3], [1], [1, 2]],
            [None, "full", "valid", "same"],
            DT,
            ["auto", "direct", "fft", None],
        )
        + [
            ([1], [1, 2, 3], None, None, None),
        ],
    )
    def test_convolve(self, a, v, mode, dtype, method):
        an = numpy.array(a, dtype=dtype)
        vn = numpy.array(v, dtype=dtype)
        ad = dpnp.array(an)
        vd = dpnp.array(vn)

        dpnp_kwargs, numpy_kwargs = self._get_kwargs(mode, method)

        expected = numpy.convolve(an, vn, **numpy_kwargs)
        result = dpnp.convolve(ad, vd, **dpnp_kwargs)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "method, dtype, mode, a_size, v_size",
        _random_cases(
            _RANDOM_DTYPES,
            [
                ("auto", _RANDOM_DTYPES[4], "full", 100, 10000),
                ("auto", _RANDOM_DTYPES[4], "full", 10000, 10000),
                ("auto", _RANDOM_DTYPES[1], "full", 10000, 10000),
                ("fft", _RANDOM_DTYPES[0], "same", 100, 10000),
            ],
        ),
    )
    def test_convolve_random(self, method, dtype, mode, a_size, v_size):
        if dtype in [numpy.int8, numpy.uint8, numpy.int16, numpy.uint16]:
            pytest.skip("avoid overflow.")
        an = generate_random_numpy_array(
            a_size, dtype, low=-3, high=3, probability=0.9, seed_value=0
        )
        vn = generate_random_numpy_array(
            v_size, dtype, low=-3, high=3, probability=0.9, seed_value=1
        )

        ad = dpnp.array(an)
        vd = dpnp.array(vn)

        dpnp_kwargs, numpy_kwargs = self._get_kwargs(mode, method)

        result = dpnp.convolve(ad, vd, **dpnp_kwargs)
        expected = numpy.convolve(an, vn, **numpy_kwargs)

        if method != "fft" and (
            dpnp.issubdtype(dtype, dpnp.integer) or dtype == dpnp.bool
        ):
            # For 'direct' and 'auto' methods, we expect exact results for integer types
            assert_array_equal(result, expected)
        else:
            if method == "direct":
                # For 'direct' method we can use standard validation
                # acceptable error depends on the kernel size
                # while error grows linearly with the kernel size,
                # this empirically found formula provides a good balance
                # the resulting factor is 40 for kernel size = 1,
                # 400 for kernel size = 100 and 4000 for kernel size = 10000
                factor = int(40 * (min(a_size, v_size) ** 0.5))
                assert_dtype_allclose(result, expected, factor=factor)
            else:
                rdtype = result.dtype
                if dpnp.issubdtype(rdtype, dpnp.integer):
                    # 'fft' do its calculations in float
                    # and 'auto' could use fft
                    # also assert_dtype_allclose for integer types is
                    # always check for exact match
                    rdtype = dpnp.default_float_type(ad.device)

                result = result.astype(rdtype)

                if rdtype == dpnp.bool:
                    result = result.astype(dpnp.int32)
                    rdtype = result.dtype

                expected = expected.astype(rdtype)

                factor = 1000
                rtol = atol = factor_to_tol(rdtype, factor)
                invalid = numpy.logical_not(
                    numpy.isclose(
                        result.asnumpy(), expected, rtol=rtol, atol=atol
                    )
                )

                # When using the 'fft' method, we might encounter outliers.
                # This usually happens when the resulting array contains values close to zero.
                # For these outliers, the relative error can be significant.
                # We can tolerate a few such outliers.
                # max_outliers = 10 if expected.size > 1 else 0
                max_outliers = 10 if expected.size > 1 else 0
                if invalid.sum() > max_outliers:
                    # we already failed check,
                    # call assert_dtype_allclose just to report error nicely
                    assert_dtype_allclose(result, expected, factor=factor)

    def test_convolve_mode_error(self):
        a = dpnp.arange(5)
        v = dpnp.arange(3)

        # invalid mode
        with pytest.raises(ValueError):
            dpnp.convolve(a, v, mode="unknown")

    @pytest.mark.parametrize("a, v", [([], [1]), ([1], []), ([], [])])
    def test_convolve_empty(self, a, v):
        a = dpnp.asarray(a)
        v = dpnp.asarray(v)

        with pytest.raises(ValueError):
            dpnp.convolve(a, v)

    @pytest.mark.parametrize("a, v", [([1], 2), (3, [4]), (5, 6)])
    def test_convolve_scalar(self, a, v):
        an = numpy.asarray(a, dtype=numpy.float32)
        vn = numpy.asarray(v, dtype=numpy.float32)

        ad = dpnp.asarray(a, dtype=numpy.float32)
        vd = dpnp.asarray(v, dtype=numpy.float32)

        expected = numpy.convolve(an, vn)
        result = dpnp.convolve(ad, vd)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "a, v",
        [
            ([[1, 2], [2, 3]], [1]),
            ([1], [[1, 2], [2, 3]]),
            ([[1, 2], [2, 3]], [[1, 2], [2, 3]]),
        ],
    )
    def test_convolve_shape_error(self, a, v):
        a = dpnp.asarray(a)
        v = dpnp.asarray(v)

        with pytest.raises(ValueError):
            dpnp.convolve(a, v)

    @pytest.mark.parametrize("size", [2, 10**1, 10**2, 10**3, 10**4, 10**5])
    def test_convolve_different_sizes(self, size):
        a = generate_random_numpy_array(
            size, dtype=numpy.float32, low=0, high=1, seed_value=0
        )
        v = generate_random_numpy_array(
            size // 2, dtype=numpy.float32, low=0, high=1, seed_value=1
        )

        ad = dpnp.array(a)
        vd = dpnp.array(v)

        expected = numpy.convolve(a, v)
        result = dpnp.convolve(ad, vd, method="direct")

        assert_dtype_allclose(result, expected, factor=20)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    @pytest.mark.parametrize("v_size", [3, 70])
    @pytest.mark.parametrize("pos", [0, -1])
    @pytest.mark.parametrize("val", [numpy.inf, numpy.nan])
    def test_convolve_non_finite(self, dtype, mode, v_size, pos, val):
        # the zero padding of "full" and "same" must not meet the inf or nan
        an = numpy.ones(200, dtype=dtype)
        vn = numpy.ones(v_size, dtype=dtype)
        if dpnp.issubdtype(dtype, dpnp.complexfloating):
            val = complex(1, val)  # in the imaginary part only
        vn[pos] = val

        expected = numpy.convolve(an, vn, mode=mode)
        result = dpnp.convolve(
            dpnp.array(an), dpnp.array(vn), mode=mode, method="direct"
        )
        assert_array_equal(result, expected)

    def test_convolve_another_sycl_queue(self):
        a = dpnp.arange(5, sycl_queue=dpctl.SyclQueue())
        v = dpnp.arange(3, sycl_queue=dpctl.SyclQueue())

        with pytest.raises(ValueError):
            dpnp.convolve(a, v)

    def test_convolve_unkown_method(self):
        a = dpnp.arange(5)
        v = dpnp.arange(3)

        with pytest.raises(ValueError):
            dpnp.convolve(a, v, method="unknown")


class TestCorrcoef:
    @pytest.mark.usefixtures(
        "suppress_divide_invalid_numpy_warnings",
        "suppress_dof_numpy_warnings",
    )
    @pytest.mark.parametrize(
        "dtype, rowvar", zip_params(get_all_dtypes(no_none=True), [True, False])
    )
    def test_corrcoef(self, dtype, rowvar):
        ia = dpnp.array([[0, 1, 2], [3, 4, 0]], dtype=dtype)
        a = dpnp.asnumpy(ia)

        expected = numpy.corrcoef(a, rowvar=rowvar)
        result = dpnp.corrcoef(ia, rowvar=rowvar)

        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures(
        "suppress_divide_invalid_numpy_warnings",
        "suppress_dof_numpy_warnings",
        "suppress_mean_empty_slice_numpy_warnings",
    )
    @pytest.mark.parametrize("shape", [(2, 0), (0, 2)])
    def test_corrcoef_empty(self, shape):
        ia = dpnp.empty(shape, dtype=dpnp.int64)
        a = dpnp.asnumpy(ia)

        result = dpnp.corrcoef(ia)
        expected = numpy.corrcoef(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures("suppress_complex_warning")
    @pytest.mark.parametrize(
        "dt_in, dt_out",
        zip_params(get_all_dtypes(no_bool=True), get_float_complex_dtypes()),
    )
    def test_corrcoef_dtype(self, dt_in, dt_out):
        ia = dpnp.array([[0, 1, 2], [3, 4, 0]], dtype=dt_in)
        a = dpnp.asnumpy(ia)

        expected = numpy.corrcoef(a, dtype=dt_out)
        result = dpnp.corrcoef(ia, dtype=dt_out)
        assert_allclose(result, expected, rtol=1e-6)

    @pytest.mark.usefixtures(
        "suppress_divide_invalid_numpy_warnings",
        "suppress_dof_numpy_warnings",
    )
    def test_corrcoef_scalar(self):
        ia = dpnp.array(5)
        a = dpnp.asnumpy(ia)

        result = dpnp.corrcoef(ia)
        expected = numpy.corrcoef(a)
        assert_dtype_allclose(result, expected)


class TestCorrelate:
    DT = get_all_dtypes(no_bool=True)

    @staticmethod
    def _get_kwargs(mode=None, method=None):
        dpnp_kwargs = {}
        numpy_kwargs = {}
        if mode is not None:
            dpnp_kwargs["mode"] = mode
            numpy_kwargs["mode"] = mode
        if method is not None:
            dpnp_kwargs["method"] = method
        return dpnp_kwargs, numpy_kwargs

    @pytest.mark.parametrize(
        "a, v, mode, dtype, method",
        zip_params(
            [[1], [1, 2, 3], [1, 2, 3]],
            [[1, 2, 3], [1], [1, 2]],
            [None, "full", "valid", "same"],
            DT,
            ["auto", "direct", "fft", None],
        )
        + [
            ([1], [1, 2, 3], None, DT[-2], "fft"),
            ([1, 2, 3], [1, 2], None, DT[0], "fft"),
        ],
    )
    def test_correlate(self, a, v, mode, dtype, method):
        an = numpy.array(a, dtype=dtype)
        vn = numpy.array(v, dtype=dtype)
        ad = dpnp.array(an)
        vd = dpnp.array(vn)

        dpnp_kwargs, numpy_kwargs = self._get_kwargs(mode, method)

        expected = numpy.correlate(an, vn, **numpy_kwargs)
        result = dpnp.correlate(ad, vd, **dpnp_kwargs)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "method, dtype, mode, a_size, v_size",
        _random_cases(
            _RANDOM_DTYPES,
            [
                ("auto", dt, "full", 100, 10000)
                for dt in _RANDOM_DTYPES
                if dt not in get_float_dtypes()
            ]
            + [("fft", _RANDOM_DTYPES[0], "full", 100, 10000)]
            + [
                ("auto", dt, "valid", 100, 10000)
                for dt in _RANDOM_DTYPES
                if dt not in get_float_dtypes()
            ]
            + [
                ("fft", _RANDOM_DTYPES[0], "valid", 100, 10000),
                ("direct", _RANDOM_DTYPES[-1], "full", 100, 10000),
            ],
        ),
    )
    def test_correlate_random(self, method, dtype, mode, a_size, v_size):
        if dtype in [numpy.int8, numpy.uint8, numpy.int16, numpy.uint16]:
            pytest.skip("avoid overflow.")
        an = generate_random_numpy_array(
            a_size, dtype, low=-3, high=3, probability=0.9, seed_value=0
        )
        vn = generate_random_numpy_array(
            v_size, dtype, low=-3, high=3, probability=0.9, seed_value=1
        )

        ad = dpnp.array(an)
        vd = dpnp.array(vn)

        dpnp_kwargs, numpy_kwargs = self._get_kwargs(mode, method)

        result = dpnp.correlate(ad, vd, **dpnp_kwargs)
        expected = numpy.correlate(an, vn, **numpy_kwargs)

        if method != "fft" and (
            dpnp.issubdtype(dtype, dpnp.integer) or dtype == dpnp.bool
        ):
            # For 'direct' and 'auto' methods, we expect exact results for integer types
            assert_array_equal(result, expected)
        else:
            if method == "direct":
                expected = numpy.correlate(an, vn, **numpy_kwargs)
                # For 'direct' method we can use standard validation
                # acceptable error depends on the kernel size
                # while error grows linearly with the kernel size,
                # this empirically found formula provides a good balance
                # the resulting factor is 40 for kernel size = 1,
                # 400 for kernel size = 100 and 4000 for kernel size = 10000
                factor = int(40 * (min(a_size, v_size) ** 0.5))
                assert_dtype_allclose(result, expected, factor=factor)
            else:
                rdtype = result.dtype
                if dpnp.issubdtype(rdtype, dpnp.integer):
                    # 'fft' do its calculations in float
                    # and 'auto' could use fft
                    # also assert_dtype_allclose for integer types is
                    # always check for exact match
                    rdtype = dpnp.default_float_type(ad.device)

                result = result.astype(rdtype)

                if rdtype == dpnp.bool:
                    result = result.astype(dpnp.int32)
                    rdtype = result.dtype

                expected = expected.astype(rdtype)

                factor = 1000
                rtol = atol = factor_to_tol(rdtype, factor)
                invalid = numpy.logical_not(
                    numpy.isclose(
                        result.asnumpy(), expected, rtol=rtol, atol=atol
                    )
                )

                # When using the 'fft' method, we might encounter outliers.
                # This usually happens when the resulting array contains values close to zero.
                # For these outliers, the relative error can be significant.
                # We can tolerate a few such outliers.
                # max_outliers = 10 if expected.size > 1 else 0
                max_outliers = 10 if expected.size > 1 else 0
                if invalid.sum() > max_outliers:
                    # we already failed check,
                    # call assert_dtype_allclose just to report error nicely
                    assert_dtype_allclose(result, expected, factor=factor)

    def test_correlate_mode_error(self):
        a = dpnp.arange(5)
        v = dpnp.arange(3)

        # invalid mode
        with pytest.raises(ValueError):
            dpnp.correlate(a, v, mode="unknown")

    @pytest.mark.parametrize("a, v", [([], [1]), ([1], []), ([], [])])
    def test_correlate_empty(self, a, v):
        a = dpnp.asarray(a)
        v = dpnp.asarray(v)

        with pytest.raises(ValueError):
            dpnp.correlate(a, v)

    @pytest.mark.parametrize(
        "a, v",
        [
            ([[1, 2], [2, 3]], [1]),
            ([1], [[1, 2], [2, 3]]),
            ([[1, 2], [2, 3]], [[1, 2], [2, 3]]),
        ],
    )
    def test_correlate_shape_error(self, a, v):
        a = dpnp.asarray(a)
        v = dpnp.asarray(v)

        with pytest.raises(ValueError):
            dpnp.correlate(a, v)

    @pytest.mark.parametrize("size", [2, 10**1, 10**2, 10**3, 10**4, 10**5])
    def test_correlate_different_sizes(self, size):
        a = generate_random_numpy_array(
            size, dtype=numpy.float32, low=0, high=1, seed_value=0
        )
        v = generate_random_numpy_array(
            size // 2, dtype=numpy.float32, low=0, high=1, seed_value=1
        )

        ad = dpnp.array(a)
        vd = dpnp.array(v)

        expected = numpy.correlate(a, v)
        result = dpnp.correlate(ad, vd, method="direct")

        assert_dtype_allclose(result, expected, factor=20)

    @pytest.mark.parametrize("dtype", get_float_complex_dtypes())
    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    @pytest.mark.parametrize("v_size", [3, 70])
    @pytest.mark.parametrize("pos", [0, -1])
    @pytest.mark.parametrize("val", [numpy.inf, numpy.nan])
    def test_correlate_non_finite(self, dtype, mode, v_size, pos, val):
        # the zero padding of "full" and "same" must not meet the inf or nan
        an = numpy.ones(200, dtype=dtype)
        vn = numpy.ones(v_size, dtype=dtype)
        if dpnp.issubdtype(dtype, dpnp.complexfloating):
            val = complex(1, val)  # in the imaginary part only
        vn[pos] = val

        expected = numpy.correlate(an, vn, mode=mode)
        result = dpnp.correlate(
            dpnp.array(an), dpnp.array(vn), mode=mode, method="direct"
        )
        assert_array_equal(result, expected)

    def test_correlate_another_sycl_queue(self):
        a = dpnp.arange(5, sycl_queue=dpctl.SyclQueue())
        v = dpnp.arange(3, sycl_queue=dpctl.SyclQueue())

        with pytest.raises(ValueError):
            dpnp.correlate(a, v)

    def test_correlate_unkown_method(self):
        a = dpnp.arange(5)
        v = dpnp.arange(3)

        with pytest.raises(ValueError):
            dpnp.correlate(a, v, method="unknown")


class TestCov:
    @pytest.mark.parametrize(
        "dt", get_all_dtypes(no_none=True, no_complex=True)
    )
    def test_basic(self, dt):
        a = numpy.array([[0, 2], [1, 1], [2, 0]], dtype=dt)
        ia = dpnp.array(a)

        expected = numpy.cov(a.T)
        result = dpnp.cov(ia.T)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("dt", get_complex_dtypes())
    def test_complex(self, dt):
        a = numpy.array([[1, 2, 3], [1j, 2j, 3j]], dtype=dt)
        ia = dpnp.array(a)

        expected = numpy.cov(a)
        result = dpnp.cov(ia)
        assert_allclose(result, expected)

        expected = numpy.cov(a, aweights=numpy.ones(3))
        result = dpnp.cov(ia, aweights=dpnp.ones(3))
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "dt, y_dt",
        zip_params(
            get_all_dtypes(no_none=True, no_complex=True), get_complex_dtypes()
        ),
    )
    def test_y(self, dt, y_dt):
        a = numpy.array([[1, 2, 3]], dtype=dt)
        y = numpy.array([[1j, 2j, 3j]], dtype=y_dt)
        ia, iy = dpnp.array(a), dpnp.array(y)

        expected = numpy.cov(a, y)
        result = dpnp.cov(ia, iy)
        assert_allclose(result, expected)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.parametrize("sh", [None, (0, 2), (2, 0)])
    def test_empty(self, sh):
        a = numpy.array([]).reshape(sh)
        ia = dpnp.array(a)

        expected = numpy.cov(a)
        result = dpnp.cov(ia)
        assert_allclose(result, expected)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_wrong_ddof(self):
        a = numpy.array([[0, 2], [1, 1], [2, 0]])
        ia = dpnp.array(a)

        expected = numpy.cov(a.T, ddof=5)
        result = dpnp.cov(ia.T, ddof=5)
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "dt, rowvar", zip_params(get_float_dtypes(), [True, False])
    )
    def test_1D_rowvar(self, dt, rowvar):
        a = numpy.array([0.3942, 0.5969, 0.7730, 0.9918, 0.7964], dtype=dt)
        y = numpy.array([0.0780, 0.3107, 0.2111, 0.0334, 0.8501])
        ia, iy = dpnp.array(a), dpnp.array(y)

        expected = numpy.cov(a, rowvar=rowvar)
        result = dpnp.cov(ia, rowvar=rowvar)
        assert_allclose(result, expected)

        expected = numpy.cov(a, y, rowvar=rowvar)
        result = dpnp.cov(ia, iy, rowvar=rowvar)
        assert_allclose(result, expected)

    def test_1D_variance(self):
        a = numpy.array([0.3942, 0.5969, 0.7730, 0.9918, 0.7964])
        ia = dpnp.array(a)

        expected = numpy.cov(a, ddof=1)
        result = dpnp.cov(ia, ddof=1)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("freq_data", [[1, 4, 1], [1, 1, 1]])
    def test_fweights(self, freq_data):
        a = numpy.array([0.0, 1.0, 2.0], ndmin=2)
        freq = numpy.array(freq_data)
        ia, ifreq = dpnp.array(a), dpnp.array(freq_data)

        expected = numpy.cov(a, fweights=freq)
        result = dpnp.cov(ia, fweights=ifreq)
        assert_allclose(result, expected)

        a = numpy.array([[0, 2], [1, 1], [2, 0]])
        ia = dpnp.array(a)

        expected = numpy.cov(a.T, fweights=freq)
        result = dpnp.cov(ia.T, fweights=ifreq)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_float_fweights(self, xp):
        a = xp.array([[0, 2], [1, 1], [2, 0]])
        freq = xp.array([1, 4, 1]) + 0.5
        assert_raises(TypeError, xp.cov, a, fweights=freq)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    @pytest.mark.parametrize("sh", [(2, 3), 2])
    def test_fweights_wrong_shapes(self, xp, sh):
        a = xp.array([[0, 2], [1, 1], [2, 0]])
        freq = xp.ones(sh, dtype=xp.int_)
        assert_raises((ValueError, RuntimeError), xp.cov, a.T, fweights=freq)

    @pytest.mark.parametrize("freq", [numpy.array([1, 4, 1]), 2])
    def test_fweights_wrong_type(self, freq):
        a = dpnp.array([[0, 2], [1, 1], [2, 0]]).T
        assert_raises(TypeError, dpnp.cov, a, fweights=freq)

    @pytest.mark.parametrize("weights_data", [[1.0, 4.0, 1.0], [1.0, 1.0, 1.0]])
    def test_aweights(self, weights_data):
        a = numpy.array([[0, 2], [1, 1], [2, 0]])
        weights = numpy.array(weights_data)
        ia, iweights = dpnp.array(a), dpnp.array(weights_data)

        expected = numpy.cov(a.T, aweights=weights)
        result = dpnp.cov(ia.T, aweights=iweights)
        assert_allclose(result, expected)

        expected = numpy.cov(a.T, aweights=3.0 * weights)
        result = dpnp.cov(ia.T, aweights=3.0 * iweights)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    @pytest.mark.parametrize("sh", [(2, 3), 2])
    def test_aweights_wrong_shapes(self, xp, sh):
        a = xp.array([[0, 2], [1, 1], [2, 0]])
        weights = xp.ones(sh)
        assert_raises((ValueError, RuntimeError), xp.cov, a.T, aweights=weights)

    @pytest.mark.parametrize("weights", [numpy.array([1.0, 4.0, 1.0]), 2.0])
    def test_aweights_wrong_type(self, weights):
        a = dpnp.array([[0, 2], [1, 1], [2, 0]]).T
        assert_raises(TypeError, dpnp.cov, a, aweights=weights)

    def test_unit_fweights_and_aweights(self):
        a = numpy.array([0.0, 1.0, 2.0], ndmin=2)
        freq = numpy.array([1, 4, 1])
        weights = numpy.ones(3)
        ia, ifreq, iweights = (
            dpnp.array(a),
            dpnp.array(freq),
            dpnp.array(weights),
        )

        # unit weights
        expected = numpy.cov(a, fweights=freq, aweights=weights)
        result = dpnp.cov(ia, fweights=ifreq, aweights=iweights)
        assert_allclose(result, expected)

        a = numpy.array([[0, 2], [1, 1], [2, 0]])
        ia = dpnp.array(a)

        # unit weights
        expected = numpy.cov(a.T, fweights=freq, aweights=weights)
        result = dpnp.cov(ia.T, fweights=ifreq, aweights=iweights)
        assert_allclose(result, expected)

        freq = numpy.ones(3, dtype=numpy.int_)
        ifreq = dpnp.array(freq)

        # unit frequencies and weights
        expected = numpy.cov(a.T, fweights=freq, aweights=weights)
        result = dpnp.cov(ia.T, fweights=ifreq, aweights=iweights)
        assert_allclose(result, expected)

        weights = numpy.array([1.0, 4.0, 1.0])
        iweights = dpnp.array(weights)

        # unit frequencies
        expected = numpy.cov(a.T, fweights=freq, aweights=weights)
        result = dpnp.cov(ia.T, fweights=ifreq, aweights=iweights)
        assert_allclose(result, expected)

        expected = numpy.cov(a.T, fweights=freq, aweights=3.0 * weights)
        result = dpnp.cov(ia.T, fweights=ifreq, aweights=3.0 * iweights)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("dt", get_float_complex_dtypes())
    def test_dtype(self, dt):
        a = numpy.array([[0, 2], [1, 1], [2, 0]])
        ia = dpnp.array(a)

        expected = numpy.cov(a.T, dtype=dt)
        result = dpnp.cov(ia.T, dtype=dt)
        assert_allclose(result, expected)
        assert result.dtype == dt

    @pytest.mark.parametrize(
        "dt, bias", zip_params(get_float_complex_dtypes(), [False, True])
    )
    def test_bias(self, dt, bias):
        a = generate_random_numpy_array((3, 4), dtype=dt)
        ia = dpnp.array(a)

        expected = numpy.cov(a, bias=bias)
        result = dpnp.cov(ia, bias=bias)
        assert_dtype_allclose(result, expected)

        # with rowvar
        expected = numpy.cov(a, rowvar=False, bias=bias)
        result = dpnp.cov(ia, rowvar=False, bias=bias)
        assert_dtype_allclose(result, expected)

        freq = numpy.array([1, 4, 1, 7])
        ifreq = dpnp.array(freq)

        # with frequency
        expected = numpy.cov(a, bias=bias, fweights=freq)
        result = dpnp.cov(ia, bias=bias, fweights=ifreq)
        assert_dtype_allclose(result, expected)

        weights = numpy.array([1.2, 3.7, 5.0, 1.1])
        iweights = dpnp.array(weights)

        # with weights
        expected = numpy.cov(a, bias=bias, aweights=weights)
        result = dpnp.cov(ia, bias=bias, aweights=iweights)
        assert_dtype_allclose(result, expected)

    def test_usm_ndarray(self):
        a = numpy.array([[0, 2], [1, 1], [2, 0]])
        ia = dpt.asarray(a)

        expected = numpy.cov(a.T)
        result = dpnp.cov(ia.T)
        assert_allclose(result, expected)

    # numpy 2.2 properly transposes 2d array when rowvar=False
    @with_requires("numpy>=2.2")
    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_false_rowvar_1x3(self):
        a = numpy.array([[0, 1, 2]])
        ia = dpnp.array(a)

        expected = numpy.cov(a, rowvar=False)
        result = dpnp.cov(ia, rowvar=False)
        assert_allclose(result, expected)

    # numpy 2.2 properly transposes 2d array when rowvar=False
    @with_requires("numpy>=2.2")
    def test_true_rowvar(self):
        a = numpy.ones((3, 1))
        ia = dpnp.array(a)

        expected = numpy.cov(a, ddof=0, rowvar=True)
        result = dpnp.cov(ia, ddof=0, rowvar=True)
        assert_allclose(result, expected)


@pytest.mark.parametrize("func", ["max", "min"])
class TestMaxMin:
    DT = get_all_dtypes(no_none=True)

    @pytest.mark.parametrize(
        "dtype, keepdims, axis",
        zip_params(
            DT,
            [False, True],
            [None, 0, 1, -1, 2, -2, (1, 2), (0, -2)],
        )
        + [(DT[0], False, 1), (DT[1], False, 1)],
    )
    def test_func(self, func, axis, keepdims, dtype):
        a = generate_random_numpy_array((4, 4, 6, 8), dtype=dtype)
        ia = dpnp.array(a)

        expected = getattr(numpy, func)(a, axis=axis, keepdims=keepdims)
        result = getattr(dpnp, func)(ia, axis=axis, keepdims=keepdims)
        assert_dtype_allclose(result, expected)

    def test_out(self, func):
        a = numpy.arange(12, dtype=numpy.float32).reshape((2, 2, 3))
        ia = dpnp.array(a)

        # out is dpnp_array
        expected = getattr(numpy, func)(a, axis=0)
        dpnp_out = dpnp.empty(expected.shape, dtype=expected.dtype)
        result = getattr(dpnp, func)(ia, axis=0, out=dpnp_out)
        assert dpnp_out is result
        assert_allclose(result, expected)

        # out is usm_ndarray
        dpt_out = dpt.empty(expected.shape, dtype=expected.dtype)
        result = getattr(dpnp, func)(ia, axis=0, out=dpt_out)
        assert dpt_out is result.get_array()
        assert_allclose(result, expected)

        # output is numpy array -> Error
        result = numpy.empty_like(expected)
        with pytest.raises(TypeError):
            getattr(dpnp, func)(ia, axis=0, out=result)

        # output has incorrect shape -> Error
        result = dpnp.array(numpy.zeros((4, 2)))
        with pytest.raises(ValueError):
            getattr(dpnp, func)(ia, axis=0, out=result)

    @pytest.mark.usefixtures("suppress_complex_warning")
    @pytest.mark.parametrize(
        "arr_dt, out_dt", _dtype_pairs(get_all_dtypes(no_none=True))
    )
    def test_out_dtype(self, func, arr_dt, out_dt):
        # if out_dt is unsigned, input cannot be signed otherwise overflow occurs
        low = 0 if dpnp.issubdtype(out_dt, dpnp.unsignedinteger) else -10
        a = generate_random_numpy_array((2, 2, 3), dtype=arr_dt, low=low)
        out = numpy.zeros_like(a, shape=(2, 3), dtype=out_dt)
        ia, iout = dpnp.array(a), dpnp.array(out)

        result = getattr(dpnp, func)(ia, out=iout, axis=1)
        expected = getattr(numpy, func)(a, out=out, axis=1)
        assert_dtype_allclose(result, expected)
        assert result is iout

    def test_error(self, func):
        ia = dpnp.arange(5)
        # where is not supported
        with pytest.raises(NotImplementedError):
            getattr(dpnp, func)(ia, where=False)

        # initial is not supported
        with pytest.raises(NotImplementedError):
            getattr(dpnp, func)(ia, initial=6)

    @pytest.mark.parametrize("axis", [None, 0, 1])
    @pytest.mark.parametrize("dtype", get_float_dtypes())
    def test_subnormal(self, func, axis, dtype):
        sub = numpy.finfo(dtype).smallest_subnormal
        # a permutation of -5000..4999, so the extremes are not at the ends
        n = 10**4
        a = ((numpy.arange(n) * 7919 + 1) % n - n // 2).astype(dtype) * sub
        a = a.reshape(100, 100)
        ia = dpnp.array(a)

        result = getattr(dpnp, func)(ia, axis=axis)
        expected = getattr(numpy, func)(a, axis=axis)
        assert_array_equal(result, expected)


class TestMinMax:
    DT = get_all_dtypes(no_none=True, no_float16=False)
    NAN_DT = get_float_complex_dtypes(no_float16=False)

    @pytest.mark.parametrize(
        "dtype, keepdims, axis",
        zip_params(
            DT,
            [False, True],
            [None, 0, 1, -1, 2, -2, (1, 2), (0, -2)],
        )
        # DT is bool, int32, int64, float16, ...
        + [
            (DT[0], True, 0),
            (DT[3], False, 0),
            (DT[1], False, 0),
            (DT[2], False, 0),
        ],
    )
    def test_basic(self, axis, keepdims, dtype):
        a = generate_random_numpy_array((4, 4, 6, 8), dtype=dtype)
        ia = dpnp.array(a)

        result = dpnp.minmax(ia, axis=axis, keepdims=keepdims)
        assert isinstance(result, tuple) and len(result) == 2
        expected = numpy.min(a, axis=axis, keepdims=keepdims)
        assert_dtype_allclose(result[0], expected)
        expected = numpy.max(a, axis=axis, keepdims=keepdims)
        assert_dtype_allclose(result[1], expected)

    # sequential, one work-group and several work-groups per reduction
    @pytest.mark.parametrize("n", [7, 1000, 100_000])
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_none=True, no_float16=False)
    )
    def test_size(self, n, dtype):
        a = generate_random_numpy_array((3, n), dtype=dtype)
        ia = dpnp.array(a)

        for x, ix in [(a, ia), (a[:, ::-2], ia[:, ::-2])]:
            for axis in [None, 0, 1]:
                result = dpnp.minmax(ix, axis=axis)
                assert_dtype_allclose(result[0], numpy.min(x, axis=axis))
                assert_dtype_allclose(result[1], numpy.max(x, axis=axis))

    # several passes over partial results
    @pytest.mark.parametrize(
        "axis, dtype", zip_params([None, 1], [dpnp.int8, dpnp.float32])
    )
    def test_large(self, axis, dtype):
        a = generate_random_numpy_array((2, 6_000_000), dtype=dtype)
        a[0, 123] = -100
        a[1, -5] = 100
        ia = dpnp.array(a)

        result = dpnp.minmax(ia, axis=axis)
        assert_dtype_allclose(result[0], numpy.min(a, axis=axis))
        assert_dtype_allclose(result[1], numpy.max(a, axis=axis))

    # more than 64 * work-group size * max work-group size elements per
    # reduction to run the passes over partial results there, with a reducer
    # of each kind and NaN propagation
    @pytest.mark.parametrize(
        "dtype, nan",
        zip_params([dpnp.int8, dpnp.float32, dpnp.complex64], [False, True])
        + [(dpnp.float32, False)],
    )
    def test_large_multipass(self, dtype, nan):
        if nan and dpnp.issubdtype(dtype, dpnp.integer):
            pytest.skip("no NaN in integer dtypes")

        n = 34_000_000
        try:
            ia = dpnp.zeros(n, dtype=dtype)
        except USMAllocationError:
            pytest.skip("not enough device memory")

        ia[123] = -100
        ia[-5] = 100
        if nan:
            ia[n // 2] = dpnp.nan

        result = dpnp.minmax(ia)
        if nan:
            assert dpnp.isnan(result[0]) and dpnp.isnan(result[1])
        else:
            assert result[0] == -100 and result[1] == 100

    @pytest.mark.parametrize("order", ["C", "F"])
    @pytest.mark.parametrize("axis", [None, 0, 1, 2, (0, 2), (1, 2)])
    def test_layout(self, order, axis):
        a = generate_random_numpy_array((7, 300, 6), order=order)
        ia = dpnp.array(a, order=order)

        for x, ix in [(a, ia), (a[::2, ::-3], ia[::2, ::-3])]:
            result = dpnp.minmax(ix, axis=axis)
            assert_dtype_allclose(result[0], numpy.min(x, axis=axis))
            assert_dtype_allclose(result[1], numpy.max(x, axis=axis))

    @pytest.mark.parametrize("keepdims", [False, True])
    def test_out_strided(self, keepdims):
        a = generate_random_numpy_array((5, 600, 7), dtype=dpnp.int32)
        ia = dpnp.array(a)
        exp_min = numpy.min(a, axis=1, keepdims=keepdims)
        exp_max = numpy.max(a, axis=1, keepdims=keepdims)

        # both outputs with different strides
        out_min = dpnp.empty((5, 14), dtype=ia.dtype)[:, ::2]
        out_max = dpnp.empty((7, 5), dtype=ia.dtype).T
        if keepdims:
            out_min, out_max = out_min[:, None], out_max[:, None]

        result = dpnp.minmax(
            ia, axis=1, keepdims=keepdims, out=(out_min, out_max)
        )
        assert result[0] is out_min and result[1] is out_max
        assert_array_equal(result[0], exp_min)
        assert_array_equal(result[1], exp_max)

    @with_requires("numpy>=2.6.0.dev0")
    @pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
    @pytest.mark.parametrize("dtype", get_all_dtypes(no_none=True))
    def test_numpy(self, axis, dtype):
        a = generate_random_numpy_array((3, 4), dtype=dtype)
        ia = dpnp.array(a)

        result = dpnp.minmax(ia, axis)
        expected = numpy.minmax(a, axis)
        assert_dtype_allclose(result[0], expected[0])
        assert_dtype_allclose(result[1], expected[1])

    @pytest.mark.parametrize(
        "dtype, shape, axis",
        zip_params(
            get_float_complex_dtypes(),
            *zip(
                *itertools.product(
                    [(4, 5), (3, 1000), (3, 100_000)], [None, 0, 1]
                )
            ),
        )
        + [
            (dpnp.float32, (4, 5), 0),
            (dpnp.complex64, (4, 5), 0),
            (get_float_complex_dtypes()[-1], (4, 5), 0),
        ],
    )
    def test_nan(self, axis, shape, dtype):
        a = generate_random_numpy_array(shape, dtype=dtype)
        a[0, 1] = numpy.inf
        a[0, -2] = -numpy.inf
        a[1, 2] = a[-1, -1] = numpy.nan
        ia = dpnp.array(a)

        result = dpnp.minmax(ia, axis=axis)
        assert_dtype_allclose(result[0], numpy.min(a, axis=axis))
        assert_dtype_allclose(result[1], numpy.max(a, axis=axis))

    @pytest.mark.parametrize(
        "n, dtype",
        zip_params([7, 1000, 100_000], NAN_DT)
        + [(7, NAN_DT[1]), (7, NAN_DT[-1])],
    )
    def test_nan_position(self, n, dtype):
        a = generate_random_numpy_array(n, dtype=dtype)
        nans = [numpy.nan]
        if dpnp.issubdtype(dtype, dpnp.complexfloating):
            nans.append(complex(0, numpy.nan))

        for pos in [0, n // 2, -1]:
            for nan in nans:
                x = a.copy()
                x[pos] = nan
                result = dpnp.minmax(dpnp.array(x))
                assert_dtype_allclose(result[0], numpy.min(x))
                assert_dtype_allclose(result[1], numpy.max(x))

    # all items equal to the identity of the other reduction
    @pytest.mark.parametrize("n", [7, 1000, 100_000])
    @pytest.mark.parametrize("dtype", get_integer_dtypes(all_int_types=True))
    def test_integer_limits(self, n, dtype):
        info = numpy.iinfo(dtype)
        for val in [info.min, info.max]:
            a = numpy.full(n, val, dtype=dtype)
            result = dpnp.minmax(dpnp.array(a))
            assert_array_equal(result[0], numpy.min(a))
            assert_array_equal(result[1], numpy.max(a))

    def test_0d(self):
        ia = dpnp.array(3)
        result = dpnp.minmax(ia)
        assert_array_equal(result[0], 3)
        assert_array_equal(result[1], 3)

    def test_usm_ndarray(self):
        a = numpy.array([[3, 1, 2], [5, 0, 4]])
        ia = dpt.asarray(a)

        res_min, res_max = dpnp.minmax(ia, axis=1)
        assert isinstance(res_min, dpnp.ndarray)
        assert isinstance(res_max, dpnp.ndarray)
        assert_array_equal(res_min, numpy.min(a, axis=1))
        assert_array_equal(res_max, numpy.max(a, axis=1))

    def test_out(self):
        a = numpy.arange(12, dtype=numpy.float32).reshape((2, 2, 3))
        ia = dpnp.array(a)
        exp_min, exp_max = numpy.min(a, axis=0), numpy.max(a, axis=0)

        # out is a tuple of dpnp_array
        out = (dpnp.empty_like(ia[0]), dpnp.empty_like(ia[0]))
        result = dpnp.minmax(ia, axis=0, out=out)
        assert result[0] is out[0] and result[1] is out[1]
        assert_allclose(result[0], exp_min)
        assert_allclose(result[1], exp_max)

        # out is a tuple of usm_ndarray
        dpt_out = dpt.empty((2, 3), dtype=ia.dtype)
        out = (dpt_out, dpt.empty_like(dpt_out))
        result = dpnp.minmax(ia, axis=0, out=out)
        assert result[0].get_array() is out[0]
        assert result[1].get_array() is out[1]
        assert_allclose(result[0], exp_min)
        assert_allclose(result[1], exp_max)

        # out has None entry
        out_max = dpnp.empty_like(ia[0])
        result = dpnp.minmax(ia, axis=0, out=(None, out_max))
        assert result[1] is out_max
        assert_allclose(result[0], exp_min)
        assert_allclose(result[1], exp_max)

    def test_out_dtype(self):
        a = numpy.arange(12, dtype=numpy.float32).reshape((3, 4)) - 2.5
        ia = dpnp.array(a)

        out = (dpnp.empty(4, dtype=dpnp.int32), dpnp.empty(4, dtype="i2"))
        result = dpnp.minmax(ia, axis=0, out=out)
        assert result[0] is out[0] and result[1] is out[1]

        expected = numpy.min(a, axis=0, out=numpy.empty(4, dtype=numpy.int32))
        assert_dtype_allclose(result[0], expected)
        expected = numpy.max(a, axis=0, out=numpy.empty(4, dtype="i2"))
        assert_dtype_allclose(result[1], expected)

    def test_out_dtype_narrowing(self):
        a = numpy.array([300, 100])
        ia = dpnp.array(a)

        out = (dpnp.empty((), dtype=dpnp.int8), dpnp.empty((), dtype=dpnp.int8))
        result = dpnp.minmax(ia, out=out)

        # unlike NumPy, the result is cast after the reduction, not the input
        assert_array_equal(result[0], numpy.min(a).astype(numpy.int8))
        assert_array_equal(result[1], numpy.max(a).astype(numpy.int8))

    def test_out_no_axis(self):
        a = numpy.arange(6, dtype=numpy.float32).reshape((2, 3))
        ia = dpnp.array(a)
        expected = numpy.min(a, axis=()), numpy.max(a, axis=())

        out = (dpnp.empty_like(ia), dpnp.empty_like(ia))
        result = dpnp.minmax(ia, axis=(), out=out)
        assert result[0] is out[0] and result[1] is out[1]
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])

        # out overlaps the input
        result = dpnp.minmax(ia, axis=(), out=(ia, None))
        assert result[0] is ia
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])

    @pytest.mark.parametrize("idx", [0, 1])
    def test_out_overlap_input(self, idx):
        # the 1st row holds the maximum of some columns
        a = numpy.array([[5, 1, 9, 3], [1, 7, 0, 2], [2, 3, 4, 8]])
        ia = dpnp.array(a)
        exp_min, exp_max = numpy.min(a, axis=0), numpy.max(a, axis=0)

        out = [None, None]
        out[idx] = ia[0]
        result = dpnp.minmax(ia, axis=0, out=tuple(out))
        assert result[idx] is out[idx]
        assert_array_equal(result[0], exp_min)
        assert_array_equal(result[1], exp_max)

    def test_out_error(self):
        ia = dpnp.arange(12).reshape((3, 4))
        out = dpnp.empty(4, dtype=ia.dtype)

        # out is not a tuple
        with pytest.raises(TypeError, match="must be a tuple"):
            dpnp.minmax(ia, axis=0, out=out)
        with pytest.raises(TypeError, match="must be a tuple"):
            dpnp.minmax(ia, axis=0, out=[out, dpnp.empty_like(out)])

        # out has incorrect number of entries
        with pytest.raises(ValueError, match="exactly two entries"):
            dpnp.minmax(ia, axis=0, out=(out,))
        with pytest.raises(ValueError, match="exactly two entries"):
            dpnp.minmax(ia, axis=0, out=(out, None, None))

        # out entry is numpy array
        with pytest.raises(TypeError):
            dpnp.minmax(ia, axis=0, out=(numpy.empty(4), None))
        with pytest.raises(TypeError):
            dpnp.minmax(ia, axis=0, out=(None, numpy.empty(4)))

        # out entry has incorrect shape
        with pytest.raises(ValueError):
            dpnp.minmax(ia, axis=0, out=(dpnp.empty(3), None))
        with pytest.raises(ValueError):
            dpnp.minmax(ia, axis=0, out=(None, dpnp.empty(3)))

        # out entry is read-only
        out_read_only = dpnp.empty_like(out)
        out_read_only.flags.writable = False
        with pytest.raises(ValueError, match="read-only"):
            dpnp.minmax(ia, axis=0, out=(None, out_read_only))

        # read-only out entry of another dtype is rejected before any write
        ia_orig = ia.copy()
        out_read_only = dpnp.empty(4, dtype=dpnp.default_float_type())
        out_read_only.flags.writable = False
        with pytest.raises(ValueError, match="read-only"):
            dpnp.minmax(ia, axis=0, out=(ia[-1], out_read_only))
        assert_array_equal(ia, ia_orig)

        # out entry is allocated on another queue
        out_q = dpnp.empty_like(out, sycl_queue=dpctl.SyclQueue())
        with pytest.raises(ExecutionPlacementError):
            dpnp.minmax(ia, axis=0, out=(out_q, None))

        # out entries overlap
        with pytest.raises(ValueError, match="cannot overlap"):
            dpnp.minmax(ia, axis=0, out=(out, out))
        buf = dpnp.empty(6, dtype=ia.dtype)
        with pytest.raises(ValueError, match="cannot overlap"):
            dpnp.minmax(ia, axis=0, out=(buf[:4], buf[2:]))

        # unlike NumPy, interleaved out entries are rejected as overlapping
        res = dpnp.empty((4, 2), dtype=ia.dtype)
        with pytest.raises(ValueError, match="cannot overlap"):
            dpnp.minmax(ia, axis=0, out=(res[:, 0], res[:, 1]))

    @pytest.mark.parametrize("axis", [None, 0])
    def test_empty_error(self, axis):
        ia = dpnp.empty((0, 3))
        with pytest.raises(ValueError):
            dpnp.minmax(ia, axis=axis)

    def test_empty(self):
        a = numpy.empty((0, 3), dtype=numpy.float32)
        ia = dpnp.array(a)

        result = dpnp.minmax(ia, axis=1)
        assert_dtype_allclose(result[0], numpy.min(a, axis=1))
        assert_dtype_allclose(result[1], numpy.max(a, axis=1))

    def test_error(self):
        ia = dpnp.arange(5)
        # where is not supported
        with pytest.raises(NotImplementedError):
            dpnp.minmax(ia, where=False)

        # initial is not supported
        with pytest.raises(NotImplementedError):
            dpnp.minmax(ia, initial=6)

        # input is numpy array
        with pytest.raises(TypeError):
            dpnp.minmax(numpy.arange(5))


class TestMean:
    @pytest.mark.parametrize(
        "dtype, axis, keepdims",
        zip_params(
            get_all_dtypes(no_none=True), [None, 0, 1, (0, 1)], [True, False]
        ),
    )
    def test_mean(self, dtype, axis, keepdims):
        a = generate_random_numpy_array((2, 3), dtype)
        ia = dpnp.array(a)

        result = dpnp.mean(ia, axis=axis, keepdims=keepdims)
        expected = numpy.mean(a, axis=axis, keepdims=keepdims)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "dtype, axis, out_shape",
        zip_params(
            get_all_dtypes(no_none=True),
            [0, 1, (0, 1)],
            [(3,), (2,), ()],
        ),
    )
    def test_mean_out(self, dtype, axis, out_shape):
        ia = dpnp.array([[5, 1, 2], [8, 4, 3]], dtype=dtype)
        a = dpnp.asnumpy(ia)

        out_np = numpy.empty_like(a, shape=out_shape)
        out_dp = dpnp.empty_like(ia, shape=out_shape)
        expected = numpy.mean(a, axis=axis, out=out_np)
        result = dpnp.mean(ia, axis=axis, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures(
        "suppress_invalid_numpy_warnings",
        "suppress_mean_empty_slice_numpy_warnings",
    )
    @pytest.mark.parametrize(
        "axis, shape",
        zip_params([0, 1, (0, 1)], [(2, 3), (2, 0), (0, 3)]),
    )
    def test_mean_empty(self, axis, shape):
        ia = dpnp.empty(shape, dtype=dpnp.int64)
        a = dpnp.asnumpy(ia)

        result = dpnp.mean(ia, axis=axis)
        expected = numpy.mean(a, axis=axis)
        assert_allclose(result, expected)

    def test_mean_scalar(self):
        ia = dpnp.array(5)
        a = dpnp.asnumpy(ia)

        result = ia.mean()
        expected = a.mean()
        assert_allclose(result, expected)

    def test_mean_NotImplemented(self):
        ia = dpnp.arange(5)
        with pytest.raises(NotImplementedError):
            dpnp.mean(ia, where=False)


class TestMedian:
    @pytest.mark.parametrize(
        "dtype, size",
        zip_params(get_all_dtypes(no_none=True), [1, 2, 3, 4, 8, 9]),
    )
    def test_basic(self, dtype, size):
        a = generate_random_numpy_array(size, dtype)
        ia = dpnp.array(a)

        expected = numpy.median(a)
        result = dpnp.median(ia)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "axis, keepdims",
        zip_params([None, 0, (-1,), [0, 1], (0, -2, -1)], [True, False]),
    )
    def test_axis(self, axis, keepdims):
        a = generate_random_numpy_array((2, 3, 4))
        ia = dpnp.array(a)

        expected = numpy.median(a, axis=axis, keepdims=keepdims)
        result = dpnp.median(ia, axis=axis, keepdims=keepdims)

        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures(
        "suppress_invalid_numpy_warnings",
        "suppress_mean_empty_slice_numpy_warnings",
    )
    @pytest.mark.parametrize(
        "axis, shape", zip_params([0, 1, (0, 1)], [(2, 0), (0, 3)])
    )
    def test_empty(self, axis, shape):
        a = numpy.empty(shape)
        ia = dpnp.array(a)

        result = dpnp.median(ia, axis=axis)
        expected = numpy.median(a, axis=axis)
        assert_dtype_allclose(result, expected)

    @with_requires("numpy>=2.5.4")
    @pytest.mark.usefixtures("suppress_mean_empty_slice_numpy_warnings")
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_empty_kept_dim(self, keepdims):
        a = numpy.empty((0, 3, 4))
        ia = dpnp.array(a)

        result = dpnp.median(ia, axis=(1, 2), keepdims=keepdims)
        expected = numpy.median(a, axis=(1, 2), keepdims=keepdims)
        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures(
        "suppress_invalid_numpy_warnings",
        "suppress_mean_empty_slice_numpy_warnings",
    )
    @pytest.mark.parametrize(
        "dtype, keepdims",
        zip_params(get_all_dtypes(no_none=True), [False, True]),
    )
    def test_empty_dtype(self, dtype, keepdims):
        a = numpy.empty((3, 0), dtype=dtype)
        ia = dpnp.array(a)

        result = dpnp.median(ia, axis=1, keepdims=keepdims)
        expected = numpy.median(a, axis=1, keepdims=keepdims)
        assert_dtype_allclose(result, expected)
        # the median of an empty complex slice is NaN in both parts
        assert_array_equal(dpnp.isnan(result.imag), numpy.isnan(expected.imag))

    @pytest.mark.usefixtures(
        "suppress_invalid_numpy_warnings",
        "suppress_mean_empty_slice_numpy_warnings",
    )
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_empty_out(self, keepdims):
        a = numpy.empty((3, 0), dtype="i4")
        ia = dpnp.array(a)
        out_shape = (3, 1) if keepdims else (3,)

        out_np = numpy.zeros(out_shape, dtype="f4")
        out_dp = dpnp.zeros(out_shape, dtype="f4")
        expected = numpy.median(a, axis=1, keepdims=keepdims, out=out_np)
        result = dpnp.median(ia, axis=1, keepdims=keepdims, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

        with pytest.raises(ValueError, match="Output array of shape"):
            dpnp.median(ia, axis=1, out=dpnp.empty(4, dtype="f4"))

    @pytest.mark.parametrize(
        "dtype, axis, out_shape",
        zip_params(get_all_dtypes(), [0, 1, (0, 1)], [(3,), (2,), ()]),
    )
    def test_out(self, dtype, axis, out_shape):
        a = numpy.array([[5, 1, 2], [8, 4, 3]], dtype=dtype)
        ia = dpnp.array(a)

        out_np = numpy.empty_like(a, shape=out_shape)
        out_dp = dpnp.empty_like(ia, shape=out_shape)
        expected = numpy.median(a, axis=axis, out=out_np)
        result = dpnp.median(ia, axis=axis, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "dtype, axis",
        zip_params(get_all_dtypes(no_none=True), [None, 1, (0, 2)]),
    )
    def test_out_keepdims(self, dtype, axis):
        a = generate_random_numpy_array((2, 3, 4), dtype=dtype)
        ia = dpnp.array(a)
        out_shape = numpy.median(a, axis=axis, keepdims=True).shape

        out_np = numpy.empty_like(a, shape=out_shape)
        out_dp = dpnp.empty_like(ia, shape=out_shape)
        expected = numpy.median(a, axis=axis, keepdims=True, out=out_np)
        result = dpnp.median(ia, axis=axis, keepdims=True, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", [dpnp.int32, dpnp.complex64])
    def test_out_keepdims_wrong_shape(self, dtype):
        ia = dpnp.ones((4, 3), dtype=dtype)
        out = dpnp.empty(3, dtype=dtype)
        with pytest.raises(ValueError, match="Output array of shape"):
            dpnp.median(ia, axis=0, keepdims=True, out=out)

    def test_0d_array(self):
        a = numpy.array(20)
        ia = dpnp.array(a)

        result = dpnp.median(ia)
        expected = numpy.median(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "axis, keepdims",
        zip_params([None, 0, (0, 1), (0, -2, -1)], [True, False]),
    )
    def test_nan(self, axis, keepdims):
        a = generate_random_numpy_array((2, 3, 4))
        a[0, 0, 0] = a[-1, -1, -1] = numpy.nan
        ia = dpnp.array(a)

        expected = numpy.median(a, axis=axis, keepdims=keepdims)
        result = dpnp.median(ia, axis=axis, keepdims=keepdims)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "axis, keepdims",
        zip_params([None, 0, -1, (0, -2, -1)], [True, False]),
    )
    def test_overwrite_input(self, axis, keepdims):
        a = generate_random_numpy_array((2, 3, 4))
        ia = dpnp.array(a)

        b = a.copy()
        ib = ia.copy()
        expected = numpy.median(
            b, axis=axis, keepdims=keepdims, overwrite_input=True
        )
        result = dpnp.median(
            ib, axis=axis, keepdims=keepdims, overwrite_input=True
        )
        # overwrite_input only allows the input to be modified
        assert not numpy.all(a == b)

        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize(
        "dtype, axis, overwrite_input",
        zip_params(
            get_float_complex_dtypes(),
            [None, (-1,), [0, 1], 0],
            [False, True],
        ),
    )
    def test_usm_ndarray(self, dtype, axis, overwrite_input):
        a = generate_random_numpy_array((2, 3, 4), dtype=dtype)
        ia = dpt.asarray(a)

        expected = numpy.median(a, axis=axis, overwrite_input=overwrite_input)
        result = dpnp.median(ia, axis=axis, overwrite_input=overwrite_input)
        assert_dtype_allclose(result, expected)


class TestMedianSelect:
    DT = get_all_dtypes(no_none=True, no_complex=True, no_float16=False)

    # row lengths reaching the sub-group, the work-group and the multi-group
    # kernels of radix select
    @pytest.mark.parametrize(
        "dtype, duplicates, shape",
        zip_params(
            DT,
            [False, True],
            [(1,), (2,), (4, 3), (5, 64), (3, 65), (6, 1000), (2, 1001)]
            + [(1, 2**16 + 3), (3, 2**17), (2, 2**17 + 1)],
        )
        # the integer dtypes without duplicates on the 2nd and 3rd kernels
        + [
            (dt, False, shape)
            for dt in DT[:3]
            for shape in [(6, 1000), (1, 2**16 + 3)]
        ],
    )
    def test_basic(self, dtype, duplicates, shape):
        rnd = numpy.random.RandomState(81)
        if duplicates or dtype == dpnp.bool:
            a = rnd.randint(0, 4, size=shape).astype(dtype)
        elif dpnp.issubdtype(dtype, dpnp.integer):
            # the median of two large integers must not overflow
            info = numpy.iinfo(dtype)
            a = rnd.randint(info.min, info.max, size=shape, dtype=dtype)
        else:
            a = rnd.standard_normal(size=shape).astype(dtype)
        ia = dpnp.array(a)

        expected = numpy.median(a, axis=-1)
        result = dpnp.median(ia, axis=-1)
        if dpnp.issubdtype(dtype, dpnp.inexact):
            # a tolerance would hide a neighbouring rank in float16
            assert_array_equal(result, expected, strict=True)
        else:
            assert_dtype_allclose(result, expected)

    # the mean of the two middle integers is rounded once, also to float32 as
    # on devices without fp64
    @pytest.mark.parametrize("res_dtype", ["f4", None])
    @pytest.mark.parametrize(
        "row, dtype",
        # the rows beyond the int32 range are on an odd position of int64
        zip_params(
            [
                [-150000001, 151316868],
                [-(2**63), -(2**63) + 1],
                [16777217, 16777218],
                [2**63 - 2, 2**63 - 1],
                [3, 4],
            ],
            get_integer_dtypes(no_unsigned=True),
        ),
    )
    def test_ext_integer_mean(self, row, dtype, res_dtype):
        info = numpy.iinfo(dtype)
        if not all(info.min <= v <= info.max for v in row):
            pytest.skip("values out of range")
        a = numpy.array([row], dtype=dtype)
        src = dpt.asarray(a)
        if res_dtype is None:
            res_dtype = dpnp.default_float_type(sycl_queue=src.sycl_queue)
        dst = dpt.empty((1,), dtype=res_dtype, sycl_queue=src.sycl_queue)
        mgr = dpctl.utils.SequentialOrderManager[src.sycl_queue]
        ht_ev, ev = statistics_ext._median(
            src,
            False,
            dst,
            sycl_queue=src.sycl_queue,
            depends=mgr.submitted_events,
        )
        ht_ev.wait()
        ev.wait()

        expected = numpy.median(a, axis=-1).astype(dst.dtype)
        assert_array_equal(dpt.asnumpy(dst), expected, strict=True)

    # NumPy adds the two values in float64 first, which rounds twice
    @pytest.mark.parametrize(
        "row, expected",
        [
            ([-(2**63), 2**63 - 1], -0.5),
            ([2**62 + 2**38, 2**62 + 2**38 + 1], 2**62 + 2**39),
        ],
    )
    def test_ext_integer_mean_float32(self, row, expected):
        src = dpt.asarray(numpy.array([row], dtype="i8"))
        dst = dpt.empty((1,), dtype="f4", sycl_queue=src.sycl_queue)
        mgr = dpctl.utils.SequentialOrderManager[src.sycl_queue]
        ht_ev, ev = statistics_ext._median(
            src,
            False,
            dst,
            sycl_queue=src.sycl_queue,
            depends=mgr.submitted_events,
        )
        ht_ev.wait()
        ev.wait()

        assert_array_equal(
            dpt.asnumpy(dst), numpy.array([expected], dtype="f4"), strict=True
        )

    @pytest.mark.parametrize(
        "n, dtype",
        zip_params(
            [5, 64, 1000, 2**16 + 1, 2**17], get_float_dtypes(no_float16=False)
        ),
    )
    def test_special_values(self, n, dtype):
        a = numpy.zeros((5, n), dtype=dtype)
        a[:, ::3] = -0.0
        a[1, ::5] = numpy.inf
        a[2, ::4] = -numpy.inf
        a[3, : n // 2] = numpy.finfo(dtype).max
        # both middle values of an even row are max, so their mean overflows
        a[4, : n // 2 + 1] = numpy.finfo(dtype).max
        # a single NaN makes the median NaN
        a[0, n // 3] = numpy.nan
        ia = dpnp.array(a)

        with numpy.errstate(over="ignore"):
            expected = numpy.median(a, axis=-1)
        result = dpnp.median(ia, axis=-1)
        assert_dtype_allclose(result, expected)

    # NumPy's mean gives +0.0 for zeros of either sign
    @pytest.mark.parametrize(
        "n, dtype",
        zip_params(
            [1, 2, 3, 64, 1000, 2**16 + 1], get_float_dtypes(no_float16=False)
        ),
    )
    def test_zero_sign(self, n, dtype):
        a = numpy.full((3, n), -0.0, dtype=dtype)
        a[1, ::2] = 0.0
        a[2, : n // 3] = -1
        a[2, n - n // 3 :] = 1
        ia = dpnp.array(a)

        expected = numpy.median(a, axis=-1)
        result = dpnp.median(ia, axis=-1)
        assert_dtype_allclose(result, expected)
        assert_array_equal(dpnp.signbit(result), numpy.signbit(expected))

    @pytest.mark.parametrize("axis", [0, 1, 2, (0, 2), None])
    def test_non_contiguous(self, axis):
        a = generate_random_numpy_array((70, 3, 90), dtype="f4")
        ia = dpnp.array(a)[::-1, :, ::2]
        a = a[::-1, :, ::2]

        expected = numpy.median(a, axis=axis)
        result = dpnp.median(ia, axis=axis)
        assert_dtype_allclose(result, expected)

    def test_input_unchanged(self):
        a = generate_random_numpy_array((3, 1001), dtype="f4")
        ia = dpnp.array(a)

        result = dpnp.median(ia, axis=-1, overwrite_input=True)
        assert_dtype_allclose(result, numpy.median(a, axis=-1))
        assert_array_equal(ia, a)

    @pytest.mark.parametrize("keepdims", [False, True])
    def test_out(self, keepdims):
        a = generate_random_numpy_array((4, 3))
        ia = dpnp.array(a)
        shape = (1, 3) if keepdims else (3,)

        out_np = numpy.empty_like(a, shape=shape)
        out_dp = dpnp.empty_like(ia, shape=shape)
        expected = numpy.median(a, axis=0, keepdims=keepdims, out=out_np)
        result = dpnp.median(ia, axis=0, keepdims=keepdims, out=out_dp)
        assert result is out_dp
        assert_dtype_allclose(result, expected)

    # shapes the result broadcasts to
    @pytest.mark.parametrize(
        "axis, out_shape", [(0, (2, 3)), (0, (1, 3)), (None, (3,))]
    )
    @pytest.mark.parametrize("xp", [numpy, dpnp])
    def test_out_wrong_shape(self, xp, axis, out_shape):
        a = xp.arange(12.0).reshape(4, 3)
        out = xp.empty(out_shape)
        with pytest.raises(ValueError):
            xp.median(a, axis=axis, out=out)

    def test_ext_empty_batch_clears_all_nan(self):
        src = dpt.empty((0, 5), dtype="f4")
        dst = dpt.empty((0,), dtype="f4")
        all_nan = dpt.full(1, 7, dtype="u4")
        mgr = dpctl.utils.SequentialOrderManager[src.sycl_queue]
        ht_ev, ev = statistics_ext._median(
            src,
            True,
            dst,
            sycl_queue=src.sycl_queue,
            all_nan=all_nan,
            depends=mgr.submitted_events,
        )
        ht_ev.wait()
        ev.wait()
        assert dpt.asnumpy(all_nan)[0] == 0

    # the flag is zeroed before the kernel reads `src`
    @pytest.mark.parametrize("shared", ["src", "dst"])
    def test_ext_all_nan_overlap_error(self, shared):
        src = dpt.full((1, 1), 5, dtype="u4")
        dst = dpt.empty((1,), dtype="f4")
        if shared == "src":
            all_nan = src
        else:
            all_nan = dpt.usm_ndarray((1,), dtype="u4", buffer=dst)
        with pytest.raises(ValueError, match="`all_nan` has overlapping"):
            statistics_ext._median(
                src, True, dst, sycl_queue=src.sycl_queue, all_nan=all_nan
            )

    def test_ext_empty_batch_dtype_error(self):
        src = dpt.empty((0, 5), dtype="c8")
        dst = dpt.empty((0,), dtype="c8")
        with pytest.raises(ValueError, match="No median implementation"):
            statistics_ext._median(src, False, dst, sycl_queue=src.sycl_queue)


class TestPtp:
    @pytest.mark.parametrize(
        "v, axis",
        zip_params(
            [
                [[0, 0], [0, 0]],
                [[1, 2], [1, 2]],
                [[1, 2], [3, 4]],
                [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            ],
            [None, 0, 1],
        ),
    )
    def test_basic(self, v, axis):
        a = numpy.array(v)
        ia = dpnp.array(a)

        expected = numpy.ptp(a, axis)
        result = dpnp.ptp(ia, axis)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "v, axis",
        zip_params(
            [
                [[0, 0], [0, 0]],
                [[1, 2], [1, 2]],
                [[1, 2], [3, 4]],
                [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            ],
            [None, 0, 1],
        ),
    )
    def test_out(self, v, axis):
        a = numpy.array(v)
        ia = dpnp.array(a)

        expected = numpy.ptp(a, axis)
        result = dpnp.array(numpy.empty_like(expected))
        dpnp.ptp(ia, axis, out=result)
        assert_array_equal(result, expected)


@pytest.mark.parametrize("func", ["std", "var"])
class TestStdVar:
    # DT_IN is int32, int64, ..., complex64, complex128, None
    DT_IN = get_all_dtypes(no_bool=True)
    DT_OUT = get_float_complex_dtypes()
    DT = get_all_dtypes(no_none=True)

    @pytest.mark.usefixtures(
        "suppress_divide_invalid_numpy_warnings", "suppress_dof_numpy_warnings"
    )
    @pytest.mark.parametrize(
        "dtype, axis, keepdims, ddof",
        zip_params(
            get_all_dtypes(no_none=True),
            [0, 1, (0, 1)],
            [False, True],
            [0, 0.5, 1, 1.5, 2],
        ),
    )
    def test_basic(self, func, dtype, axis, keepdims, ddof):
        a = generate_random_numpy_array((2, 3), dtype)
        ia = dpnp.array(a)

        expected = getattr(numpy, func)(
            a, axis=axis, keepdims=keepdims, ddof=ddof
        )
        result = getattr(dpnp, func)(
            ia, axis=axis, keepdims=keepdims, ddof=ddof
        )
        if axis == 0 and ddof == 2:
            assert dpnp.all(dpnp.isnan(result))
        else:
            assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures(
        "suppress_divide_invalid_numpy_warnings", "suppress_dof_numpy_warnings"
    )
    @pytest.mark.parametrize(
        "dtype, axis, ddof",
        zip_params(get_all_dtypes(no_none=True), [0, 1], [0, 1, 1]),
    )
    def test_out(self, func, dtype, axis, ddof):
        a = generate_random_numpy_array((2, 3), dtype)
        ia = dpnp.array(a)

        expected = getattr(numpy, func)(a, axis=axis, ddof=ddof)
        if has_support_aspect64():
            res_dtype = expected.dtype
        else:
            res_dtype = dpnp.default_float_type(ia.device)

        out = dpnp.empty(expected.shape, dtype=res_dtype)
        result = getattr(dpnp, func)(ia, axis=axis, out=out, ddof=ddof)
        assert result is out
        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures(
        "suppress_invalid_numpy_warnings", "suppress_dof_numpy_warnings"
    )
    @pytest.mark.parametrize(
        "axis, shape",
        zip_params([None, 0, 1, (0, 1)], [(2, 3), (2, 0), (0, 3)]),
    )
    def test_empty(self, func, axis, shape):
        ia = dpnp.empty(shape, dtype=dpnp.int64)
        a = dpnp.asnumpy(ia)

        expected = getattr(numpy, func)(a, axis=axis)
        result = getattr(dpnp, func)(ia, axis=axis)
        assert_dtype_allclose(result, expected)

    @pytest.mark.usefixtures("suppress_complex_warning")
    @pytest.mark.parametrize(
        "dt_in, dt_out",
        zip_params(DT_IN, DT_OUT)
        + [
            (DT_IN[-2], DT_OUT[-1]),
            (DT_IN[-3], DT_OUT[-2]),
            (DT_IN[-3], DT_OUT[1]),
        ],
    )
    def test_dtype(self, func, dt_in, dt_out):
        ia = dpnp.array([[0, 1, 2], [3, 4, 0]], dtype=dt_in)
        a = dpnp.asnumpy(ia)

        expected = getattr(numpy, func)(a, dtype=dt_out)
        result = getattr(dpnp, func)(ia, dtype=dt_out)
        assert_allclose(result, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        "dtype, axis, keepdims",
        zip_params(
            DT,
            [1, (0, 2), None],
            [True, False],
        )
        + [(DT[1], None, False), (DT[2], None, False)],
    )
    def test_mean_keyword(self, func, dtype, axis, keepdims):
        a = generate_random_numpy_array((10, 20, 5), dtype)
        ia = dpnp.array(a)

        mean = numpy.mean(a, axis=axis, keepdims=True)
        imean = dpnp.mean(ia, axis=axis, keepdims=True)

        mean_kw = {"mean": mean} if numpy_version() >= "2.0.0" else {}
        expected = getattr(a, func)(axis=axis, keepdims=keepdims, **mean_kw)
        result = getattr(ia, func)(axis=axis, keepdims=keepdims, mean=imean)
        assert_dtype_allclose(result, expected)

    def test_scalar(self, func):
        ia = dpnp.array(5)
        a = dpnp.asnumpy(ia)

        expected = getattr(a, func)()
        result = getattr(ia, func)()
        assert_dtype_allclose(result, expected)

    @with_requires("numpy>=2.0")
    def test_correction(self, func):
        a = numpy.array([1, -1, 1, -1])
        ia = dpnp.array(a)

        # numpy doesn't support `correction` keyword in std/var methods
        expected = getattr(numpy, func)(a, correction=1)
        result = getattr(ia, func)(correction=1)
        assert_dtype_allclose(result, expected)

    @with_requires("numpy>=2.0")
    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_both_ddof_correction_are_set(self, func, xp):
        a = xp.array([1, -1, 1, -1])

        err_msg = "ddof and correction can't be provided simultaneously."

        with assert_raises_regex(ValueError, err_msg):
            getattr(xp, func)(a, ddof=1, correction=0)

        with assert_raises_regex(ValueError, err_msg):
            getattr(xp, func)(a, ddof=1, correction=1)

    def test_error(self, func):
        ia = dpnp.arange(5)
        # where keyword is not implemented
        with pytest.raises(NotImplementedError):
            getattr(dpnp, func)(ia, where=False)

        # ddof should be an integer or float
        with pytest.raises(TypeError):
            getattr(dpnp, func)(ia, ddof="1")
