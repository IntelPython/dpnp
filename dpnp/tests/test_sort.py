from types import SimpleNamespace

import numpy
import pytest
from numpy.testing import assert_array_equal, assert_equal, assert_raises

import dpnp
import dpnp.dpnp_iface_sorting as dpnp_iface_sorting
import dpnp.libtensor._tensor_sorting_impl as sorting_ext
import dpnp.tensor as dpt
from dpnp.exceptions import AxisError

from .helper import (
    assert_dtype_allclose,
    generate_random_numpy_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_complex_dtypes,
    get_float_dtypes,
    get_integer_dtypes,
    zip_params,
)
from .third_party.cupy import testing


class TestArgsort:
    @pytest.mark.parametrize(
        "kind, dtype",
        list(
            dict.fromkeys(
                zip_params(
                    [None, "stable", "mergesort", "radixsort"],
                    get_all_dtypes(no_none=True),
                )
                + [("radixsort", dt) for dt in get_all_dtypes(no_none=True)]
            )
        ),
    )
    def test_basic(self, kind, dtype):
        a = generate_random_numpy_array(10, dtype)
        ia = dpnp.array(a)

        if dpnp.issubdtype(dtype, dpnp.complexfloating) and kind == "radixsort":
            assert_raises(ValueError, dpnp.argsort, ia, kind=kind)
        else:
            result = dpnp.argsort(ia, kind=kind)
            expected = numpy.argsort(a, kind="stable")
            assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("axis", [None, -2, -1, 0, 1, 2])
    def test_axis(self, axis):
        a = generate_random_numpy_array((3, 4, 3), dtype="i8")
        ia = dpnp.array(a)

        result = dpnp.argsort(ia, axis=axis)
        expected = numpy.argsort(a, axis=axis, kind="stable")
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "dtype, axis",
        zip_params(get_all_dtypes(no_none=True), [None, -2, -1, 0, 1]),
    )
    def test_ndarray_method(self, dtype, axis):
        a = generate_random_numpy_array((6, 2), dtype)
        ia = dpnp.array(a)

        result = ia.argsort(axis=axis)
        expected = a.argsort(axis=axis, kind="stable")
        assert_dtype_allclose(result, expected)

    # this test validates that all different options of kind in dpnp are stable
    @pytest.mark.parametrize("kind", [None, "stable", "mergesort", "radixsort"])
    def test_kind(self, kind):
        a = numpy.repeat(numpy.arange(10), 10)
        ia = dpnp.array(a)

        result = dpnp.argsort(ia, kind=kind)
        expected = numpy.argsort(a, kind="stable")
        assert_array_equal(result, expected)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize(
        "dtype", get_integer_dtypes(all_int_types=True) + [dpnp.bool]
    )
    def test_descending_duplicates(self, dtype, descending):
        # a stable argsort keeps the original relative order of equal
        # elements in both ascending and descending order
        if dtype == dpnp.bool:
            values = [False, True]
        else:
            info = numpy.iinfo(dtype)
            values = [info.min, 1, info.max]
        a = numpy.array(values * 2, dtype=dtype)
        ia = dpnp.array(a)

        result = dpnp.argsort(ia, descending=descending)
        expected = numpy.argsort(a, stable=True, descending=descending)
        assert_array_equal(result, expected)
        assert_array_equal(dpnp.sort(ia, descending=descending), a[expected])

    # `stable` keyword is supported in numpy 2.0 and above
    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize("stable", [None, False, True])
    def test_stable(self, stable):
        a = numpy.repeat(numpy.arange(10), 10)
        ia = dpnp.array(a)

        result = dpnp.argsort(ia, stable=stable)
        expected = numpy.argsort(a, stable=True)
        assert_array_equal(result, expected)

    def test_zero_dim(self):
        a = numpy.array(2.5)
        ia = dpnp.array(a)

        # with default axis=-1
        with pytest.raises(AxisError):
            dpnp.argsort(ia)

        # with axis = None
        result = dpnp.argsort(ia, axis=None)
        expected = numpy.argsort(a, axis=None)
        assert_array_equal(result, expected)


class TestSearchSorted:
    @pytest.mark.parametrize(
        "side, dtype",
        zip_params(["left", "right"], get_float_dtypes(no_float16=False)),
    )
    def test_nans_float(self, side, dtype):
        a = numpy.array([0, 1, numpy.nan], dtype=dtype)
        ia = dpnp.array(a)

        result = ia.searchsorted(ia, side=side)
        expected = a.searchsorted(a, side=side)
        assert_equal(result, expected)

        result = dpnp.searchsorted(ia, ia[-1], side=side)
        expected = numpy.searchsorted(a, a[-1], side=side)
        assert_equal(result, expected)

    @pytest.mark.parametrize(
        "side, dtype", zip_params(["left", "right"], get_complex_dtypes())
    )
    def test_nans_complex(self, side, dtype):
        a = numpy.zeros(9, dtype=dtype)
        a.real += [0, 0, 1, 1, 0, 1, numpy.nan, numpy.nan, numpy.nan]
        a.imag += [0, 1, 0, 1, numpy.nan, numpy.nan, 0, 1, numpy.nan]
        ia = dpnp.array(a)

        result = ia.searchsorted(ia, side=side)
        expected = a.searchsorted(a, side=side)
        assert_equal(result, expected)

    @pytest.mark.parametrize("n, side", zip_params(range(3), ["left", "right"]))
    def test_n_elements(self, n, side):
        a = numpy.ones(n)
        ia = dpnp.array(a)

        v = numpy.array([0, 1, 2])
        iv = dpnp.array(v)

        result = ia.searchsorted(iv, side=side)
        expected = a.searchsorted(v, side=side)
        assert_equal(result, expected)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_smart_resetting(self, side):
        a = numpy.arange(5)
        ia = dpnp.array(a)

        v = numpy.array([6, 5, 4])
        iv = dpnp.array(v)

        result = ia.searchsorted(iv, side=side)
        expected = a.searchsorted(v, side=side)
        assert_equal(result, expected)

    @pytest.mark.parametrize(
        "side, dtype",
        zip_params(["left", "right"], get_all_dtypes(no_float16=False)),
    )
    def test_type_specific(self, side, dtype):
        if dtype == numpy.bool_:
            a = numpy.arange(2, dtype=dtype)
        else:
            a = numpy.arange(0, 5, dtype=dtype)
        ia = dpnp.array(a)

        result = ia.searchsorted(ia, side=side)
        expected = a.searchsorted(a, side=side)
        assert_equal(result, expected)

        e = numpy.ndarray(shape=0, buffer=b"", dtype=dtype)
        dp_e = dpnp.array(e)

        result = dp_e.searchsorted(ia, side=side)
        expected = e.searchsorted(a, side=side)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("dtype", get_float_dtypes())
    def test_sorter(self, dtype):
        a = numpy.random.rand(300).astype(dtype)
        s = a.argsort()
        k = numpy.linspace(0, 1, 20, dtype=dtype)

        ia = dpnp.array(a)
        dp_s = dpnp.array(s)
        dp_k = dpnp.array(k)

        result = ia.searchsorted(dp_k, sorter=dp_s)
        expected = a.searchsorted(k, sorter=s)
        assert_equal(result, expected)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_sorter_with_side(self, side):
        a = numpy.array([0, 1, 2, 3, 5] * 20)
        s = a.argsort()
        k = [0, 1, 2, 3, 5]

        ia = dpnp.array(a)
        dp_s = dpnp.array(s)
        dp_k = dpnp.array(k)

        result = ia.searchsorted(dp_k, side=side, sorter=dp_s)
        expected = a.searchsorted(k, side=side, sorter=s)
        assert_equal(result, expected)

    @pytest.mark.parametrize(
        "side, dtype",
        [("left", dt) for dt in get_all_dtypes(no_float16=False)]
        + [("right", get_all_dtypes(no_float16=False)[1])],
    )
    def test_sorter_type_specific(self, side, dtype):
        if dtype == numpy.bool_:
            a = numpy.array([1, 0], dtype=dtype)
            # a sorter array to be of a type that is different
            # from np.intp in all platforms
            s = numpy.array([1, 0], dtype=numpy.int16)
        else:
            a = numpy.arange(0, 5, dtype=dtype)
            # a sorter array to be of a type that is different
            # from np.intp in all platforms
            s = numpy.array([4, 2, 3, 0, 1], dtype=numpy.int16)

        ia = dpnp.array(a)
        dp_s = dpnp.array(s)

        result = ia.searchsorted(ia, side, dp_s)
        expected = a.searchsorted(a, side, s)
        assert_equal(result, expected)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_sorter_non_contiguous(self, side):
        a = numpy.array([3, 4, 1, 2, 0])
        srt = numpy.empty((10,), dtype=numpy.intp)
        srt[1::2] = -1
        srt[::2] = [4, 2, 3, 0, 1]
        s = srt[::2]

        ia = dpnp.array(a)
        dp_s = dpnp.array(s)

        result = ia.searchsorted(ia, side=side, sorter=dp_s)
        expected = a.searchsorted(a, side=side, sorter=s)
        assert_equal(result, expected)

    def test_invalid_sorter(self):
        for xp in [dpnp, numpy]:
            a = xp.array([5, 2, 1, 3, 4])

            assert_raises(
                TypeError,
                ValueError,
                xp.searchsorted,
                a,
                0,
                sorter=xp.array([1.1]),
            )
            assert_raises(
                ValueError, xp.searchsorted, a, 0, sorter=xp.array([1, 2, 3, 4])
            )
            assert_raises(
                ValueError,
                xp.searchsorted,
                a,
                0,
                sorter=xp.array([1, 2, 3, 4, 5, 6]),
            )

    def test_v_scalar(self):
        v = 0
        a = numpy.array([-8, -5, -1, 3, 6, 10])
        ia = dpnp.array(a)

        result = dpnp.searchsorted(ia, v)
        expected = numpy.searchsorted(a, v)
        assert_equal(result, expected)


def _check_partitioned(a, p, kth):
    """Check that `p` is `a` partitioned along the last axis at `kth`."""
    a_sorted = numpy.sort(a, axis=-1)
    assert_array_equal(numpy.sort(p, axis=-1), a_sorted)

    pk = p[..., kth : kth + 1]
    assert_array_equal(pk, a_sorted[..., kth : kth + 1])
    if numpy.issubdtype(a.dtype, numpy.inexact):
        # NaNs order last
        assert ((p[..., :kth] <= pk) | numpy.isnan(pk)).all()
        assert (
            (p[..., kth + 1 :] >= pk) | numpy.isnan(p[..., kth + 1 :])
        ).all()
    else:
        assert (p[..., :kth] <= pk).all()
        assert (p[..., kth + 1 :] >= pk).all()


def _check_argpartitioned(a, idx, kth):
    """Check that `idx` indexes `a` partitioned along the last axis at `kth`."""
    assert idx.dtype == numpy.int64
    n = a.shape[-1]
    assert_array_equal(
        numpy.sort(idx, axis=-1), numpy.broadcast_to(numpy.arange(n), a.shape)
    )
    _check_partitioned(a, numpy.take_along_axis(a, idx, axis=-1), kth)


def _generate_select_data(shape, dtype, kind, seed=81):
    """Generate data exercising the radix select kernels."""
    rnd = numpy.random.RandomState(seed)
    dtype = numpy.dtype(dtype)
    if dtype == numpy.bool_:
        return rnd.randint(0, 2, size=shape).astype(dtype)

    if kind == "duplicates":
        return rnd.randint(0, 4, size=shape).astype(dtype)

    if numpy.issubdtype(dtype, numpy.integer):
        info = numpy.iinfo(dtype)
        a = rnd.randint(info.min, info.max, size=shape, dtype=dtype)
        if kind == "extremes":
            a.flat[:: max(a.size // 7, 1)] = info.min
            a.flat[1 :: max(a.size // 5, 1)] = info.max
        return a

    a = rnd.standard_normal(size=shape).astype(dtype)
    if kind == "extremes":
        info = numpy.finfo(dtype)
        a.flat[:: max(a.size // 7, 1)] = numpy.nan
        a.flat[1 :: max(a.size // 5, 1)] = -0.0
        a.flat[2 :: max(a.size // 5, 1)] = 0.0
        a.flat[3 :: max(a.size // 11, 1)] = numpy.inf
        a.flat[4 :: max(a.size // 11, 1)] = -numpy.inf
        a.flat[5 :: max(a.size // 13, 1)] = info.max
        a.flat[6 :: max(a.size // 13, 1)] = info.tiny / 2
    return a


# row lengths reaching the sub-group, the work-group and the multi-group
# kernels of radix select
_select_shapes = [
    (1,),
    (2,),
    (7,),
    (4, 33),
    (5, 64),
    (3, 65),
    (6, 1000),
    (2, 5001),
    (1, 2**16 + 3),
    (3, 2**17 + 1),
]


_select_dtypes = get_all_dtypes(no_none=True, no_complex=True, no_float16=False)
_select_cases = list(
    dict.fromkeys(
        zip_params(
            _select_shapes, ["random", "duplicates", "extremes"], _select_dtypes
        )
        + [
            (shape, "duplicates", dt)
            for shape in [_select_shapes[6], _select_shapes[8]]
            for dt in _select_dtypes
            if dt != dpnp.float64
        ]
        + [
            (_select_shapes[0], "duplicates", dt)
            for dt in _select_dtypes
            if dt == dpnp.float16
        ]
    )
)


class TestPartitionSelect:
    @pytest.fixture(autouse=True)
    def _always_select(self, monkeypatch):
        # the rows a sort partitions faster are still selected here
        monkeypatch.setattr(
            dpnp_iface_sorting, "_partition_by_sort", lambda *args: False
        )

    @pytest.mark.parametrize("shape, kind, dtype", _select_cases)
    def test_partition(self, shape, kind, dtype):
        a = _generate_select_data(shape, dtype, kind)
        ia = dpnp.array(a)

        n = shape[-1]
        for kth in {0, n // 3, n // 2, n - 1}:
            _check_partitioned(a, dpnp.asnumpy(dpnp.partition(ia, kth)), kth)

    @pytest.mark.parametrize("shape, kind, dtype", _select_cases)
    def test_argpartition(self, shape, kind, dtype):
        a = _generate_select_data(shape, dtype, kind)
        ia = dpnp.array(a)

        n = shape[-1]
        for kth in {0, n // 3, n // 2, n - 1}:
            idx = dpnp.argpartition(ia, kth)
            _check_argpartitioned(a, dpnp.asnumpy(idx), kth)

    @pytest.mark.parametrize("n", [50, 3000, 2**16 + 5])
    def test_signed_zeros_kept(self, n):
        # -0.0 and +0.0 compare equal, but each element keeps its sign
        a = numpy.zeros(n)
        a[::3] = -0.0
        a[1::7] = 1.0
        ia = dpnp.array(a)

        p = dpnp.asnumpy(dpnp.partition(ia, n // 2))
        assert numpy.signbit(p).sum() == numpy.signbit(a).sum()

        idx = dpnp.asnumpy(dpnp.argpartition(ia, n // 2))
        assert_array_equal(numpy.sort(idx), numpy.arange(n))

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, None])
    def test_non_contiguous(self, axis):
        a = generate_random_numpy_array((70, 3, 90), dtype="f4")
        ia = dpnp.array(a)[::-1, :, ::2]
        a = a[::-1, :, ::2]

        kth = 1
        p = dpnp.asnumpy(dpnp.partition(ia, kth, axis=axis))
        idx = dpnp.asnumpy(dpnp.argpartition(ia, kth, axis=axis))
        if axis is None:
            a = a.ravel()
            axis = -1
        _check_partitioned(
            numpy.moveaxis(a, axis, -1), numpy.moveaxis(p, axis, -1), kth
        )
        _check_argpartitioned(
            numpy.moveaxis(a, axis, -1), numpy.moveaxis(idx, axis, -1), kth
        )

    def test_matches_argpartition(self):
        a = _generate_select_data((4, 3000), numpy.float32, "duplicates")
        ia = dpnp.array(a)

        p = dpnp.partition(ia, 1234)
        idx = dpnp.argpartition(ia, 1234)
        assert_array_equal(p, dpnp.take_along_axis(ia, idx, axis=-1))

    # the extension validates an empty batch like a non-empty one
    @pytest.mark.parametrize(
        "fn, shape",
        zip_params(["_partition", "_argpartition"], [(0, 5), (3, 0)])
        + [("_argpartition", (0, 5))],
    )
    def test_ext_empty_kth_error(self, fn, shape):
        src = dpt.empty(shape, dtype="i4")
        dst = dpt.empty(shape, dtype="i4" if fn == "_partition" else "i8")
        with pytest.raises(ValueError, match="out of bounds"):
            getattr(sorting_ext, fn)(src, 5, dst, sycl_queue=src.sycl_queue)

    # the radix select gathers from src while writing dst
    @pytest.mark.parametrize(
        "fn, same", zip_params(["_partition", "_argpartition"], [True, False])
    )
    def test_ext_overlap_error(self, fn, same):
        dt = "i4" if fn == "_partition" else "i8"
        x = dpt.arange(2 * 2**14, dtype=dt)
        src = dpt.reshape(x[: 2**14], (1, -1))
        dst = src if same else dpt.reshape(x[1 : 2**14 + 1], (1, -1))
        with pytest.raises(ValueError, match="overlapping"):
            getattr(sorting_ext, fn)(src, 100, dst, sycl_queue=src.sycl_queue)

    @pytest.mark.parametrize("fn", ["_partition", "_argpartition"])
    def test_ext_empty_dtype_error(self, fn):
        src = dpt.empty((0, 5), dtype="c8")
        dst = dpt.empty((0, 5), dtype="c8" if fn == "_partition" else "i8")
        with pytest.raises(ValueError, match="No partition implementation"):
            getattr(sorting_ext, fn)(src, 1, dst, sycl_queue=src.sycl_queue)


class TestPartitionBySort:
    @pytest.mark.parametrize(
        "dtype, n, device, expected",
        [
            ("i8", 65, "gpu", True),
            ("u8", 128, "gpu", True),
            ("i4", 100, "gpu", False),
            ("f4", 100, "gpu", False),
            ("i8", 64, "gpu", False),
            ("i8", 129, "gpu", False),
            ("i2", 100, "gpu", False),
            ("f8", 100, "gpu", False),
            ("?", 100, "gpu", False),
            ("i8", 100, "cpu", False),
        ],
    )
    def test_choice(self, dtype, n, device, expected):
        dev = SimpleNamespace(
            is_cpu=device == "cpu",
            is_gpu=device == "gpu",
            sub_group_sizes=[8, 16, 32],
        )
        assert dpnp_iface_sorting._partition_by_sort(dtype, n, dev) is expected

    # rows ranked by a sub-group on a device with sub-groups of 4
    def test_choice_small_sub_groups(self):
        dev = SimpleNamespace(is_cpu=False, is_gpu=True, sub_group_sizes=[4])
        assert dpnp_iface_sorting._partition_by_sort("i8", 32, dev) is False
        assert dpnp_iface_sorting._partition_by_sort("i8", 33, dev) is True

    def test_sorted(self, monkeypatch):
        monkeypatch.setattr(
            dpnp_iface_sorting, "_partition_by_sort", lambda *args: True
        )
        monkeypatch.delattr(sorting_ext, "_partition")
        a = generate_random_numpy_array((4, 100), dtype="i8")
        ia = dpnp.array(a)

        assert_array_equal(dpnp.partition(ia, 30), numpy.sort(a, axis=-1))
        # the indices are still selected
        monkeypatch.delattr(sorting_ext, "_argpartition")
        with pytest.raises(AttributeError):
            dpnp.argpartition(ia, 30)


class TestArgpartition:
    @pytest.mark.parametrize(
        "dtype, kth",
        zip_params(get_all_dtypes(no_none=True), [0, 3, -1, (1, 5), [2, 4, 8]]),
    )
    def test_basic(self, dtype, kth):
        a = generate_random_numpy_array(10, dtype)
        ia = dpnp.array(a)

        idx = dpnp.argpartition(ia, kth)
        p = numpy.take(a, dpnp.asnumpy(idx))
        expected = numpy.partition(a, kth)
        for k in numpy.atleast_1d(kth) % a.size:
            assert_array_equal(p[k], expected[k])
            assert (p[:k] <= p[k]).all()
            assert (p[k + 1 :] >= p[k]).all()

    @pytest.mark.parametrize("axis", [0, 1, -1, None])
    def test_axis(self, axis):
        a = generate_random_numpy_array((4, 6), dtype="i4")
        ia = dpnp.array(a)

        kth = 2
        result = dpnp.argpartition(ia, kth, axis=axis)
        expected = numpy.partition(a, kth, axis=axis)
        assert_array_equal(
            dpnp.take_along_axis(ia, result, axis=axis)[..., kth],
            expected[..., kth],
        )

    def test_method(self):
        a = numpy.array([3, 4, 2, 1])
        ia = dpnp.array(a)

        result = ia.argpartition(1)
        assert_array_equal(ia[result][1], numpy.partition(a, 1)[1])

    @pytest.mark.parametrize("axis", list(range(-4, 4)) + [None])
    def test_empty_array(self, axis):
        a = numpy.empty((3, 2, 1, 0))
        ia = dpnp.array(a)

        result = dpnp.argpartition(ia, 0, axis=axis)
        expected = numpy.argpartition(a, 0, axis=axis)
        assert_equal(result, expected)

    @pytest.mark.parametrize("axis", [0, 1, None])
    def test_empty_kth(self, axis):
        a = numpy.array([[6, 0, 4, 2], [1, 7, 3, 5]])
        ia = dpnp.array(a)

        kth = numpy.array([], dtype=numpy.intp)
        result = dpnp.argpartition(ia, kth, axis=axis)
        expected = numpy.argpartition(a, kth, axis=axis)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "kth",
        [numpy.int64(2), numpy.uint8(2), numpy.array(2), numpy.array([1, 3])],
        ids=["int64", "uint8", "0d", "1d"],
    )
    def test_numpy_int_kth(self, kth):
        a = numpy.array([6, 0, 4, 2, 9, 1])
        ia = dpnp.array(a)

        p = dpnp.partition(ia, kth)
        idx = dpnp.argpartition(ia, kth)
        expected = numpy.partition(a, kth)
        for k in numpy.atleast_1d(kth):
            assert_array_equal(p[k], expected[k])
            assert_array_equal(ia[idx][k], expected[k])

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_kth_errors(self, xp):
        a = xp.arange(10)
        assert_raises(ValueError, a.argpartition, 10)
        assert_raises(ValueError, a.argpartition, -11)
        assert_raises(TypeError, a.argpartition, 9.0)
        assert_raises(TypeError, a.argpartition, [1, 7.0])
        assert_raises(TypeError, a.argpartition, [])
        assert_raises(ValueError, a.argpartition, True)
        assert_raises(ValueError, a.argpartition, [False])
        assert_raises(ValueError, a.argpartition, numpy.array([[1]]))
        assert_raises(AxisError, xp.argpartition, a, 2, axis=1)

    @pytest.mark.parametrize(
        "kth, err, msg",
        [
            (-11, ValueError, r"kth\(=-1\) out of bounds \(10\)"),
            (True, ValueError, "Booleans unacceptable as partition index"),
            ([], TypeError, "Partition index must be integer"),
            (numpy.array([[1]]), ValueError, "object too deep"),
        ],
    )
    @pytest.mark.parametrize("fn", ["partition", "argpartition"])
    def test_kth_error_messages(self, fn, kth, err, msg):
        for xp in [numpy, dpnp]:
            with pytest.raises(err, match=msg):
                getattr(xp, fn)(xp.arange(10), kth)

    def test_not_implemented_kwargs(self):
        a = dpnp.arange(10)
        assert_raises(NotImplementedError, a.argpartition, 2, kind="nonsense")
        assert_raises(NotImplementedError, a.argpartition, 2, order=[])


class TestPartition:
    @pytest.mark.parametrize(
        "data, kth", zip_params([[2, 1], [1, 2], [1, 1]], [0, 1])
    )
    def test_1d_2size(self, data, kth):
        a = numpy.array(data)
        ia = dpnp.array(a)

        result = dpnp.partition(ia, kth)
        expected = numpy.partition(a, kth)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "data, kth, dt",
        zip_params(
            [
                [3, 2, 1],
                [1, 2, 3],
                [2, 1, 3],
                [2, 3, 1],
                [1, 1, 1],
                [1, 2, 2],
                [2, 2, 1],
                [1, 2, 1],
            ],
            [0, 1, 2],
            get_all_dtypes(no_none=True),
        )
        + [
            ([3, 2, 1], 0, get_all_dtypes(no_none=True)[0]),
            ([3, 2, 1], 1, get_all_dtypes(no_none=True)[0]),
            ([3, 2, 1], 0, get_all_dtypes(no_none=True)[1]),
        ],
    )
    def test_1d_3size(self, data, kth, dt):
        a = dpnp.array(data, dtype=dt)
        p = dpnp.partition(a, kth)

        assert (p[..., 0:kth] <= p[..., kth : kth + 1]).all()
        assert (p[..., kth : kth + 1] <= p[..., kth + 1 :]).all()

    @pytest.mark.parametrize("kth", [6, 16, -6, 41, -16, 31])
    def test_1d_reversed(self, kth):
        a = dpnp.arange(47)[::-1]
        p = dpnp.partition(a, kth)

        assert (p[..., 0:kth] <= p[..., kth : kth + 1]).all()
        assert (p[..., kth : kth + 1] <= p[..., kth + 1 :]).all()

    @pytest.mark.parametrize("val", [4, dpnp.nan])
    def test_1d_ones(self, val):
        a = numpy.ones(10)
        a[1] = val
        ia = dpnp.array(a)

        result = dpnp.partition(ia, (2, -1))
        expected = numpy.partition(a, (2, -1))
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("kth", [0, 3, 19, 20])
    def test_1d_equal_elements(self, kth):
        a = dpnp.array(
            [
                0,
                1,
                2,
                3,
                4,
                5,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                9,
            ]
        )
        p = dpnp.partition(a, kth)

        assert (p[..., 0:kth] <= p[..., kth : kth + 1]).all()
        assert (p[..., kth : kth + 1] <= p[..., kth + 1 :]).all()

    @pytest.mark.parametrize("kth", [(0, 3), (-3, -1)])
    def test_kth_iterative(self, kth):
        a = numpy.array([3, 4, 2, 1])
        ia = dpnp.array(a)

        result = dpnp.partition(ia, kth)
        expected = numpy.partition(a, kth)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("dt", get_integer_dtypes())
    def test_max_min_int_values(self, dt):
        N = 512
        rnd = numpy.random.RandomState(1100710816)

        # random data with min and max values
        minv = numpy.iinfo(dt).min
        maxv = numpy.iinfo(dt).max
        a = rnd.randint(low=minv, high=maxv, size=N, dtype=dt)
        i, j = rnd.choice(N, 2, replace=False)
        a[i] = minv
        a[j] = maxv
        k = int(rnd.choice(N, 1)[0])

        ia = dpnp.array(a)
        p = dpnp.partition(ia, k)
        assert (p[0:k] <= p[k : k + 1]).all()
        assert (p[k : k + 1] <= p[k + 1 :]).all()

        # random data with max value at the end of array
        a = rnd.randint(low=minv, high=maxv, size=N, dtype=dt)
        a[N - 1] = maxv

        ia = dpnp.array(a)
        p = dpnp.partition(ia, k)
        assert (p[0:k] <= p[k : k + 1]).all()
        assert (p[k : k + 1] <= p[k + 1 :]).all()

    @pytest.mark.parametrize("dt", get_float_dtypes())
    def test_float_values(self, dt):
        N = 512
        rnd = numpy.random.RandomState(1100710816)
        a = -0.5 + rnd.random(N).astype(dt)
        k = int(rnd.choice(N, 1)[0])

        ia = dpnp.array(a)
        p = dpnp.partition(ia, k)
        assert (p[0:k] <= p[k : k + 1]).all()
        assert (p[k : k + 1] <= p[k + 1 :]).all()

    @pytest.mark.parametrize("axis", [0, -1, None])
    def test_axis_1d(self, axis):
        a = numpy.array([2, 1])
        ia = dpnp.array(a)

        result = dpnp.partition(ia, 1, axis=axis)
        expected = numpy.partition(a, 1, axis=axis)
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("kth, axis", [(1, 0), (4, 1)])
    def test_axis_2d(self, kth, axis):
        a = generate_random_numpy_array((2, 5))

        ia = dpnp.array(a)
        ia.partition(kth, axis=axis)
        p = dpnp.rollaxis(ia, axis, ia.ndim)
        assert (p[..., 0:kth] <= p[..., kth : kth + 1]).all()
        assert (p[..., kth : kth + 1] <= p[..., kth + 1 :]).all()

        ia = dpnp.array(a)
        p = dpnp.partition(ia, kth, axis=axis)
        p = dpnp.rollaxis(p, axis, ia.ndim)
        assert (p[..., 0:kth] <= p[..., kth : kth + 1]).all()
        assert (p[..., kth : kth + 1] <= p[..., kth + 1 :]).all()

    @pytest.mark.parametrize("kth", [1, 9])
    def test_axis_2d_none(self, kth):
        a = generate_random_numpy_array((2, 5))
        ia = dpnp.array(a)

        p = dpnp.partition(ia, kth, axis=None)
        assert (p[..., 0:kth] <= p[..., kth : kth + 1]).all()
        assert (p[..., kth : kth + 1] <= p[..., kth + 1 :]).all()

    @pytest.mark.parametrize("axis", list(range(-4, 4)) + [None])
    def test_empty_array(self, axis):
        a = numpy.empty((3, 2, 1, 0))
        ia = dpnp.array(a)
        kth = 0

        result = dpnp.partition(ia, kth, axis=axis)
        expected = numpy.partition(a, kth, axis=axis)
        assert_equal(result, expected)

    def test_empty_partition(self):
        a = numpy.array([0, 2, 4, 6, 8, 10])
        ia = dpnp.array(a)

        ia.partition(numpy.array([], dtype=numpy.intp))
        assert_array_equal(ia, a)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_kth_errors(self, xp):
        a = xp.arange(10)
        assert_raises(ValueError, a.partition, 10)
        assert_raises(ValueError, a.partition, -11)
        assert_raises(TypeError, a.partition, 9.0)
        assert_raises(TypeError, a.partition, [1, 7.0])
        assert_raises(TypeError, a.partition, [])
        assert_raises(ValueError, a.partition, True)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_kth_axis_errors(self, xp):
        a = xp.array([2, 1])
        assert_raises(ValueError, a.partition, 2)
        assert_raises(AxisError, a.partition, 3, axis=1)
        assert_raises(ValueError, xp.partition, a, 2)
        assert_raises(AxisError, xp.partition, a, 2, axis=1)

        a = xp.arange(10).reshape((2, 5))
        assert_raises(ValueError, a.partition, 2, axis=0)
        assert_raises(ValueError, a.partition, 11, axis=1)
        assert_raises(TypeError, a.partition, 2, axis=None)
        assert_raises(ValueError, xp.partition, a, 9, axis=1)
        assert_raises(ValueError, xp.partition, a, 11, axis=None)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_kth_iterative_error(self, xp):
        a = xp.arange(17)
        kth = (0, 1, 2, 429, 231)
        assert_raises(ValueError, a.partition, kth)

        a = xp.arange(10).reshape((2, 5))
        assert_raises(ValueError, a.partition, kth, axis=0)
        assert_raises(ValueError, a.partition, kth, axis=1)
        assert_raises(ValueError, xp.partition, a, kth, axis=1)
        assert_raises(ValueError, xp.partition, a, kth, axis=None)

    def test_not_implemented_kwargs(self):
        a = dpnp.arange(10)
        assert_raises(NotImplementedError, a.partition, 2, kind="nonsense")
        assert_raises(NotImplementedError, a.partition, 2, order=[])


class TestSort:
    @pytest.mark.parametrize(
        "kind, dtype",
        list(
            dict.fromkeys(
                zip_params(
                    [None, "stable", "mergesort", "radixsort"],
                    get_all_dtypes(no_none=True),
                )
                + [("radixsort", dt) for dt in get_all_dtypes(no_none=True)]
            )
        ),
    )
    def test_basic(self, kind, dtype):
        a = generate_random_numpy_array(10, dtype)
        ia = dpnp.array(a)

        if dpnp.issubdtype(dtype, dpnp.complexfloating) and kind == "radixsort":
            assert_raises(ValueError, dpnp.argsort, ia, kind=kind)
        else:
            result = dpnp.sort(ia, kind=kind)
            expected = numpy.sort(a)
            assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("axis", [None, -2, -1, 0, 1, 2])
    def test_axis(self, axis):
        a = generate_random_numpy_array((3, 4, 3), dtype="i8")
        ia = dpnp.array(a)

        result = dpnp.sort(ia, axis=axis)
        expected = numpy.sort(a, axis=axis, kind="stable")
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "dtype, axis",
        zip_params(get_all_dtypes(no_none=True), [-2, -1, 0, 1]),
    )
    def test_ndarray_method(self, dtype, axis):
        a = generate_random_numpy_array((6, 2), dtype)
        ia = dpnp.array(a)

        ia.sort(axis=axis)
        a.sort(axis=axis)
        assert_dtype_allclose(ia, a)

    # this test validates that all different options of kind in dpnp are stable
    @pytest.mark.parametrize("kind", [None, "stable", "mergesort", "radixsort"])
    def test_kind(self, kind):
        a = numpy.repeat(numpy.arange(10), 10)
        ia = dpnp.array(a)

        result = dpnp.sort(ia, kind=kind)
        expected = numpy.sort(a, kind="stable")
        assert_array_equal(result, expected)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize("descending", [False, True])
    def test_descending(self, descending):
        a = numpy.repeat(numpy.arange(10), 10)
        ia = dpnp.array(a)

        result = dpnp.sort(ia, descending=descending)
        expected = numpy.sort(a, stable=True, descending=descending)
        assert_array_equal(result, expected)

        # test ndarray method
        ia.sort(descending=descending)
        a.sort(stable=True, descending=descending)
        assert_array_equal(ia, a)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "dtype, descending, kind",
        list(
            dict.fromkeys(
                zip_params(
                    get_float_dtypes(no_float16=False),
                    [False, True],
                    [None, "stable", "mergesort", "radixsort"],
                )
                + [
                    (dt, True, kind)
                    for dt in get_float_dtypes(no_float16=False)
                    for kind in [None, "radixsort"]
                ]
                + [(get_float_dtypes(no_float16=False)[0], False, "radixsort")]
            )
        ),
    )
    def test_descending_nan(self, dtype, descending, kind):
        # NaNs are sorted to the end for both ascending and descending order
        a = numpy.linspace(-50, 50, 101).astype(dtype)
        a[::10] = numpy.nan
        ia = dpnp.array(a)

        result = dpnp.sort(ia, descending=descending, kind=kind)
        expected = numpy.sort(a, stable=True, descending=descending)
        assert_array_equal(result, expected)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "dtype, descending", zip_params(get_complex_dtypes(), [False, True])
    )
    def test_descending_complex_nan(self, dtype, descending):
        # NaN-containing complex values sort to the end in groups
        # (no nan) -> (imag nan) -> (real nan) -> (all nan) for both orders;
        # finite values keep lexicographic order (real part more significant)
        arange = numpy.tile(numpy.arange(25), 4)
        no_nans = arange + 1j * arange
        im_nans = arange + complex(0, numpy.nan)
        re_nans = complex(numpy.nan, 0) + 1j * arange
        all_nans = numpy.full(100, complex(numpy.nan, numpy.nan))
        a = numpy.concatenate((no_nans, im_nans, re_nans, all_nans))
        a = a.astype(dtype)

        rng = numpy.random.default_rng(0)
        rng.shuffle(a)
        ia = dpnp.array(a)

        result = dpnp.sort(ia, descending=descending)
        expected = numpy.sort(a, stable=True, descending=descending)
        assert_array_equal(result, expected)

    # `stable` keyword is supported in numpy 2.0 and above
    @testing.with_requires("numpy>=2.0")
    @pytest.mark.parametrize("stable", [None, False, True])
    def test_stable(self, stable):
        a = numpy.repeat(numpy.arange(10), 10)
        ia = dpnp.array(a)

        result = dpnp.sort(ia, stable=stable)
        expected = numpy.sort(a, stable=True)
        assert_array_equal(result, expected)

    def test_ndarray_axis_none(self):
        a = numpy.random.uniform(-10, 10, 12)
        ia = dpnp.array(a).reshape(6, 2)
        with pytest.raises(TypeError):
            ia.sort(axis=None)

    def test_zero_dim(self):
        a = numpy.array(2.5)
        ia = dpnp.array(a)

        # with default axis=-1
        with pytest.raises(AxisError):
            dpnp.sort(ia)

        # with axis = None
        result = dpnp.sort(ia, axis=None)
        expected = numpy.sort(a, axis=None)
        assert_array_equal(result, expected)

    def test_error(self):
        ia = dpnp.arange(10)

        # quicksort is currently not supported
        with pytest.raises(ValueError):
            dpnp.sort(ia, kind="quicksort")

        with pytest.raises(NotImplementedError):
            dpnp.sort(ia, order=["age"])

        # both kind and stable are given
        with pytest.raises(ValueError):
            dpnp.sort(ia, kind="mergesort", stable=True)

        # stable is not valid
        with pytest.raises(ValueError):
            dpnp.sort(ia, stable="invalid")


class TestSortComplex:
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_complex=True) + [numpy.int8, numpy.int16]
    )
    def test_real(self, dtype):
        # sort_complex() type casting for real input types
        a = numpy.array([5, 3, 6, 2, 1], dtype=dtype)
        ia = dpnp.array(a)

        result = dpnp.sort_complex(ia)
        expected = numpy.sort_complex(a)
        assert_dtype_allclose(result, expected)

    @pytest.mark.parametrize("dtype", get_complex_dtypes())
    def test_complex(self, dtype):
        # sort_complex() handling of complex input
        a = numpy.array([2 + 3j, 1 - 2j, 1 - 3j, 2 + 1j], dtype=dtype)
        ia = dpnp.array(a)

        result = dpnp.sort_complex(ia)
        expected = numpy.sort_complex(a)
        assert_equal(result, expected)


# TODO: compare against numpy.top_k in all tests once NumPy 2.6 is released
class TestTopK:
    @staticmethod
    def _expected_values(a, k, axis, mode):
        res = numpy.sort(a, axis=axis, descending=(mode == "largest"))
        return numpy.take(res, numpy.arange(k), axis=axis)

    def _check(self, a, ia, k, axis, mode, sorted):
        values, indices = dpnp.top_k(ia, k, axis=axis, mode=mode, sorted=sorted)

        # indices of equal elements are not guaranteed to be stable, so check
        # that they are distinct and point at the returned values
        assert indices.dtype == dpnp.intp
        np_indices = indices.asnumpy()
        assert_array_equal(
            numpy.take_along_axis(a, np_indices, axis=axis), values
        )
        diff_axis = -1 if axis is None else axis
        assert numpy.all(
            numpy.diff(numpy.sort(np_indices, axis=diff_axis), axis=diff_axis)
        )

        expected = self._expected_values(a, k, axis, mode)
        if not sorted:
            # the order of elements is unspecified, so compare sorted results
            values = dpnp.sort(values, axis=axis)
            expected = numpy.sort(expected, axis=axis)
        assert_array_equal(values, expected)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "dtype, axis, mode, sorted",
        zip_params(
            get_all_dtypes(no_none=True),
            [-1, 0, 1],
            ["largest", "smallest"],
            [True, False],
        ),
    )
    def test_basic(self, dtype, axis, mode, sorted):
        a = generate_random_numpy_array((7, 30, 5), dtype)
        ia = dpnp.array(a)

        for k in [0, 1, 4, a.shape[axis]]:
            self._check(a, ia, k, axis, mode, sorted)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "dtype, mode, sorted",
        zip_params(
            get_float_complex_dtypes(),
            ["largest", "smallest"],
            [True, True, False, False],
        ),
    )
    def test_nan(self, dtype, mode, sorted):
        # mostly NaN, so that k <= n/2 selects NaN before sorting
        a = generate_random_numpy_array((3, 100), dtype)
        a[:, numpy.arange(100) % 3 != 0] = numpy.nan
        ia = dpnp.array(a)

        for k in [2, 40, 50, 60, 100]:
            self._check(a, ia, k, -1, mode, sorted)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "dtype, axis, mode, sorted",
        zip_params(
            [dpnp.int16, dpnp.float32],
            [0, 1, -1],
            ["largest", "smallest"],
            [True, False],
        )
        + [
            (dpnp.float32, 1, "largest", False),
            (dpnp.int16, 0, "smallest", True),
        ],
    )
    def test_long_rows(self, dtype, axis, mode, sorted):
        # long enough for dpnp.tensor.top_k to return the elements unsorted
        a = generate_random_numpy_array((70, 80, 90), dtype)
        ia = dpnp.array(a)

        n = a.shape[axis]
        for k in [2, 20, n // 2, n // 2 + 1, n]:
            self._check(a, ia, k, axis, mode, sorted)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "shape, axis, k, sorted",
        [
            (*case, sorted)
            for case, sorted in zip_params(
                [
                    ((0, 5), -1, 2),
                    ((0, 5), 0, 0),
                    ((5, 0), -1, 0),
                    ((5, 0), 0, 3),
                    ((0, 5), None, 0),
                ],
                [True, False],
            )
        ],
    )
    def test_empty(self, shape, axis, k, sorted):
        a = numpy.empty(shape, dtype=dpnp.int32)
        ia = dpnp.array(a)

        for mode in ["largest", "smallest"]:
            self._check(a, ia, k, axis, mode, sorted)

    @pytest.mark.parametrize(
        "shape, axis", [((5, 0), -1), ((0, 5), 0), ((0, 0), None)]
    )
    def test_empty_axis(self, shape, axis):
        ia = dpnp.empty(shape, dtype=dpnp.int32)

        # numpy.top_k returns empty arrays, dpnp raises as for any k > n
        with pytest.raises(ValueError, match="out of bounds"):
            dpnp.top_k(ia, 1, axis=axis)

    @testing.with_requires("numpy>=2.5")
    @pytest.mark.parametrize(
        "mode, sorted", zip_params(["largest", "smallest"], [False, True])
    )
    def test_axis_none(self, mode, sorted):
        a = generate_random_numpy_array((4, 5, 6), dtype=dpnp.int32)
        ia = dpnp.array(a)

        for k in [0, 1, 10, a.size // 2 + 1, a.size]:
            self._check(a, ia, k, None, mode, sorted)
            self._check(
                a[::2, :, ::-1], ia[::2, :, ::-1], k // 2, None, mode, sorted
            )

        a, ia = numpy.array(5), dpnp.array(5)
        self._check(a, ia, 1, None, mode, sorted)

    def test_numpy_examples(self):
        a = dpnp.array([[1, 2, 3, 4], [4, 3, 2, 1]])

        res = dpnp.top_k(a, 2)
        assert res._fields == ("values", "indices")
        assert_array_equal(res.values, [[4, 3], [4, 3]])
        assert_array_equal(res.indices, [[3, 2], [0, 1]])

        values, indices = dpnp.top_k(a, 2, axis=0)
        assert_array_equal(values, [[4, 3, 3, 4], [1, 2, 2, 1]])
        assert_array_equal(indices, [[1, 1, 0, 0], [0, 0, 1, 1]])

        values, indices = dpnp.top_k(a, 2, axis=1, mode="smallest")
        assert_array_equal(values, [[1, 2], [1, 2]])
        assert_array_equal(indices, [[0, 1], [3, 2]])

        values, indices = dpnp.top_k(dpnp.array([1.0, 2.0, 3.0, dpnp.nan]), 2)
        assert_array_equal(values, [3.0, 2.0])
        assert_array_equal(indices, [2, 1])

    @testing.with_requires("numpy>=2.6")
    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.parametrize("mode", ["largest", "smallest"])
    def test_numpy(self, axis, mode):
        a = generate_random_numpy_array((10, 20), "f4")
        ia = dpnp.array(a)

        result = dpnp.top_k(ia, 5, axis=axis, mode=mode)
        expected = numpy.top_k(a, 5, axis=axis, mode=mode)
        assert isinstance(result, tuple)
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])

    def test_usm_ndarray(self):
        a = numpy.array([3, 1, 4, 1, 5, 9, 2, 6])
        ia = dpnp.tensor.asarray(a)

        values, indices = dpnp.top_k(ia, 3)
        assert isinstance(values, dpnp.ndarray)
        assert isinstance(indices, dpnp.ndarray)
        assert_array_equal(values, [9, 6, 5])
        assert_array_equal(indices, [5, 7, 4])

    def test_error(self):
        ia = dpnp.arange(10).reshape(2, 5)

        # k is negative or out of bounds
        with pytest.raises(ValueError, match="non-negative"):
            dpnp.top_k(ia, -1)
        assert_raises(ValueError, dpnp.top_k, ia, 6)
        assert_raises(TypeError, dpnp.top_k, ia, 1.0)

        # unsupported mode
        assert_raises(ValueError, dpnp.top_k, ia, 1, mode="biggest")
        assert_raises(ValueError, dpnp.top_k, ia, 5, mode="biggest")

        # axis is out of bounds
        assert_raises(AxisError, dpnp.top_k, ia, 1, axis=2)
        assert_raises(AxisError, dpnp.top_k, dpnp.array(1), 1)

        # unsupported input type
        assert_raises(TypeError, dpnp.top_k, ia.asnumpy(), 1)
