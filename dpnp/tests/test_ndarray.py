import copy
import pickle
import warnings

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

from .helper import (
    generate_random_numpy_array,
    get_abs_array,
    get_all_dtypes,
    get_complex_dtypes,
    get_float_dtypes,
    has_support_aspect64,
)
from .third_party.cupy import testing


class TestAsType:
    @pytest.mark.usefixtures("suppress_complex_warning")
    @pytest.mark.parametrize("res_dtype", get_all_dtypes())
    @pytest.mark.parametrize("arr_dtype", get_all_dtypes(no_none=True))
    @pytest.mark.parametrize(
        "arr",
        [[-2, -1, 0, 1, 2], [[-2, -1], [1, 2]], []],
        ids=["1d", "2d", "empty"],
    )
    def test_basic(self, arr, arr_dtype, res_dtype):
        a = get_abs_array(arr, arr_dtype)
        ia = dpnp.array(a)

        expected = a.astype(res_dtype)
        result = ia.astype(res_dtype)
        assert_allclose(result, expected)

    def test_subok_error(self):
        x = dpnp.ones(4)
        with pytest.raises(NotImplementedError):
            x.astype("i4", subok=False)


class TestAttributes:
    def setup_method(self):
        self.one = dpnp.arange(10)
        self.two = dpnp.arange(20).reshape(4, 5)
        self.three = dpnp.arange(60).reshape(2, 5, 6)

    def test_attributes(self):
        assert_equal(self.one.shape, (10,))
        assert_equal(self.two.shape, (4, 5))
        assert_equal(self.three.shape, (2, 5, 6))

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            self.three.shape = (10, 3, 2)
        assert_equal(self.three.shape, (10, 3, 2))

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            self.three.shape = (2, 5, 6)
        assert_equal(self.one.strides, (self.one.itemsize,))

        num = self.two.itemsize
        assert_equal(self.two.strides, (5 * num, num))
        num = self.three.itemsize
        assert_equal(self.three.strides, (30 * num, 6 * num, num))

        assert_equal(self.one.ndim, 1)
        assert_equal(self.two.ndim, 2)
        assert_equal(self.three.ndim, 3)

        num = self.two.itemsize
        assert_equal(self.two.size, 20)
        assert_equal(self.two.nbytes, 20 * num)
        assert_equal(self.two.itemsize, self.two.dtype.itemsize)


@testing.parameterize(*testing.product({"xp": [dpnp, numpy]}))
class TestContains:
    def test_basic(self):
        a = self.xp.arange(10).reshape((2, 5))
        assert 4 in a
        assert 20 not in a

    def test_broadcast(self):
        xp = self.xp
        a = xp.arange(6).reshape((2, 3))
        assert 4 in a
        assert xp.array([0, 1, 2]) in a
        assert xp.array([5, 3, 4]) not in a

    def test_broadcast_error(self):
        a = self.xp.arange(10).reshape((2, 5))
        with pytest.raises(
            ValueError,
            match="operands could not be broadcast together with shapes",
        ):
            self.xp.array([1, 2]) in a

    def test_strides(self):
        xp = self.xp
        a = xp.arange(10).reshape((2, 5))
        a = a[:, ::2]
        assert 4 in a
        assert 8 not in a
        assert xp.full(a.shape[-1], fill_value=2) in a
        assert xp.full_like(a, fill_value=7) in a
        assert xp.full_like(a, fill_value=6) not in a


class TestFormat:
    def test_basic(self):
        a = numpy.array(3.14159)
        ia = dpnp.array(a)

        spec = ".3f"
        assert_equal(format(ia, spec), format(a, spec))

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_1d(self, xp):
        a = xp.array([3.14159])
        with pytest.raises(TypeError, match="unsupported format string"):
            _ = format(a, ".2f")


class TestToBytes:
    @pytest.mark.parametrize("order", ["C", "F", "K", "A", None])
    def test_roundtrip_binary_str(self, order):
        x = generate_random_numpy_array((2, 4, 3), dtype=complex)
        x[0, :, 1] = [numpy.nan, numpy.inf, -numpy.inf, numpy.nan]
        a = dpnp.array(x)

        s = a.tobytes(order=order)
        b = dpnp.frombuffer(s, dtype=a.dtype)
        assert_array_equal(b, a.asnumpy().flatten(order))


class TestAsNumpy:
    # gh-2884: ``order`` keyword was ignored by ``dpnp.asnumpy`` and the
    # resulting NumPy array kept the (possibly non-contiguous) layout of the
    # source array.
    orders = ["C", "F", "A", "K", None]

    def _f_contiguous_array(self):
        # transposing a C-contiguous 2-D array yields an F-contiguous view
        a = dpnp.arange(21, dtype="int32").reshape(7, 3).T
        assert not a.flags["C_CONTIGUOUS"] and a.flags["F_CONTIGUOUS"]
        return a

    def _c_contiguous_array(self):
        a = dpnp.arange(21, dtype="int32").reshape(3, 7)
        assert a.flags["C_CONTIGUOUS"]
        return a

    @pytest.mark.parametrize("order", orders)
    @pytest.mark.parametrize("layout", ["c", "f"])
    def test_iface_order(self, layout, order):
        a = (
            self._c_contiguous_array()
            if layout == "c"
            else (self._f_contiguous_array())
        )
        result = dpnp.asnumpy(a, order=order)

        # numpy.asarray on the host copy is the reference for every order value
        expected = numpy.asarray(a.asnumpy(order="K"), order=order)
        assert isinstance(result, numpy.ndarray)
        assert result.flags["C_CONTIGUOUS"] == expected.flags["C_CONTIGUOUS"]
        assert result.flags["F_CONTIGUOUS"] == expected.flags["F_CONTIGUOUS"]
        assert_array_equal(result, expected)

    def test_iface_default_order_is_c(self):
        a = self._f_contiguous_array()
        result = dpnp.asnumpy(a)
        assert result.flags["C_CONTIGUOUS"]

    @pytest.mark.parametrize("order", orders)
    def test_method_order(self, order):
        a = self._f_contiguous_array()
        result = a.asnumpy(order=order)
        expected = numpy.asarray(a.asnumpy(order="K"), order=order)
        assert result.flags["C_CONTIGUOUS"] == expected.flags["C_CONTIGUOUS"]
        assert result.flags["F_CONTIGUOUS"] == expected.flags["F_CONTIGUOUS"]
        assert_array_equal(result, expected)

    def test_method_default_order_is_c(self):
        # the array method matches ``cupy.ndarray.get`` and defaults to "C"
        a = self._f_contiguous_array()
        result = a.asnumpy()
        assert result.flags["C_CONTIGUOUS"]

    def test_method_order_k_keeps_strides(self):
        # explicit "K" keeps the strides of the source as closely as possible
        a = self._f_contiguous_array()
        result = a.asnumpy(order="K")
        assert not result.flags["C_CONTIGUOUS"]

    @pytest.mark.parametrize("order", orders)
    def test_usm_ndarray_input_order(self, order):
        a = self._f_contiguous_array()
        usm_a = dpnp.get_usm_ndarray(a)
        result = dpnp.asnumpy(usm_a, order=order)
        assert_array_equal(result, dpt.asnumpy(usm_a, order=order))

    @pytest.mark.parametrize("order", orders)
    @pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
    def test_empty_array(self, shape, order):
        # zero-sized arrays are both C- and F-contiguous for any order value
        a = dpnp.empty(shape, dtype="int32")
        result = dpnp.asnumpy(a, order=order)
        assert result.shape == shape
        assert result.dtype == a.dtype
        assert result.flags["C_CONTIGUOUS"] and result.flags["F_CONTIGUOUS"]
        assert_array_equal(result, a.asnumpy(order=order))

    def test_negative_stride(self):
        # a reversed view has a negative stride; "K" preserves it (matching
        # ``dpnp.tensor.asnumpy``) while "C" returns a C-contiguous copy
        a = dpnp.arange(10, dtype="int32")[::-1]
        usm_a = dpnp.get_usm_ndarray(a)

        result_k = dpnp.asnumpy(a, order="K")
        assert_array_equal(result_k, dpt.asnumpy(usm_a))
        assert result_k.strides == dpt.asnumpy(usm_a).strides

        result_c = dpnp.asnumpy(a, order="C")
        assert result_c.flags["C_CONTIGUOUS"]
        assert_array_equal(result_c, result_k)


class TestToFile:
    def _create_data(self):
        x = generate_random_numpy_array((2, 4, 3), dtype=complex)
        x[0, :, 1] = [numpy.nan, numpy.inf, -numpy.inf, numpy.nan]
        return dpnp.array(x)

    @pytest.fixture(params=["string", "path_obj"])
    def tmp_filename(self, tmp_path, request):
        # This fixture covers two cases:
        # one where the filename is a string and
        # another where it is a pathlib object
        filename = tmp_path / "file"
        if request.param == "string":
            filename = str(filename)
        yield filename

    def test_roundtrip_file(self, tmp_filename):
        a = self._create_data()

        with open(tmp_filename, "wb") as f:
            a.tofile(f)

        # reconstruct the array back from the file
        with open(tmp_filename, "rb") as f:
            b = dpnp.fromfile(f, dtype=a.dtype)
        assert_array_equal(b, a.asnumpy().flat)

    def test_roundtrip(self, tmp_filename):
        a = self._create_data()

        a.tofile(tmp_filename)
        b = dpnp.fromfile(tmp_filename, dtype=a.dtype)
        assert_array_equal(b, a.asnumpy().flat)

    def test_sep(self, tmp_filename):
        a = dpnp.array([1.51, 2, 3.51, 4])

        with open(tmp_filename, "w") as f:
            a.tofile(f, sep=",")

        # reconstruct the array
        with open(tmp_filename) as f:
            s = f.read()
        b = dpnp.array([float(p) for p in s.split(",")], dtype=a.dtype)
        assert_array_equal(a, b.asnumpy())

    def test_format(self, tmp_filename):
        a = dpnp.array([1.51, 2, 3.51, 4])

        with open(tmp_filename, "w") as f:
            a.tofile(f, sep=",", format="%.2f")

        # reconstruct the array as a string
        with open(tmp_filename) as f:
            s = f.read()
        assert_equal(s, "1.51,2.00,3.51,4.00")


class TestToList:
    @pytest.mark.parametrize(
        "data", [[1, 2], [[1, 2], [3, 4]]], ids=["1d", "2d"]
    )
    def test_basic(self, data):
        a = numpy.array(data)
        ia = dpnp.array(a)
        assert_array_equal(ia.tolist(), a.tolist())


class TestView:
    def test_none_dtype(self):
        a = numpy.ones((1, 2, 4), dtype=numpy.int32)
        ia = dpnp.array(a)

        expected = a.view()
        result = ia.view()
        assert_allclose(result, expected)

        expected = a.view()  # numpy returns dtype(None) otherwise
        result = ia.view(None)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("dt", [bool, int, float, complex])
    def test_python_types(self, dt):
        a = numpy.ones((8, 4), dtype=numpy.complex64)
        ia = dpnp.array(a)

        result = ia.view(dt)
        if not has_support_aspect64() and dt in [float, complex]:
            dt = result.dtype
        expected = a.view(dt)
        assert_allclose(result, expected)

    def test_nonzero_offset(self):
        # the view must preserve the USM element offset of a sliced array
        # instead of rebasing onto the start of the allocation
        a = numpy.arange(10, dtype=numpy.int32)
        ia = dpnp.array(a)

        expected = a[3:].view()
        result = ia[3:].view()
        assert_array_equal(result, expected)

        expected = a[3:].view(numpy.uint32)
        result = ia[3:].view(dpnp.uint32)
        assert_array_equal(result, expected)

    def test_nonzero_offset_2d(self):
        a = numpy.arange(12, dtype=numpy.int32).reshape(3, 4)
        ia = dpnp.array(a)

        expected = a[1:].view()
        result = ia[1:].view()
        assert_array_equal(result, expected)

        # itemsize-decreasing view on an array with non-zero offset
        expected = a[1:].view(numpy.int16)
        result = ia[1:].view(dpnp.int16)
        assert_array_equal(result, expected)

        # itemsize-increasing view on an array with non-zero offset
        expected = a[1:].view(numpy.int64)
        result = ia[1:].view(dpnp.int64)
        assert_array_equal(result, expected)

    def test_nonzero_offset_negative_strides(self):
        a = numpy.arange(10, dtype=numpy.int32)
        ia = dpnp.array(a)

        expected = a[::-1].view()
        result = ia[::-1].view()
        assert_array_equal(result, expected)

        expected = a[8:2:-2].view()
        result = ia[8:2:-2].view()
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "dt", get_all_dtypes(no_none=True, no_float16=False)
    )
    @pytest.mark.parametrize(
        "sl",
        [
            slice(3, None),
            slice(1, 8),
            slice(2, None, 3),
            slice(None, None, -1),
            slice(8, 2, -2),
            slice(10, None),  # empty result with non-zero offset
        ],
    )
    def test_nonzero_offset_all_dtypes(self, dt, sl):
        a = numpy.arange(10).astype(dt)
        ia = dpnp.array(a)

        expected = a[sl].view()
        result = ia[sl].view()
        assert_array_equal(result, expected)

    def test_nonzero_offset_0d(self):
        a = numpy.arange(10, dtype=numpy.int32)
        ia = dpnp.array(a)

        expected = a[5, ...].view()
        result = ia[5, ...].view()
        assert_array_equal(result, expected)

    def test_nonzero_offset_chained_views(self):
        a = numpy.arange(20, dtype=numpy.int32)
        ia = dpnp.array(a)

        # offsets accumulated over several slicing steps
        expected = a[2:][3:].view()
        result = ia[2:][3:].view()
        assert_array_equal(result, expected)

        # a view of a view keeps the offset as well
        expected = a[4:].view().view(numpy.uint32)
        result = ia[4:].view().view(dpnp.uint32)
        assert_array_equal(result, expected)

    def test_nonzero_offset_shares_memory(self):
        a = numpy.arange(10, dtype=numpy.int32)
        ia = dpnp.array(a)

        iv = ia[3:].view()
        assert iv.data.ptr == ia[3:].data.ptr

        # writing through the view must modify the parent array
        iv[0] = -7
        a[3] = -7
        assert_array_equal(ia, a)

    def test_nonzero_offset_complex_real(self):
        a = numpy.arange(8).astype(numpy.complex64)
        ia = dpnp.array(a)

        expected = a[2:].view(numpy.float32)
        result = ia[2:].view(dpnp.float32)
        assert_array_equal(result, expected)

        b = numpy.arange(8).astype(numpy.float32)
        ib = dpnp.array(b)

        expected = b[2:].view(numpy.complex64)
        result = ib[2:].view(dpnp.complex64)
        assert_array_equal(result, expected)

    def test_nonzero_offset_3d(self):
        a = numpy.arange(24, dtype=numpy.int32).reshape(2, 3, 4)
        ia = dpnp.array(a)

        for sl in [
            numpy.s_[1:],
            numpy.s_[:, 1:, :],
            numpy.s_[:, :, 2:],
            numpy.s_[1:, 1:, 1:],
        ]:
            expected = a[sl].view()
            result = ia[sl].view()
            assert_array_equal(result, expected)

    def test_nonzero_offset_f_order(self):
        a = numpy.asfortranarray(
            numpy.arange(12, dtype=numpy.int32).reshape(3, 4)
        )
        ia = dpnp.asarray(a, order="F")

        expected = a[1:].view()
        result = ia[1:].view()
        assert_array_equal(result, expected)
        assert result.strides == ia[1:].strides

    def test_nonzero_offset_non_contiguous(self):
        a = numpy.arange(12, dtype=numpy.int32).reshape(3, 4)
        ia = dpnp.array(a)

        # a transposed slice and a column slice both have a non-zero offset
        # and a non-contiguous last axis
        for expected, result in [
            (a[1:].T.view(), ia[1:].T.view()),
            (a[:, 1:].view(), ia[:, 1:].view()),
        ]:
            assert_array_equal(result, expected)

        # changing the itemsize is rejected for a non-contiguous last axis,
        # exactly as numpy does
        for xp, x in [(numpy, a[1:].T), (dpnp, ia[1:].T)]:
            with pytest.raises(
                ValueError, match="last axis must be contiguous"
            ):
                x.view(xp.int16)

    @pytest.mark.parametrize("usm_type", ["device", "shared", "host"])
    def test_nonzero_offset_keeps_usm_type_and_queue(self, usm_type):
        ia = dpnp.arange(10, dtype=dpnp.int32, usm_type=usm_type)
        iv = ia[3:].view()

        assert iv.usm_type == ia.usm_type
        assert iv.sycl_queue == ia.sycl_queue
        assert_array_equal(iv, numpy.arange(3, 10, dtype=numpy.int32))

    def test_nonzero_offset_write_through_dtype_change(self):
        a = numpy.arange(6, dtype=numpy.int32)
        ia = dpnp.array(a)

        av, iav = a[2:].view(numpy.int16), ia[2:].view(dpnp.int16)
        av[0] = 99
        iav[0] = 99

        # the write must land in the parent array, at the right offset
        assert_array_equal(ia, a)

    def test_nonzero_offset_compute(self):
        # the kernels must read the view through its own offset, not from the
        # base of the parent allocation
        a = numpy.arange(24, dtype=numpy.float32).reshape(2, 3, 4)
        ia = dpnp.array(a)

        av, iav = a[:, 1:, :].view(), ia[:, 1:, :].view()
        assert_allclose(dpnp.sum(iav), numpy.sum(av))
        assert_allclose(iav * 2, av * 2)

    def test_nonzero_offset_buffer_ctor(self):
        # combines the offset of the `buffer=` array with the offset passed
        # to the ndarray constructor, and then views the result
        base = dpnp.arange(12, dtype=dpnp.int32)
        ia = dpnp.ndarray((4,), dtype=dpnp.int32, buffer=base[2:], offset=1)

        expected = numpy.arange(3, 7, dtype=numpy.int32)
        assert_array_equal(ia, expected)
        assert_array_equal(ia.view(), expected)
        assert_array_equal(ia.view(dpnp.uint32), expected.view(numpy.uint32))

    @pytest.mark.parametrize(
        "src_dt, new_dt",
        [
            (dpnp.complex64, dpnp.uint16),
            (dpnp.complex128, dpnp.float64),
            (dpnp.float64, dpnp.float32),
            (dpnp.int64, dpnp.int8),
            (dpnp.int32, dpnp.int16),
            (dpnp.int16, dpnp.int64),
        ],
    )
    def test_nonzero_offset_buffer_ctor_dtype_mismatch(self, src_dt, new_dt):
        if not has_support_aspect64() and (
            dpnp.dtype(src_dt) in [dpnp.float64, dpnp.complex128]
            or dpnp.dtype(new_dt) in [dpnp.float64, dpnp.complex128]
        ):
            pytest.skip("requires fp64 support")

        # the element offset of the `buffer=` array is expressed in units of
        # the buffer's own dtype and has to be rescaled when the requested
        # dtype has a different itemsize
        base = dpnp.arange(32, dtype=src_dt)
        sl = base[8:]

        byte_offset = 8 * dpnp.dtype(src_dt).itemsize
        size = (base.nbytes - byte_offset) // dpnp.dtype(new_dt).itemsize

        ia = dpnp.ndarray((size,), dtype=new_dt, buffer=sl)
        assert ia.data.ptr == sl.data.ptr
        assert_array_equal(ia, dpnp.asnumpy(sl).view(new_dt))

        # an explicit `offset` is expressed in units of the requested dtype
        # and adds up with the rescaled offset of the buffer
        ia = dpnp.ndarray((size - 1,), dtype=new_dt, buffer=sl, offset=1)
        assert ia.data.ptr == sl.data.ptr + dpnp.dtype(new_dt).itemsize
        assert_array_equal(ia, dpnp.asnumpy(sl).view(new_dt)[1:])

    def test_nonzero_offset_buffer_ctor_usm_ndarray(self):
        # the same rescaling applies when `buffer=` is a bare usm_ndarray
        # rather than a dpnp.ndarray
        base = dpnp.arange(16, dtype=dpnp.complex64)
        sl = base[4:]
        usm_sl = sl.get_array()

        for dt in [dpnp.complex64, dpnp.uint16, dpnp.float32]:
            size = usm_sl.nbytes // dpnp.dtype(dt).itemsize
            ia = dpnp.ndarray((size,), dtype=dt, buffer=usm_sl)
            assert ia.data.ptr == sl.data.ptr

        # and the dtype still defaults to the buffer's one
        ia = dpnp.ndarray((12,), buffer=usm_sl)
        assert ia.dtype == base.dtype
        assert ia.data.ptr == sl.data.ptr

    def test_nonzero_offset_buffer_ctor_write_through(self):
        # a write through the dtype-mismatched view must land in the parent
        # allocation at the offset the buffer points at
        base = dpnp.zeros(16, dtype=dpnp.complex64)
        sl = base[8:]

        ia = dpnp.ndarray((16,), dtype=dpnp.float32, buffer=sl)
        ia[:] = 1

        expected = numpy.zeros(16, dtype=numpy.complex64)
        expected[8:] = 1 + 1j
        assert_array_equal(base, expected)

    def test_misaligned_offset_buffer_ctor_error(self):
        base = dpnp.arange(16, dtype=dpnp.int16)
        # the buffer starts at a byte offset of 6, which is not addressable
        # with an itemsize of 8
        with pytest.raises(ValueError, match="not a multiple"):
            dpnp.ndarray((3,), dtype=dpnp.int64, buffer=base[3:])

        # and the same holds for a bare usm_ndarray buffer
        with pytest.raises(ValueError, match="not a multiple"):
            dpnp.ndarray((3,), dtype=dpnp.int64, buffer=base[3:].get_array())

    def test_misaligned_offset_error(self):
        ia = dpnp.arange(10, dtype=dpnp.int16)
        # numpy supports such a view, but usm_ndarray cannot address memory
        # at a fraction of its element size
        with pytest.raises(ValueError, match="not a multiple"):
            ia[1:9].view(dpnp.int32)

        ia = dpnp.arange(8, dtype=dpnp.float32)
        with pytest.raises(ValueError, match="not a multiple"):
            ia[1:7].view(dpnp.complex64)

    def test_subclass_basic(self):
        class MyArray(dpnp.ndarray):
            pass

        x = dpnp.array([1, 2, 3])
        view = x.view(type=MyArray)

        assert isinstance(view, MyArray)
        assert type(view) is MyArray
        assert (view == x).all()

    def test_subclass_nonzero_offset(self):
        class MyArray(dpnp.ndarray):
            pass

        x = dpnp.arange(10, dtype=dpnp.int32)
        view = x[3:].view(type=MyArray)

        assert type(view) is MyArray
        assert_array_equal(view, numpy.arange(3, 10, dtype=numpy.int32))

    def test_dtype_type_subclass(self):
        class MyArray(dpnp.ndarray):
            pass

        x = dpnp.array([1, 2, 3])

        # All three syntaxes should work identically
        view1 = x.view(type=MyArray)
        view2 = x.view(MyArray)
        view3 = x.view(dtype=MyArray)

        assert type(view1) is MyArray
        assert type(view2) is MyArray
        assert type(view3) is MyArray

    def test_subclass_array_finalize(self):
        class ArrayWithInfo(dpnp.ndarray):
            def __array_finalize__(self, obj):
                self.info = getattr(obj, "info", "default")

        x = dpnp.array([1, 2, 3]).view(type=ArrayWithInfo)
        x.info = "metadata"

        # Create a view - __array_finalize__ should be called
        view = x.view()
        assert hasattr(view, "info")
        assert view.info == "metadata"
        assert type(view) is ArrayWithInfo

    def test_subclass_self_class_preservation(self):
        class MyArray(dpnp.ndarray):
            pass

        x = dpnp.array([1, 2, 3]).view(type=MyArray)

        # View without type parameter should preserve MyArray
        view = x.view()
        assert type(view) is MyArray

    def test_subclass_with_dtype_change(self):
        class MyArray(dpnp.ndarray):
            pass

        x = dpnp.array([1.0, 2.0], dtype=dpnp.float32)
        view = x.view(dtype=dpnp.int32, type=MyArray)

        assert type(view) is MyArray
        assert view.dtype == dpnp.int32

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_subclass_invalid_type(self, xp):
        x = xp.array([1, 2, 3])
        with pytest.raises(
            ValueError, match="Type must be a sub-type of ndarray type"
        ):
            x.view(type=list)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_subclass_double_type_specification(self, xp):
        class MyArray(xp.ndarray):
            pass

        class OtherArray(xp.ndarray):
            pass

        x = xp.array([1, 2, 3])
        with pytest.raises(
            ValueError, match="Cannot specify output type twice"
        ):
            x.view(dtype=MyArray, type=OtherArray)


@pytest.mark.parametrize(
    "arr",
    [
        numpy.array([1]),
        dpnp.array([1]),
        [1],
    ],
    ids=["numpy", "dpnp", "list"],
)
def test_create_from_usm_ndarray_error(arr):
    with pytest.raises(TypeError):
        dpnp.ndarray._create_from_usm_ndarray(arr)


@pytest.mark.parametrize("arr_dtype", get_all_dtypes(no_none=True))
@pytest.mark.parametrize(
    "arr",
    [[-2, -1, 0, 1, 2], [[-2, -1], [1, 2]], []],
    ids=["[-2, -1, 0, 1, 2]", "[[-2, -1], [1, 2]]", "[]"],
)
def test_flatten(arr, arr_dtype):
    a = get_abs_array(arr, arr_dtype)
    ia = dpnp.array(a)
    expected = a.flatten()
    result = ia.flatten()
    assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "shape",
    [(), 0, (0,), (2), (5, 2), (5, 0, 2), (5, 3, 2)],
    ids=["()", "0", "(0,)", "(2)", "(5, 2)", "(5, 0, 2)", "(5, 3, 2)"],
)
@pytest.mark.parametrize("order", ["C", "F"])
def test_flags(shape, order):
    usm_array = dpt.usm_ndarray(shape, order=order)
    a = numpy.ndarray(shape, order=order)
    ia = dpnp.ndarray(shape, order=order)
    assert usm_array.flags == ia.flags
    assert a.flags.c_contiguous == ia.flags.c_contiguous
    assert a.flags.f_contiguous == ia.flags.f_contiguous


@pytest.mark.parametrize(
    "dtype",
    [numpy.complex64, numpy.float32, numpy.int64, numpy.int32, numpy.bool_],
)
@pytest.mark.parametrize("strides", [(1, 4), (4, 1)], ids=["(1, 4)", "(4, 1)"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_flags_strides(dtype, order, strides):
    itemsize = numpy.dtype(dtype).itemsize
    numpy_strides = tuple([el * itemsize for el in strides])
    usm_array = dpt.usm_ndarray(
        (4, 4), dtype=dtype, order=order, strides=strides
    )
    a = numpy.ndarray((4, 4), dtype=dtype, order=order, strides=numpy_strides)
    ia = dpnp.ndarray((4, 4), dtype=dtype, order=order, strides=numpy_strides)
    assert usm_array.flags == ia.flags
    assert a.flags.c_contiguous == ia.flags.c_contiguous
    assert a.flags.f_contiguous == ia.flags.f_contiguous


def test_flags_writable():
    a = dpnp.arange(10, dtype="f4")
    a.flags["W"] = False

    a = a.reshape((5, 2))
    assert not a.flags.writable
    assert not a.T.flags.writable
    assert not a.real.flags.writable
    assert not a[0:3].flags.writable

    a = dpnp.arange(10, dtype="c8")
    a.flags["W"] = False

    assert not a.real.flags.writable
    assert not a.imag.flags.writable


@pytest.mark.parametrize("xp", [dpnp, numpy])
def test_flags_unknown_key(xp):
    a = xp.ones(3)
    with pytest.raises(KeyError, match="Unknown flag"):
        a.flags["unknown key"]


class TestArrayNamespace:
    def test_basic(self):
        a = dpnp.arange(2)
        xp = a.__array_namespace__()
        assert xp is dpnp

    @pytest.mark.parametrize("api_version", [None, "2025.12"])
    def test_api_version(self, api_version):
        a = dpnp.arange(2)
        xp = a.__array_namespace__(api_version=api_version)
        assert xp is dpnp

    @pytest.mark.parametrize(
        "api_version", ["2021.12", "2022.12", "2023.12", "2024.12", "2026.12"]
    )
    def test_unsupported_api_version(self, api_version):
        a = dpnp.arange(2)
        assert_raises_regex(
            ValueError,
            "Only 2025.12 is supported",
            a.__array_namespace__,
            api_version=api_version,
        )

    @pytest.mark.parametrize(
        "api_version",
        [
            2023,
            (2022,),
            [
                2021,
            ],
        ],
    )
    def test_wrong_api_version(self, api_version):
        a = dpnp.arange(2)
        assert_raises_regex(
            TypeError,
            "Expected type str",
            a.__array_namespace__,
            api_version=api_version,
        )


class TestArrayUfunc:
    def test_add(self):
        a = numpy.ones(10)
        b = dpnp.ones(10)
        msg = "An array must be any of supported type"

        with assert_raises_regex(TypeError, msg):
            a + b

        with assert_raises_regex(TypeError, msg):
            b + a

    def test_add_inplace(self):
        a = numpy.ones(10)
        b = dpnp.ones(10)
        with assert_raises_regex(
            TypeError, "operand 'dpnp_array' does not support ufuncs"
        ):
            a += b


class TestItem:
    @pytest.mark.parametrize("args", [2, 7, (1, 2), (2, 0)])
    def test_basic(self, args):
        a = numpy.arange(12).reshape(3, 4)
        ia = dpnp.array(a)

        expected = a.item(args)
        result = ia.item(args)
        assert isinstance(result, int)
        assert expected == result

    def test_0D(self):
        a = numpy.array(5)
        ia = dpnp.array(a)

        expected = a.item()
        result = ia.item()
        assert isinstance(result, int)
        assert expected == result

    def test_error(self):
        ia = dpnp.arange(12).reshape(3, 4)
        with pytest.raises(ValueError):
            ia.item()


# pickle looks a class up by name, so it can't be local to a test
class _PickleSubclass(dpnp.ndarray):
    pass


_layouts = pytest.mark.parametrize(
    "view",
    [lambda x: x, lambda x: x.T, lambda x: x[:, ::2]],
    ids=["C", "F", "strided"],
)


class TestPickle:
    @pytest.mark.parametrize("dtype", get_all_dtypes(no_none=True))
    @pytest.mark.parametrize(
        "shape", [(), (0,), (5,), (2, 3)], ids=["()", "(0,)", "(5,)", "(2, 3)"]
    )
    def test_basic(self, dtype, shape):
        a = generate_random_numpy_array(shape, dtype)
        ia = dpnp.array(a)

        expected = pickle.loads(pickle.dumps(a))
        result = pickle.loads(pickle.dumps(ia))
        assert_array_equal(result, expected)

    @pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
    def test_protocol(self, protocol):
        a = numpy.arange(6, dtype="i4").reshape(2, 3)
        ia = dpnp.array(a)

        result = pickle.loads(pickle.dumps(ia, protocol=protocol))
        assert_array_equal(result, a)

    @_layouts
    def test_layout(self, view):
        a = numpy.arange(12, dtype="i4").reshape(3, 4)
        ia = dpnp.array(a)

        expected = pickle.loads(pickle.dumps(view(a)))
        result = pickle.loads(pickle.dumps(view(ia)))
        assert_array_equal(result, expected)
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.f_contiguous == expected.flags.f_contiguous

    def test_subclass(self):
        ia = dpnp.arange(3).view(type=_PickleSubclass)

        result = pickle.loads(pickle.dumps(ia))
        assert type(result) is _PickleSubclass
        assert_array_equal(result, ia)

    @pytest.mark.skipif(has_support_aspect64(), reason="device supports fp64")
    def test_no_fp64(self):
        # unpickling keeps the dtype instead of downcasting float64 data
        func, args = dpnp.ones(3, dtype="f4").__reduce__()
        args = (*args[:-1], numpy.ones(3, dtype="f8"))
        with pytest.raises(ValueError, match="double-precision"):
            func(*args)


@pytest.mark.parametrize(
    "func", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"]
)
class TestCopy:
    @pytest.mark.parametrize("dtype", get_all_dtypes(no_none=True))
    def test_basic(self, func, dtype):
        a = generate_random_numpy_array((2, 3), dtype)
        ia = dpnp.array(a)

        result = func(ia)
        assert_array_equal(result, func(a))

        result[...] = 0
        assert_array_equal(ia, a)

    @_layouts
    def test_layout(self, func, view):
        a = numpy.arange(12, dtype="i4").reshape(3, 4)
        ia = dpnp.array(a)

        expected = func(view(a))
        result = func(view(ia))
        assert_array_equal(result, expected)
        assert result.flags.c_contiguous == expected.flags.c_contiguous
        assert result.flags.f_contiguous == expected.flags.f_contiguous

    def test_subclass(self, func):
        ia = dpnp.arange(3).view(type=_PickleSubclass)

        result = func(ia)
        assert type(result) is _PickleSubclass
        assert_array_equal(result, ia)

        result[...] = 0
        assert_array_equal(ia, [0, 1, 2])

    def test_subclass_array_finalize(self, func):
        class ArrayWithInfo(dpnp.ndarray):
            def __array_finalize__(self, obj):
                self.info = getattr(obj, "info", "default")

        ia = dpnp.arange(3).view(type=ArrayWithInfo)
        ia.info = "metadata"

        # as in NumPy, `__array_finalize__` gets the original array
        result = func(ia)
        assert type(result) is ArrayWithInfo
        assert result.info == "metadata"


class TestUsmNdarrayProtocol:
    def test_basic(self):
        a = dpnp.arange(256, dtype=dpnp.int64)
        usm_a = dpt.asarray(a)

        assert a.sycl_queue == usm_a.sycl_queue
        assert a.usm_type == usm_a.usm_type
        assert a.dtype == usm_a.dtype
        assert usm_a.usm_data.reference_obj is None
        assert (a == usm_a).all()


def test_print_dpnp_int():
    result = repr(dpnp.array([1, 0, 2, -3, -1, 2, 21, -9], dtype="i4"))
    expected = "array([ 1,  0,  2, -3, -1,  2, 21, -9], dtype=int32)"
    assert result == expected

    result = str(dpnp.array([1, 0, 2, -3, -1, 2, 21, -9], dtype="i4"))
    expected = "[ 1  0  2 -3 -1  2 21 -9]"
    assert result == expected
    # int32
    result = repr(dpnp.array([1, -1, 21], dtype=dpnp.int32))
    expected = "array([ 1, -1, 21], dtype=int32)"
    assert result == expected

    result = str(dpnp.array([1, -1, 21], dtype=dpnp.int32))
    expected = "[ 1 -1 21]"
    assert result == expected
    # uint8
    result = repr(dpnp.array([1, 0, 3], dtype=numpy.uint8))
    expected = "array([1, 0, 3], dtype=uint8)"
    assert result == expected

    result = str(dpnp.array([1, 0, 3], dtype=numpy.uint8))
    expected = "[1 0 3]"
    assert result == expected


@pytest.mark.parametrize("dtype", get_float_dtypes())
def test_print_dpnp_float(dtype):
    result = repr(dpnp.array([1, -1, 21], dtype=dtype))
    expected = "array([ 1., -1., 21.])"
    if dtype is dpnp.float32:
        expected = expected[:-1] + ", dtype=float32)"

    result = str(dpnp.array([1, -1, 21], dtype=dtype))
    expected = "[ 1. -1. 21.]"
    assert result == expected


@pytest.mark.parametrize("dtype", get_complex_dtypes())
def test_print_dpnp_complex(dtype):
    result = repr(dpnp.array([1, -1, 21], dtype=dtype))
    expected = "array([ 1.+0.j, -1.+0.j, 21.+0.j])"
    if dtype is dpnp.complex64:
        expected = expected[:-1] + ", dtype=complex64)"
    assert result == expected

    result = str(dpnp.array([1, -1, 21], dtype=dtype))
    expected = "[ 1.+0.j -1.+0.j 21.+0.j]"
    assert result == expected


def test_print_dpnp_boolean():
    result = repr(dpnp.array([1, 0, 3], dtype=bool))
    expected = "array([ True, False,  True])"
    assert result == expected

    result = str(dpnp.array([1, 0, 3], dtype=bool))
    expected = "[ True False  True]"
    assert result == expected


@pytest.mark.parametrize("character", [dpnp.nan, dpnp.inf])
def test_print_dpnp_special_character(character):
    result = repr(dpnp.array([1.0, 0.0, character, 3.0]))
    expected = f"array([ 1.,  0., {character},  3.])"
    if not has_support_aspect64():
        expected = expected[:-1] + ", dtype=float32)"
    assert result == expected

    result = str(dpnp.array([1.0, 0.0, character, 3.0]))
    expected = f"[ 1.  0. {character}  3.]"
    assert result == expected


# TODO: repr formatting is inconsistent (scientific vs integer-like output)
# This is a minor issue that does not depend on compiler flags
@pytest.mark.skip(reason="SAT-8452")
def test_print_dpnp_1d():
    dtype = dpnp.default_float_type()
    result = repr(dpnp.arange(10000, dtype=dtype))
    expected = "array([0.000e+00, 1.000e+00, 2.000e+00, ..., 9.997e+03, 9.998e+03,\n       9.999e+03], shape=(10000,))"
    if not has_support_aspect64():
        expected = expected[:-1] + ", dtype=float32)"
    assert result == expected

    result = str(dpnp.arange(10000, dtype=dtype))
    expected = (
        "[0.000e+00 1.000e+00 2.000e+00 ... 9.997e+03 9.998e+03 9.999e+03]"
    )
    assert result == expected


def test_print_dpnp_2d():
    dtype = dpnp.default_float_type()
    result = repr(dpnp.array([[1, 2], [3, 4]], dtype=dtype))
    expected = "array([[1., 2.],\n       [3., 4.]])"
    if not has_support_aspect64():
        expected = expected[:-1] + ", dtype=float32)"
    assert result == expected

    result = str(dpnp.array([[1, 2], [3, 4]]))
    expected = "[[1 2]\n [3 4]]"
    assert result == expected


def test_print_dpnp_zero_shape():
    result = repr(dpnp.empty(shape=(0, 0)))
    if has_support_aspect64():
        expected = "array([], shape=(0, 0), dtype=float64)"
    else:
        expected = "array([], shape=(0, 0), dtype=float32)"
    assert result == expected

    result = str(dpnp.empty(shape=(0, 0)))
    expected = "[]"
    assert result == expected


@testing.with_requires("numpy>=2.4")
@pytest.mark.parametrize("xp", [dpnp, numpy])
@pytest.mark.parametrize("shape", [tuple(), (1,), (1, 1), (1, 1, 1)])
class TestPythonScalarConversion:
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_none=True, no_float16=False, no_complex=True)
    )
    def test_bool_conversion(self, xp, shape, dtype):
        a = xp.full(shape, 5, dtype=dtype)
        if xp == dpnp and len(shape) > 0:
            # dpnp behavior differs from NumPy:
            # non-0D singe-element arrays are not convertible to
            # Python bool
            assert_raises(TypeError, bool, a)
        else:
            # NumPy allows conversion to Python bool for
            # non-0D singe-element arrays
            assert bool(a) is True

    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_none=True, no_float16=False, no_complex=True)
    )
    def test_bool_method_conversion(self, xp, shape, dtype):
        a = xp.full(shape, 5, dtype=dtype)
        if xp == dpnp and len(shape) > 0:
            assert_raises(TypeError, getattr(a, "__bool__"))
        else:
            assert a.__bool__() is True

    @pytest.mark.parametrize("func", [float, int, complex])
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_none=True, no_float16=False, no_complex=True)
    )
    def test_non_bool_conversion(self, xp, func, shape, dtype):
        a = xp.full(shape, 5, dtype=dtype)
        if len(shape) > 0:
            # Non-0D arrays are not allowed to be converted to
            # Python numeric scalars
            assert_raises(TypeError, func, a)
        else:
            # 0D arrays are allowed to be converted to
            # Python numeric scalars
            expected = 1 if dtype == xp.bool else 5
            assert func(a) == func(expected)

    @pytest.mark.parametrize("method", ["__float__", "__int__", "__complex__"])
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_none=True, no_float16=False, no_complex=True)
    )
    def test_non_bool_method_conversion(self, xp, method, shape, dtype):
        a = xp.full(shape, 5, dtype=dtype)
        if len(shape) > 0:
            assert_raises(TypeError, getattr(a, method))
        else:
            expected = 1 if dtype == xp.bool else 5
            func = {"__float__": float, "__int__": int, "__complex__": complex}[
                method
            ]
            assert getattr(a, method)() == func(expected)


@pytest.mark.parametrize("index_dtype", [dpnp.int32, dpnp.int64])
def test_array_as_index(index_dtype):
    ind_arr = dpnp.ones((1,), dtype=index_dtype)
    a = dpnp.arange(ind_arr.size + 1)
    assert a[tuple(ind_arr)] == a[1]


# numpy.ndarray.mT is available since numpy >= 2.0
@testing.with_requires("numpy>=2.0")
@pytest.mark.parametrize(
    "shape",
    [(3, 5), (2, 5, 2), (2, 3, 3, 6)],
    ids=["(3, 5)", "(2, 5, 2)", "(2, 3, 3, 6)"],
)
def test_matrix_transpose(shape):
    a = numpy.arange(numpy.prod(shape)).reshape(shape)
    dp_a = dpnp.array(a)

    expected = a.mT
    result = dp_a.mT

    assert_allclose(result, expected)

    # result is a view of dp_a:
    # changing result, modifies dp_a
    first_elem = (0,) * dp_a.ndim

    result[first_elem] = -1.0
    assert dp_a[first_elem] == -1.0


@testing.with_requires("numpy>=2.0")
def test_matrix_transpose_error():
    # 1D array
    dp_a = dpnp.arange(6)
    with pytest.raises(ValueError):
        dp_a.mT


def test_ravel():
    a = dpnp.ones((2, 2))
    b = a.ravel()
    a[0, 0] = 5
    assert_array_equal(a.ravel(), b)


def test_repeat():
    a = numpy.arange(4).repeat(3)
    ia = dpnp.arange(4).repeat(3)
    assert_array_equal(a, ia)


def test_clip():
    a = numpy.arange(10)
    ia = dpnp.arange(10)
    result = dpnp.clip(ia, 3, 7)
    expected = numpy.clip(a, 3, 7)

    assert_array_equal(result, expected)


def test_rmatmul_dpnp_array():
    a = dpnp.ones(10)
    b = dpnp.ones(10)

    class Dummy(dpnp.ndarray):
        def __init__(self, x):
            self._array_obj = x.get_array()

        def __matmul__(self, other):
            return NotImplemented

    d = Dummy(a)

    result = d @ b
    expected = a @ b
    assert (result == expected).all()


def test_rmatmul_numpy_array():
    a = dpnp.ones(10)
    b = numpy.ones(10)

    with pytest.raises(TypeError):
        b @ a


@pytest.mark.parametrize("xp", [dpnp, numpy])
def test_pow_modulo(xp):
    a = xp.array([2, 3, 4])
    b = xp.array([5, 2, 3])

    assert a.__pow__(b, 10) == NotImplemented
    assert a.__rpow__(b, 10) == NotImplemented

    assert (a.__pow__(b, None) == a**b).all()
    assert (a.__rpow__(b, None) == b**a).all()
