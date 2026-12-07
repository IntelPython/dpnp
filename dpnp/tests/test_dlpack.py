import dpctl
import numpy
import pytest
from numpy.testing import assert_array_equal, assert_raises

import dpnp

from .helper import (
    generate_random_numpy_array,
    get_all_dtypes,
    numpy_version,
)


class TestDLPack:
    @pytest.mark.parametrize("stream", [None, dpctl.SyclQueue()])
    def test_stream(self, stream):
        x = dpnp.arange(5)
        x.__dlpack__(stream=stream)

    @pytest.mark.parametrize(
        "stream",
        [1, dict(), dpctl.SyclDevice()],
        ids=["scalar", "dictionary", "device"],
    )
    def test_invaid_stream(self, stream):
        x = dpnp.arange(5)
        assert_raises(TypeError, x.__dlpack__, stream=stream)

    @pytest.mark.parametrize("copy", [True, None, False])
    def test_copy(self, copy):
        x = dpnp.arange(5)
        x.__dlpack__(copy=copy)

    def test_wrong_copy(self):
        x = dpnp.arange(5)
        x.__dlpack__(copy=dpnp.array([1, 2, 3]))

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    @pytest.mark.parametrize("dt", get_all_dtypes(no_none=True))
    def test_dtype_passthrough(self, xp, dt):
        x = xp.arange(5).astype(dt)
        y = xp.from_dlpack(x)

        assert_array_equal(x, y)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_non_contiguous(self, xp):
        x = xp.arange(25).reshape((5, 5))

        y1 = x[0]
        assert_array_equal(y1, xp.from_dlpack(y1))

        y2 = x[:, 0]
        assert_array_equal(y2, xp.from_dlpack(y2))

        y3 = x[1, :]
        assert_array_equal(y3, xp.from_dlpack(y3))

        y4 = x[1]
        assert_array_equal(y4, xp.from_dlpack(y4))

        y5 = xp.diagonal(x).copy()
        assert_array_equal(y5, xp.from_dlpack(y5))

    def test_dlpack_device(self):
        x = dpnp.arange(5)
        assert x.__dlpack_device__()[0] == dpnp.DLDeviceType.kDLOneAPI
        y = dpnp.from_dlpack(x)
        assert y.__dlpack_device__()[0] == dpnp.DLDeviceType.kDLOneAPI
        z = y[::2]
        assert z.__dlpack_device__()[0] == dpnp.DLDeviceType.kDLOneAPI

    def test_import_ordered_after_exporter(self):
        q = dpctl.SyclQueue()
        x = dpnp.zeros(4, dtype="i4", sycl_queue=q)
        a = dpnp.full((1024, 1024), 1 / 1024, dtype="f4", sycl_queue=q)
        for _ in range(4):
            # keeps the device busy, so that the fill of x is still queued
            a = dpnp.matmul(a, a)
        x[...] = 5

        y = dpnp.from_dlpack(x)
        assert y.sycl_queue != x.sycl_queue
        y[...] = 7
        y.sycl_queue.wait()
        assert_array_equal(x, numpy.full(4, 7, dtype="i4"))

    def test_ndim0(self):
        x = dpnp.array(1.0)
        y = dpnp.from_dlpack(x)
        assert_array_equal(x, y)

    @pytest.mark.skipif(
        numpy_version() < "2.1.0", reason="needs device in numpy.from_dlpack"
    )
    @pytest.mark.parametrize("dt", get_all_dtypes(no_none=True))
    def test_ndim0_host_round_trip(self, dt):
        a = generate_random_numpy_array((), dt)
        x = dpnp.array(a)

        # the calls scikit-learn makes to move arrays to the host and back
        y = numpy.from_dlpack(x, device="cpu")
        assert isinstance(y, numpy.ndarray)
        assert y.flags.writeable
        assert_array_equal(y, a)

        z = dpnp.from_dlpack(y, device=x.device)
        assert isinstance(z, dpnp.ndarray)
        assert z.sycl_queue == x.sycl_queue
        assert_array_equal(z, x)

    def test_device(self):
        x = dpnp.arange(5)
        y = dpnp.from_dlpack(x, device=x.__dlpack_device__())
        assert x.device == y.device
        assert x.data.ptr == y.data.ptr

    def test_numpy_input(self):
        x = numpy.arange(10)

        y = dpnp.from_dlpack(x)
        assert isinstance(y, numpy.ndarray)
        assert y.ctypes.data == x.ctypes.data
        assert y.dtype == x.dtype

        z = dpnp.from_dlpack(x, device=(dpnp.DLDeviceType.kDLCPU, 0))
        assert isinstance(z, numpy.ndarray)
        assert z.dtype == y.dtype
