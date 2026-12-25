import copy
import io
import pickle
import tempfile

import dpctl
import numpy
import pytest
from numpy.testing import assert_array_equal, assert_raises

import dpnp
import dpnp.linalg
import dpnp.tensor as dpt
from dpnp.dpnp_array import dpnp_array
from dpnp.dpnp_utils import get_usm_allocations
from dpnp.exceptions import ExecutionPlacementError

from .helper import (
    assert_dtype_allclose,
    generate_random_numpy_array,
    get_all_dtypes,
    is_win_platform,
)

list_of_backend_str = ["cuda", "host", "level_zero", "opencl"]

list_of_device_type_str = ["host", "gpu", "cpu"]

available_devices = [
    d for d in dpctl.get_devices() if not getattr(d, "has_aspect_host", False)
]

valid_dev = []
for device in available_devices:
    if device.default_selector_score < 0:
        pass
    elif device.backend.name not in list_of_backend_str:
        pass
    elif device.device_type.name not in list_of_device_type_str:
        pass
    elif device.backend.name == "opencl" and device.is_gpu:
        # Level Zero is the GPU backend users target
        pass
    else:
        valid_dev.append(device)

dev_ids = [device.filter_string for device in valid_dev]

# own queue per device, so a result on the device's cached queue fails the check
valid_queues = [dpctl.SyclQueue(device) for device in valid_dev]


def assert_sycl_queue_equal(result, expected):
    assert result.backend == expected.backend
    assert result.sycl_context == expected.sycl_context
    assert result.sycl_device == expected.sycl_device
    assert result.is_in_order == expected.is_in_order
    assert result.has_enable_profiling == expected.has_enable_profiling
    exec_queue = dpt.get_execution_queue([result, expected])
    assert exec_queue is not None


def get_all_dev_dtypes(no_float16=True, no_none=True):
    """
    Build a list of (device, dtype) combinations for each device's
    supported dtype.

    """

    device_dtype_pairs = []
    for device in valid_dev:
        dtypes = get_all_dtypes(
            no_float16=no_float16, no_none=no_none, device=device
        )
        for dtype in dtypes:
            device_dtype_pairs.append((device, dtype))
    return device_dtype_pairs


@pytest.mark.parametrize(
    "func, arg, kwargs",
    [
        pytest.param("arange", [-25.7], {"stop": 10**8, "step": 15}),
        pytest.param("bartlett", [10], {}),
        pytest.param("blackman", [10], {}),
        pytest.param("eye", [4, 2], {}),
        pytest.param("empty", [(2, 2)], {}),
        pytest.param(
            "frombuffer", [b"\x01\x02\x03\x04"], {"dtype": dpnp.int32}
        ),
        pytest.param(
            "fromfunction",
            [(lambda i, j: i + j), (3, 3)],
            {"dtype": dpnp.int32},
        ),
        pytest.param("fromiter", [[1, 2, 3, 4]], {"dtype": dpnp.int64}),
        pytest.param("fromstring", ["1 2"], {"dtype": int, "sep": " "}),
        pytest.param("full", [(2, 2)], {"fill_value": 5}),
        pytest.param("geomspace", [1, 4, 8], {}),
        pytest.param("hamming", [10], {}),
        pytest.param("hanning", [10], {}),
        pytest.param("identity", [4], {}),
        pytest.param("kaiser", [10], {"beta": 14}),
        pytest.param("linspace", [0, 4, 8], {}),
        pytest.param("logspace", [0, 4, 8], {}),
        pytest.param("logspace", [0, 4, 8], {"base": [10]}),
        pytest.param("ones", [(2, 2)], {}),
        pytest.param("tri", [3, 5, 2], {}),
        pytest.param("zeros", [(2, 2)], {}),
    ],
)
@pytest.mark.parametrize("device", valid_queues + [None], ids=dev_ids + [None])
def test_array_creation_from_scratch(func, arg, kwargs, device):
    kwargs = dict(kwargs)
    kwargs["device"] = device
    x = getattr(dpnp, func)(*arg, **kwargs)

    if device is None:
        # assert against default device
        assert x.sycl_device == dpctl.select_default_device()
    else:
        assert_sycl_queue_equal(x.sycl_queue, device)


@pytest.mark.parametrize(
    "func, args",
    [
        pytest.param("copy", ["x0"]),
        pytest.param("diag", ["x0"]),
        pytest.param("diag", ["x0.reshape((2,2))"]),
        pytest.param("diagflat", ["x0.reshape((2,2))"]),
        pytest.param("empty_like", ["x0"]),
        pytest.param("full", ["10", "x0[3]"]),
        pytest.param("full_like", ["x0", "5"]),
        pytest.param("geomspace", ["x0[0:3]", "8", "4"]),
        pytest.param("geomspace", ["1", "x0[2:4]", "4"]),
        pytest.param("linspace", ["x0[0:2]", "8", "4"]),
        pytest.param("linspace", ["0", "x0[2:4]", "4"]),
        pytest.param("logspace", ["x0[0:2]", "8", "4"]),
        pytest.param("logspace", ["0", "x0[2:4]", "4"]),
        pytest.param("ones_like", ["x0"]),
        pytest.param("vander", ["x0"]),
        pytest.param("zeros_like", ["x0"]),
    ],
)
@pytest.mark.parametrize("device_x", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("device_y", valid_queues, ids=dev_ids)
def test_array_creation_from_array(func, args, device_x, device_y):
    if func == "linspace" and is_win_platform():
        pytest.skip("CPU driver experiences an instability on Windows.")

    x = dpnp.array([1, 2, 3, 4], device=device_x)
    args = [eval(val, {"x0": x}) for val in args]

    # follow device
    expected = getattr(dpnp, func)(*args)
    assert_sycl_queue_equal(expected.sycl_queue, x.sycl_queue)

    # cross device
    y = getattr(dpnp, func)(*args, device=device_y)
    assert_sycl_queue_equal(y.sycl_queue, x.to_device(device_y).sycl_queue)
    if func != "empty_like":
        # dtype kind only: one of the devices may lack fp64
        assert_dtype_allclose(y, expected.asnumpy(), check_only_type_kind=True)


@pytest.mark.parametrize("device_x", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("device_y", valid_queues, ids=dev_ids)
def test_array_creation_logspace_base(device_x, device_y):
    x = dpnp.array([1, 2, 3, 4], device=device_x)

    # follow device
    expected = dpnp.logspace(0, 8, 4, base=x[1:3])
    assert_sycl_queue_equal(expected.sycl_queue, x.sycl_queue)

    # cross device
    y = dpnp.logspace(0, 8, 4, base=x[1:3], device=device_y)
    assert_sycl_queue_equal(y.sycl_queue, x.to_device(device_y).sycl_queue)
    # dtype kind only: one of the devices may lack fp64
    assert_dtype_allclose(y, expected.asnumpy(), check_only_type_kind=True)


@pytest.mark.parametrize("device", valid_queues + [None], ids=dev_ids + [None])
def test_array_creation_from_file(device):
    with tempfile.TemporaryFile() as fh:
        fh.write(b"\x00\x01\x02\x03\x04\x05\x06\x07\x08")
        fh.flush()

        fh.seek(0)
        x = dpnp.fromfile(fh, device=device)

    if device is None:
        # assert against default device
        assert x.sycl_device == dpctl.select_default_device()
    else:
        assert_sycl_queue_equal(x.sycl_queue, device)


@pytest.mark.parametrize("device", valid_queues + [None], ids=dev_ids + [None])
def test_array_creation_load_txt(device):
    with tempfile.TemporaryFile() as fh:
        fh.write(b"1 2 3 4")
        fh.flush()

        fh.seek(0)
        x = dpnp.loadtxt(fh, device=device)

    if device is None:
        # assert against default device
        assert x.sycl_device == dpctl.select_default_device()
    else:
        assert_sycl_queue_equal(x.sycl_queue, device)


@pytest.mark.parametrize("device_x", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("device_y", valid_queues, ids=dev_ids)
def test_copy_method(device_x, device_y):
    # strided view with an offset
    x = dpnp.arange(12, device=device_x).reshape(3, 4)[1:, ::2]
    y = x.copy()
    assert_sycl_queue_equal(y.sycl_queue, x.sycl_queue)

    q = dpctl.SyclQueue(device_y.sycl_device)
    y = x.copy(sycl_queue=q)
    assert_sycl_queue_equal(y.sycl_queue, q)
    assert_array_equal(y, x)


@pytest.mark.parametrize(
    "func", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"]
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_copy_operation(func, device):
    x = dpnp.array([[1, 2, 3], [4, 5, 6]], device=device)
    y = func(x)
    assert_sycl_queue_equal(y.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_pickle(device):
    x = dpnp.array([[1, 2, 3], [4, 5, 6]], device=device)
    y = pickle.loads(pickle.dumps(x))
    # a queue with default properties comes back as its device's cached queue
    q = dpnp.empty(0, device=x.sycl_device).sycl_queue
    assert_sycl_queue_equal(y.sycl_queue, q)
    assert_array_equal(y, x)


@pytest.mark.parametrize("device", valid_dev, ids=dev_ids)
def test_pickle_in_order_queue(device):
    q = dpctl.SyclQueue(device, property="in_order")
    x = dpnp.arange(3, sycl_queue=q)
    y = dpnp.ones(3, sycl_queue=q)

    x1, y1 = pickle.loads(pickle.dumps((x, y)))
    assert x1.sycl_queue.is_in_order
    assert x1.sycl_device == q.sycl_device
    assert_sycl_queue_equal(x1.sycl_queue, y1.sycl_queue)
    assert_array_equal(x1 + y1, x + y)


@pytest.mark.parametrize("device", valid_dev, ids=dev_ids)
def test_pickle_non_default_context(device):
    q = dpctl.SyclQueue(dpctl.SyclContext([device]), device)
    # data over the 64 KiB pickle frame size goes to the file at once
    x = dpnp.ones(2**17, dtype="u1", sycl_queue=q)
    f = io.BytesIO()
    with pytest.raises(pickle.PicklingError, match="default context"):
        pickle.dump(x, f, protocol=5)
    assert f.tell() < x.nbytes  # failed before the data was written


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_extract(device):
    x = dpnp.arange(3, device=device)
    y = dpnp.array([True, False, True], device=device)
    result = dpnp.extract(x, y)

    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(result.sycl_queue, y.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_meshgrid(device):
    x = dpnp.arange(100, device=device)
    y = dpnp.arange(100, device=device)
    z = dpnp.meshgrid(x, y)
    assert_sycl_queue_equal(z[0].sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(z[1].sycl_queue, y.sycl_queue)


@pytest.mark.parametrize(
    "func,data",
    [
        pytest.param("all", [-1.0, 0.0, 1.0]),
        pytest.param("any", [-1.0, 0.0, 1.0]),
        pytest.param("average", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("abs", [-1.2, 1.2]),
        pytest.param("angle", [[1.0 + 1.0j, 2.0 + 3.0j]]),
        pytest.param("arccos", [-0.5, 0.0, 0.5]),
        pytest.param("arccosh", [1.5, 3.5, 5.0]),
        pytest.param("arcsin", [-0.5, 0.0, 0.5]),
        pytest.param("arcsinh", [-5.0, -3.5, 0.0, 3.5, 5.0]),
        pytest.param("arctan", [-1.0, 0.0, 1.0]),
        pytest.param("arctanh", [-0.5, 0.0, 0.5]),
        pytest.param("argmax", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("argmin", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("argsort", [2.0, 1.0, 7.0, 4.0]),
        pytest.param("argwhere", [[0, 3], [1, 4], [2, 5]]),
        pytest.param("cbrt", [1.0, 8.0, 27.0]),
        pytest.param("ceil", [-1.7, -1.5, -0.2, 0.2, 1.5, 1.7, 2.0]),
        pytest.param("conjugate", [[1.0 + 1.0j, 0.0], [0.0, 1.0 + 1.0j]]),
        pytest.param("copy", [1.0, 2.0, 3.0]),
        pytest.param("corrcoef", [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        pytest.param(
            "cos", [-dpnp.pi / 2, -dpnp.pi / 4, 0.0, dpnp.pi / 4, dpnp.pi / 2]
        ),
        pytest.param("cosh", [-5.0, -3.5, 0.0, 3.5, 5.0]),
        pytest.param("cov", [[0, 1, 2], [2, 1, 0]]),
        pytest.param("count_nonzero", [3, 0, 2, -1.2]),
        pytest.param("cumlogsumexp", [[1, 2, 3], [4, 5, 6]]),
        pytest.param("cumprod", [[1, 2, 3], [4, 5, 6]]),
        pytest.param("cumsum", [[1, 2, 3], [4, 5, 6]]),
        pytest.param("cumulative_prod", [1, 2, 3, 4, 5, 6]),
        pytest.param("cumulative_sum", [1, 2, 3, 4, 5, 6]),
        pytest.param("degrees", [dpnp.pi, dpnp.pi / 2, 0]),
        pytest.param("diagonal", [[[1, 2], [3, 4]]]),
        pytest.param("diff", [1.0, 2.0, 4.0, 7.0, 0.0]),
        pytest.param("ediff1d", [1.0, 2.0, 4.0, 7.0, 0.0]),
        pytest.param("exp", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("exp2", [0.0, 1.0, 2.0]),
        pytest.param("expm1", [1.0e-10, 1.0, 2.0, 4.0, 7.0]),
        pytest.param("fabs", [-1.2, 1.2]),
        pytest.param(
            "fix",
            [2.1, 2.9, -2.1, -2.9],
            marks=pytest.mark.filterwarnings("ignore::DeprecationWarning"),
        ),
        pytest.param("flatnonzero", [-2, -1, 0, 1, 2]),
        pytest.param("floor", [-1.7, -1.5, -0.2, 0.2, 1.5, 1.7, 2.0]),
        pytest.param("gradient", [1.0, 2.0, 4.0, 7.0, 11.0, 16.0]),
        pytest.param("histogram_bin_edges", [0, 0, 0, 1, 2, 3, 3, 4, 5]),
        pytest.param("i0", [0, 1, 2, 3]),
        pytest.param(
            "imag", [complex(1.0, 2.0), complex(3.0, 4.0), complex(5.0, 6.0)]
        ),
        pytest.param("iscomplex", [1 + 1j, 1 + 0j, 4.5, 3, 2, 2j]),
        pytest.param("isreal", [1 + 1j, 1 + 0j, 4.5, 3, 2, 2j]),
        pytest.param("log", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("log10", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("log1p", [1.0e-10, 1.0, 2.0, 4.0, 7.0]),
        pytest.param("log2", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("logsumexp", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("max", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("mean", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("median", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("min", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("nanargmax", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nanargmin", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nancumprod", [1.0, dpnp.nan]),
        pytest.param("nancumsum", [1.0, dpnp.nan]),
        pytest.param("nanmax", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nanmean", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nanmedian", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nanmin", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nanprod", [1.0, dpnp.nan]),
        pytest.param("nanstd", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("nansum", [1.0, dpnp.nan]),
        pytest.param("nanvar", [1.0, 2.0, 4.0, dpnp.nan]),
        pytest.param("negative", [1.0, 0.0, -1.0]),
        pytest.param("positive", [1.0, 0.0, -1.0]),
        pytest.param("prod", [1.0, 2.0]),
        pytest.param(
            "proj",
            [complex(1, 2), complex(dpnp.inf, -1), complex(0, -dpnp.inf)],
        ),
        pytest.param("ptp", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("radians", [180, 90, 45, 0]),
        pytest.param(
            "real", [complex(1.0, 2.0), complex(3.0, 4.0), complex(5.0, 6.0)]
        ),
        pytest.param("real_if_close", [2.1 + 4e-15j, 5.2 + 3e-16j]),
        pytest.param("reciprocal", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("reduce_hypot", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("rot90", [[1, 2], [3, 4]]),
        pytest.param("rsqrt", [1.0, 8.0, 27.0]),
        pytest.param("sign", [-5.0, 0.0, 4.5]),
        pytest.param("signbit", [-5.0, 0.0, 4.5]),
        pytest.param(
            "sin", [-dpnp.pi / 2, -dpnp.pi / 4, 0.0, dpnp.pi / 4, dpnp.pi / 2]
        ),
        pytest.param("sinc", [-5.0, -3.5, 0.0, 2.5, 4.3]),
        pytest.param("sinh", [-5.0, -3.5, 0.0, 3.5, 5.0]),
        pytest.param("sort", [2.0, 1.0, 7.0, 4.0]),
        pytest.param("sort_complex", [1 + 2j, 2 - 1j, 3 - 2j, 3 - 3j, 3 + 5j]),
        pytest.param("spacing", [1, 2, -3, 0]),
        pytest.param("sqrt", [1.0, 3.0, 9.0]),
        pytest.param("square", [1.0, 3.0, 9.0]),
        pytest.param("std", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("sum", [1.0, 2.0]),
        pytest.param(
            "tan", [-dpnp.pi / 2, -dpnp.pi / 4, 0.0, dpnp.pi / 4, dpnp.pi / 2]
        ),
        pytest.param("tanh", [-5.0, -3.5, 0.0, 3.5, 5.0]),
        pytest.param("trace", numpy.eye(3)),
        pytest.param("tril", numpy.ones((3, 3))),
        pytest.param("triu", numpy.ones((3, 3))),
        pytest.param("trapezoid", [1, 2, 3]),
        pytest.param("trim_zeros", [0, 0, 0, 1, 2, 3, 0, 2, 1, 0]),
        pytest.param("trunc", [-1.7, -1.5, -0.2, 0.2, 1.5, 1.7, 2.0]),
        pytest.param("unwrap", [[0, 1, 2, -1, 0]]),
        pytest.param("var", [1.0, 2.0, 4.0, 7.0]),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_1in_1out(func, data, device):
    x = dpnp.array(data, device=device)
    result = getattr(dpnp, func)(x)
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    out = dpnp.empty_like(result)
    try:
        # some functions do not support out kwarg
        getattr(dpnp, func)(x, out=out)
        assert_sycl_queue_equal(out.sycl_queue, x.sycl_queue)
    except TypeError:
        pass


@pytest.mark.parametrize(
    "func, data",
    [
        pytest.param("frexp", numpy.arange(9)),
        pytest.param("minmax", [1.0, 2.0, 4.0, 7.0]),
        pytest.param("modf", [0, 3.5]),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_1in_2out(func, data, device):
    x = dpnp.array(data, device=device)
    res1, res2 = getattr(dpnp, func)(x)
    assert_sycl_queue_equal(res1.sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(res2.sycl_queue, x.sycl_queue)

    out1 = dpnp.empty_like(res1)
    out2 = dpnp.empty_like(res2)
    try:
        # some functions do not support out kwarg
        getattr(dpnp, func)(x, out=(out1, out2))
        assert_sycl_queue_equal(out1.sycl_queue, x.sycl_queue)
        assert_sycl_queue_equal(out2.sycl_queue, x.sycl_queue)
    except TypeError:
        pass


@pytest.mark.parametrize(
    "func,data1,data2",
    [
        pytest.param(
            "add",
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        ),
        pytest.param(
            "allclose", [1.0, dpnp.inf, -dpnp.inf], [1.0, dpnp.inf, -dpnp.inf]
        ),
        pytest.param("append", [1, 2, 3], [4, 5, 6]),
        pytest.param("arctan2", [-1, +1, +1, -1], [-1, -1, +1, +1]),
        pytest.param("compress", [0, 1, 1, 0], [0, 1, 2, 3]),
        pytest.param("copysign", [0.0, 1.0, 2.0], [-1.0, 0.0, 1.0]),
        pytest.param("convolve", [1, 2, 3], [4, 5, 6]),
        pytest.param(
            "corrcoef",
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]],
        ),
        pytest.param("correlate", [1, 2, 3], [4, 5, 6]),
        pytest.param("cov", [-2.1, -1, 4.3], [3, 1.1, 0.12]),
        pytest.param("cross", [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
        pytest.param("digitize", [0.2, 6.4, 3.0], [0.0, 1.0, 2.5, 4.0]),
        pytest.param(
            "divide", [0.0, 1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 4.0, 4.0, 4.0]
        ),
        # dpnp.dot has 3 different implementations based on input arrays dtype
        # checking all of them
        pytest.param("dot", [3.0, 4.0, 5.0], [1.0, 2.0, 3.0]),
        pytest.param("dot", [3, 4, 5], [1, 2, 3]),
        pytest.param("dot", [3 + 2j, 4 + 1j, 5], [1, 2 + 3j, 3]),
        pytest.param("extract", [False, True, True, False], [0, 1, 2, 3]),
        pytest.param(
            "float_power", [0, 1, 2, 3, 4, 5], [1.0, 2.0, 3.0, 3.0, 2.0, 1.0]
        ),
        pytest.param(
            "floor_divide", [1.0, 2.0, 3.0, 4.0], [2.5, 2.5, 2.5, 2.5]
        ),
        pytest.param("fmax", [2.0, 3.0, 4.0], [1.0, 5.0, 2.0]),
        pytest.param("fmin", [2.0, 3.0, 4.0], [1.0, 5.0, 2.0]),
        pytest.param(
            "fmod",
            [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        ),
        pytest.param("gcd", [0, 1, 2, 3, 4, 5], [20, 20, 20, 20, 20, 20]),
        pytest.param(
            "gradient",
            [1.0, 2.0, 4.0, 7.0, 11.0, 16.0],
            [0.0, 1.0, 1.5, 3.5, 4.0, 6.0],
        ),
        pytest.param("heaviside", [-1.5, 0, 2.0], [0.5]),
        pytest.param(
            "histogram_bin_edges", [0, 0, 0, 1, 2, 3, 3, 4, 5], [1, 2]
        ),
        pytest.param("hypot", [1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -4.0, -5.0]),
        pytest.param("inner", [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
        pytest.param("kron", [3.0, 4.0, 5.0], [1.0, 2.0]),
        pytest.param("lcm", [0, 1, 2, 3, 4, 5], [20, 20, 20, 20, 20, 20]),
        pytest.param("ldexp", [5, 5, 5, 5, 5], [0, 1, 2, 3, 4]),
        pytest.param("logaddexp", [-1, 2, 5, 9], [4, -3, 2, -8]),
        pytest.param("logaddexp2", [-1, 2, 5, 9], [4, -3, 2, -8]),
        pytest.param("maximum", [2.0, 3.0, 4.0], [1.0, 5.0, 2.0]),
        pytest.param("minimum", [2.0, 3.0, 4.0], [1.0, 5.0, 2.0]),
        pytest.param(
            "multiply",
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        ),
        pytest.param("nextafter", [1, 2], [2, 1]),
        pytest.param(
            "outer", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 2.0, 0.0]
        ),
        pytest.param(
            "power",
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            [1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
        ),
        pytest.param(
            "remainder",
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        ),
        pytest.param("round", [1.234, 2.567], 2),
        pytest.param("searchsorted", [11, 12, 13, 14, 15], [-10, 20, 12, 13]),
        pytest.param(
            "subtract",
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        ),
        pytest.param(
            "tensordot",
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
            [[4.0, 4.0, 4.0], [4.0, 4.0, 4.0]],
        ),
        pytest.param("trapezoid", [1, 2, 3], [4, 6, 8]),
        # dpnp.vdot has 3 different implementations based on input arrays dtype
        # checking all of them
        pytest.param("vdot", [3.0, 4.0, 5.0], [1.0, 2.0, 3.0]),
        pytest.param("vdot", [3, 4, 5], [1, 2, 3]),
        pytest.param("vdot", [3 + 2j, 4 + 1j, 5], [1, 2 + 3j, 3]),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_2in_1out(func, data1, data2, device):
    x1 = dpnp.array(data1, device=device)
    x2 = dpnp.array(data2, device=device)
    result = getattr(dpnp, func)(x1, x2)

    assert_sycl_queue_equal(result.sycl_queue, x1.sycl_queue)
    assert_sycl_queue_equal(result.sycl_queue, x2.sycl_queue)

    out = dpnp.empty_like(result)
    try:
        # some function do not support out kwarg
        getattr(dpnp, func)(x1, x2, out=out)
        assert_sycl_queue_equal(out.sycl_queue, x1.sycl_queue)
        assert_sycl_queue_equal(out.sycl_queue, x2.sycl_queue)
    except TypeError:
        pass


@pytest.mark.parametrize(
    "func, data1, data2",
    [
        pytest.param("divmod", numpy.arange(5), numpy.array(3)),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_2in_2out(func, data1, data2, device):
    x1 = dpnp.array(data1, device=device)
    x2 = dpnp.array(data2, device=device)
    res1, res2 = getattr(dpnp, func)(x1, x2)

    assert_sycl_queue_equal(res1.sycl_queue, res2.sycl_queue)
    assert_sycl_queue_equal(res1.sycl_queue, x1.sycl_queue)
    assert_sycl_queue_equal(res1.sycl_queue, x2.sycl_queue)

    out1 = dpnp.empty_like(res1)
    out2 = dpnp.empty_like(res2)
    try:
        # some functions do not support out kwarg
        getattr(dpnp, func)(x1, x2, out=(out1, out2))
        assert_sycl_queue_equal(out1.sycl_queue, out2.sycl_queue)
        assert_sycl_queue_equal(out1.sycl_queue, x1.sycl_queue)
        assert_sycl_queue_equal(out1.sycl_queue, x2.sycl_queue)
    except TypeError:
        pass


@pytest.mark.parametrize(
    "op",
    [
        "all",
        "any",
        "isfinite",
        "isinf",
        "isnan",
        "isneginf",
        "isposinf",
        "logical_not",
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_logic_op_1in(op, device):
    x = dpnp.array(
        [-dpnp.inf, -1.0, 0.0, 1.0, dpnp.inf, dpnp.nan], device=device
    )
    result = getattr(dpnp, op)(x)
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize(
    "op",
    [
        "array_equal",
        "array_equiv",
        "equal",
        "greater",
        "greater_equal",
        "isclose",
        "isin",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
        "not_equal",
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_logic_op_2in(op, device):
    x1 = dpnp.array(
        [-dpnp.inf, -1.0, 0.0, 1.0, dpnp.inf, dpnp.nan], device=device
    )
    x2 = dpnp.array(
        [dpnp.inf, 1.0, 0.0, -1.0, -dpnp.inf, dpnp.nan], device=device
    )

    result = getattr(dpnp, op)(x1, x2)
    assert_sycl_queue_equal(result.sycl_queue, x1.sycl_queue)
    assert_sycl_queue_equal(result.sycl_queue, x2.sycl_queue)


@pytest.mark.parametrize(
    "func, data, scalar",
    [
        pytest.param("searchsorted", [11, 12, 13, 14, 15], 13),
        pytest.param("broadcast_to", numpy.ones(7), (2, 7)),
        pytest.param("partition", [[2.0, 1.0, 7.0], [4.0, 0.0, 3.0]], 1),
        pytest.param("argpartition", [[2.0, 1.0, 7.0], [4.0, 0.0, 3.0]], 1),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_2in_with_scalar_1out(func, data, scalar, device):
    x1 = dpnp.array(data, device=device)
    result = getattr(dpnp, func)(x1, scalar)

    assert_sycl_queue_equal(result.sycl_queue, x1.sycl_queue)


@pytest.mark.parametrize(
    "func,data1,data2",
    [
        pytest.param(
            "add",
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
            [0.0, 1.0, 2.0],
        ),
        pytest.param("divide", [0.0, 1.0, 2.0, 3.0, 4.0], [4.0]),
        pytest.param("floor_divide", [1.0, 2.0, 3.0, 4.0], [2.5]),
        pytest.param("fmod", [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], [2.0]),
        pytest.param(
            "multiply",
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
            [0.0, 1.0, 2.0],
        ),
        pytest.param("remainder", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [5.0]),
        pytest.param(
            "subtract",
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
            [0.0, 1.0, 2.0],
        ),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_2in_broadcasting(func, data1, data2, device):
    x1 = dpnp.array(data1, device=device)
    x2 = dpnp.array(data2, device=device)
    result = getattr(dpnp, func)(x1, x2)

    assert_sycl_queue_equal(result.sycl_queue, x1.sycl_queue)


@pytest.mark.parametrize(
    "func",
    [
        "add",
        "copysign",
        "divide",
        "floor_divide",
        "fmod",
        "maximum",
        "minimum",
        "multiply",
        "outer",
        "power",
        "remainder",
        "subtract",
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_2in_1out_diff_queue_but_equal_context(func, device):
    x1 = dpnp.arange(10)
    x2 = dpnp.arange(10, sycl_queue=dpctl.SyclQueue(device.sycl_device))[::-1]
    with assert_raises((ValueError, ExecutionPlacementError)):
        getattr(dpnp, func)(x1, x2)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_flat(device):
    x = dpnp.arange(6, device=device)
    y = dpnp.array([0, 2, 4], device=device)

    # getitem keeps the result on the input's queue
    assert_sycl_queue_equal(x.flat[1:4].sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(x.flat[y].sycl_queue, x.sycl_queue)

    # setitem keeps the array on its queue (array-index and slice paths)
    x.flat[y] = dpnp.arange(3, device=device)
    x.flat[1:4] = dpnp.arange(3, device=device)
    assert_sycl_queue_equal(x.flat[y].sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_flat_setitem_diff_queue(device):
    a = dpnp.arange(6, device=device)
    q = dpctl.SyclQueue(device.sycl_device)
    v = dpnp.arange(2, sycl_queue=q)
    m = dpnp.array([True, False] * 3, sycl_queue=q)
    with assert_raises((ValueError, ExecutionPlacementError)):
        a.flat[0:2] = v
    with assert_raises((ValueError, ExecutionPlacementError)):
        a.flat[m] = -1


@pytest.mark.parametrize("op", ["bitwise_count", "bitwise_not"])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_bitwise_op_1in(op, device):
    x = dpnp.arange(-10, 10, device=device)
    z = getattr(dpnp, op)(x)

    assert_sycl_queue_equal(x.sycl_queue, z.sycl_queue)


@pytest.mark.parametrize(
    "op",
    ["bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_bitwise_op_2in(op, device):
    x = dpnp.arange(25, device=device)
    y = dpnp.arange(25, device=device)[::-1]

    z = getattr(dpnp, op)(x, y)
    zx = getattr(dpnp, op)(x, 7)
    zy = getattr(dpnp, op)(12, y)

    assert_sycl_queue_equal(z.sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(z.sycl_queue, y.sycl_queue)
    assert_sycl_queue_equal(zx.sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(zy.sycl_queue, y.sycl_queue)


class TestMatmul:
    @pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
    @pytest.mark.parametrize("dtype", [dpnp.int32, dpnp.float32])
    @pytest.mark.parametrize(
        "shape1, shape2",
        [
            ((2, 4), (4,)),
            ((4,), (4, 3)),
            ((2, 4), (4, 3)),
            ((2, 0), (0, 3)),
            ((2, 4), (4, 0)),
            ((4, 2, 3), (4, 3, 5)),
            ((4, 2, 3), (4, 3, 1)),
            ((4, 1, 3), (4, 3, 5)),
            ((6, 7, 4, 3), (6, 7, 3, 5)),
        ],
        ids=[
            "((2, 4), (4,))",
            "((4,), (4, 3))",
            "((2, 4), (4, 3))",
            "((2, 0), (0, 3))",
            "((2, 4), (4, 0))",
            "((4, 2, 3), (4, 3, 5))",
            "((4, 2, 3), (4, 3, 1))",
            "((4, 1, 3), (4, 3, 5))",
            "((6, 7, 4, 3), (6, 7, 3, 5))",
        ],
    )
    def test_matmul(self, device, dtype, shape1, shape2):
        # int32 checks dpctl implementation and float32 checks oneMKL
        a = dpnp.arange(numpy.prod(shape1), dtype=dtype, device=device)
        b = dpnp.arange(numpy.prod(shape2), dtype=dtype, device=device)
        a, b = a.reshape(shape1), b.reshape(shape2)
        result = dpnp.matmul(a, b)

        result_queue = result.sycl_queue
        assert_sycl_queue_equal(result_queue, a.sycl_queue)
        assert_sycl_queue_equal(result_queue, b.sycl_queue)

    @pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
    def test_matmul_syrk(self, device):
        a = dpnp.arange(20, dtype=dpnp.float32, device=device).reshape(4, 5)
        result = dpnp.matmul(a, a.mT)
        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((3, 4), (4,)),
        ((2, 3, 4), (4,)),
        ((3, 4), (2, 4)),
        ((5, 1, 3, 4), (2, 4)),
        ((2, 1, 4), (4,)),
    ],
)
def test_matvec(device, shape1, shape2):
    a = dpnp.arange(numpy.prod(shape1), device=device).reshape(shape1)
    b = dpnp.arange(numpy.prod(shape2), device=device).reshape(shape2)
    result = dpnp.matvec(a, b)

    result_queue = result.sycl_queue
    assert_sycl_queue_equal(result_queue, a.sycl_queue)
    assert_sycl_queue_equal(result_queue, b.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((4,), (4,)),  # call_flag: dot
        ((3, 1), (3, 1)),
        ((2, 0), (2, 0)),  # zero-size inputs, 1D output
        ((3, 0, 4), (3, 0, 4)),  # zero-size output
        ((3, 4), (3, 4)),  # call_flag: vecdot
    ],
)
def test_vecdot(device, shape1, shape2):
    a = dpnp.arange(numpy.prod(shape1), device=device).reshape(shape1)
    b = dpnp.arange(numpy.prod(shape2), device=device).reshape(shape2)
    result = dpnp.vecdot(a, b)

    result_queue = result.sycl_queue
    assert_sycl_queue_equal(result_queue, a.sycl_queue)
    assert_sycl_queue_equal(result_queue, b.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((3,), (3, 4)),
        ((3,), (2, 3, 4)),
        ((2, 3), (3, 4)),
        ((2, 3), (5, 1, 3, 4)),
        ((3,), (2, 3, 1)),
    ],
)
def test_vecmat(device, shape1, shape2):
    a = dpnp.arange(numpy.prod(shape1), device=device).reshape(shape1)
    b = dpnp.arange(numpy.prod(shape2), device=device).reshape(shape2)
    result = dpnp.vecmat(a, b)

    result_queue = result.sycl_queue
    assert_sycl_queue_equal(result_queue, a.sycl_queue)
    assert_sycl_queue_equal(result_queue, b.sycl_queue)


@pytest.mark.parametrize(
    "func, args, kwargs",
    [
        pytest.param("normal", [], {"loc": 1.0, "scale": 3.4, "size": (5, 12)}),
        pytest.param("rand", [20], {}),
        pytest.param(
            "randint",
            [],
            {"low": 2, "high": 15, "size": (4, 8, 16), "dtype": dpnp.int32},
        ),
        pytest.param("randn", [20], {}),
        pytest.param("random", [], {"size": (35, 45)}),
        pytest.param(
            "random_integers",
            [],
            {"low": -17, "high": 3, "size": (12, 16)},
            marks=pytest.mark.filterwarnings(
                "ignore:This function is deprecated:DeprecationWarning"
            ),
        ),
        pytest.param("random_sample", [], {"size": (7, 7)}),
        pytest.param("ranf", [], {"size": (10, 7, 12)}),
        pytest.param("sample", [], {"size": (7, 9)}),
        pytest.param("standard_normal", [], {"size": (4, 4, 8)}),
        pytest.param(
            "uniform", [], {"low": 1.0, "high": 2.0, "size": (4, 2, 5)}
        ),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("usm_type", ["host", "device", "shared"])
def test_random(func, args, kwargs, device, usm_type):
    kwargs = {**kwargs, "device": device, "usm_type": usm_type}

    # test with default SYCL queue per a device
    res_array = getattr(dpnp.random, func)(*args, **kwargs)
    assert_sycl_queue_equal(res_array.sycl_queue, device)
    assert usm_type == res_array.usm_type

    sycl_queue = dpctl.SyclQueue(device.sycl_device, property="in_order")
    kwargs["device"] = None
    kwargs["sycl_queue"] = sycl_queue

    # test with in-order SYCL queue per a device and passed as argument
    res_array = getattr(dpnp.random, func)(*args, **kwargs)
    assert usm_type == res_array.usm_type
    assert_sycl_queue_equal(res_array.sycl_queue, sycl_queue)


@pytest.mark.parametrize(
    "func, args, kwargs",
    [
        pytest.param("normal", [], {"loc": 1.0, "scale": 3.4, "size": (5, 12)}),
        pytest.param("rand", [15, 30, 5], {}),
        pytest.param(
            "randint",
            [],
            {"low": 2, "high": 15, "size": (4, 8, 16), "dtype": dpnp.int32},
        ),
        pytest.param("randn", [20, 5, 40], {}),
        pytest.param("random_sample", [], {"size": (7, 7)}),
        pytest.param("standard_normal", [], {"size": (4, 4, 8)}),
        pytest.param(
            "uniform", [], {"low": 1.0, "high": 2.0, "size": (4, 2, 5)}
        ),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("usm_type", ["host", "device", "shared"])
def test_random_state(func, args, kwargs, device, usm_type):
    kwargs = {**kwargs, "usm_type": usm_type}

    # test with default SYCL queue per a device
    rs = dpnp.random.RandomState(seed=1234567, device=device)
    res_array = getattr(rs, func)(*args, **kwargs)
    assert_sycl_queue_equal(res_array.sycl_queue, device)
    assert usm_type == res_array.usm_type

    sycl_queue = dpctl.SyclQueue(device.sycl_device, property="in_order")

    # test with in-order SYCL queue per a device and passed as argument
    seed = (147, 56, 896) if device.sycl_device.is_cpu else 987654
    rs = dpnp.random.RandomState(seed, sycl_queue=sycl_queue)
    res_array = getattr(rs, func)(*args, **kwargs)
    assert usm_type == res_array.usm_type
    assert_sycl_queue_equal(res_array.sycl_queue, sycl_queue)


_generator_methods = [
    pytest.param("beta", [0.5, 2.0], {"size": (3, 4)}),
    pytest.param("binomial", [10, 0.3], {"size": (3, 4)}),
    pytest.param("chisquare", [3.0], {"size": (3, 4)}),
    pytest.param(
        "choice", [5], {"size": (3, 4), "p": [0.1, 0.2, 0.3, 0.2, 0.2]}
    ),
    pytest.param("choice", [5], {"size": 3, "replace": False}),
    pytest.param("dirichlet", [[0.5, 1.5]], {"size": 3}),
    pytest.param("exponential", [2.0], {"size": (3, 4)}),
    pytest.param("f", [2.0, 3.0], {"size": (3, 4)}),
    pytest.param("gamma", [2.0], {"size": (3, 4)}),
    pytest.param("geometric", [0.3], {"size": (3, 4)}),
    pytest.param("gumbel", [], {"size": (3, 4)}),
    pytest.param("hypergeometric", [5, 7, 4], {"size": (3, 4)}),
    pytest.param("integers", [0, 10], {"size": (3, 4)}),
    pytest.param("laplace", [], {"size": (3, 4)}),
    pytest.param("logistic", [], {"size": (3, 4)}),
    pytest.param("lognormal", [], {"size": (3, 4)}),
    pytest.param("logseries", [0.5], {"size": (3, 4)}),
    pytest.param("multinomial", [5, [0.2, 0.8]], {"size": 3}),
    pytest.param("multivariate_hypergeometric", [[3, 4], 2], {"size": 3}),
    pytest.param(
        "multivariate_normal", [[0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]], {}
    ),
    pytest.param("negative_binomial", [3, 0.4], {"size": (3, 4)}),
    pytest.param("noncentral_chisquare", [3.0, 1.0], {"size": (3, 4)}),
    pytest.param("noncentral_f", [2.0, 3.0, 1.0], {"size": (3, 4)}),
    pytest.param("normal", [], {"size": (3, 4)}),
    pytest.param("pareto", [2.0], {"size": (3, 4)}),
    pytest.param("permutation", [5], {}),
    pytest.param("poisson", [3.0], {"size": (3, 4)}),
    pytest.param("power", [2.0], {"size": (3, 4)}),
    pytest.param("random", [], {"size": (3, 4)}),
    pytest.param("rayleigh", [], {"size": (3, 4)}),
    pytest.param("standard_cauchy", [], {"size": (3, 4)}),
    pytest.param("standard_exponential", [], {"size": (3, 4)}),
    pytest.param("standard_gamma", [2.0], {"size": (3, 4)}),
    pytest.param("standard_normal", [], {"size": (3, 4)}),
    pytest.param("standard_t", [3.0], {"size": (3, 4)}),
    pytest.param("triangular", [0.0, 1.0, 3.0], {"size": (3, 4)}),
    pytest.param("uniform", [], {"size": (3, 4)}),
    pytest.param("vonmises", [0.0, 1.0], {"size": (3, 4)}),
    pytest.param("wald", [1.0, 2.0], {"size": (3, 4)}),
    pytest.param("weibull", [2.0], {"size": (3, 4)}),
    pytest.param("zipf", [2.0], {"size": (3, 4)}),
]


@pytest.mark.parametrize("func, args, kwargs", _generator_methods)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_generator(func, args, kwargs, device):
    rng = dpnp.random.default_rng(1, device=device)
    res = getattr(rng, func)(*args, **kwargs)
    assert_sycl_queue_equal(res.sycl_queue, device)
    assert_sycl_queue_equal(res.sycl_queue, rng.sycl_queue)

    sycl_queue = dpctl.SyclQueue(device.sycl_device, property="in_order")
    rng = dpnp.random.default_rng(1, sycl_queue=sycl_queue)
    res = getattr(rng, func)(*args, **kwargs)
    assert_sycl_queue_equal(res.sycl_queue, sycl_queue)


@pytest.mark.parametrize(
    "bit_generator",
    [dpnp.random.Philox4x3210, dpnp.random.PCG64DXSM, dpnp.random.MRG32k3a],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_bit_generator(bit_generator, device):
    sycl_queue = dpctl.SyclQueue(device.sycl_device, property="in_order")
    bg = bit_generator(1, sycl_queue=sycl_queue)
    assert_sycl_queue_equal(bg.random_raw(5).sycl_queue, sycl_queue)
    for child in bg.spawn(2):
        assert_sycl_queue_equal(child.sycl_queue, sycl_queue)

    bg = bit_generator(1, device=device)
    assert_sycl_queue_equal(bg.random_raw(5).sycl_queue, device)


@pytest.mark.parametrize("func", ["permutation", "permuted", "shuffle"])
@pytest.mark.parametrize("device", valid_dev, ids=dev_ids)
def test_generator_permutations(func, device):
    sycl_queue = dpctl.SyclQueue(device)
    rng = dpnp.random.default_rng(1, sycl_queue=sycl_queue)
    x = dpnp.arange(10, sycl_queue=sycl_queue)
    res = getattr(rng, func)(x)
    if res is None:
        res = x
    assert_sycl_queue_equal(res.sycl_queue, sycl_queue)


@pytest.mark.parametrize(
    "func, args",
    [
        pytest.param("normal", ["f"]),
        pytest.param("permutation", ["f"]),
        pytest.param("poisson", ["f"]),
        pytest.param("randint", ["i"]),
        pytest.param("shuffle", ["f"]),
    ],
)
@pytest.mark.parametrize("device", valid_dev, ids=dev_ids)
def test_random_param_queue(func, args, device):
    # with no device given, the functions use the queue of the parameters
    sycl_queue = dpctl.SyclQueue(device)
    x = {
        "f": dpnp.full(4, 2.0, sycl_queue=sycl_queue),
        "i": dpnp.full(4, 5, sycl_queue=sycl_queue),
    }
    res = getattr(dpnp.random, func)(*[x[a] for a in args])
    if res is None:
        res = x[args[0]]
    assert_sycl_queue_equal(res.sycl_queue, sycl_queue)


# "f", "i" and "p" stand for float, integer and probability arrays on another
# queue than the generator's
_diff_queue_methods = [
    pytest.param("binomial", ["i", 0.5]),
    pytest.param("choice", ["f"]),
    pytest.param("choice", [4, None, True, "p"]),
    pytest.param("dirichlet", ["f"]),
    pytest.param("geometric", ["p"]),
    pytest.param("hypergeometric", ["i", "i", 1]),
    pytest.param("logseries", ["p"]),
    pytest.param("multinomial", [5, "p"]),
    pytest.param("multivariate_normal", ["f", numpy.eye(4).tolist()]),
    pytest.param("negative_binomial", ["f", 0.5]),
    pytest.param("normal", ["f"]),
    pytest.param("permutation", ["f"]),
    pytest.param("poisson", ["f"]),
    pytest.param("shuffle", ["f"]),
    pytest.param("standard_gamma", ["f"]),
    pytest.param("triangular", [0.0, "f", 5.0]),
    pytest.param("uniform", ["f", 5.0]),
    pytest.param("zipf", ["f"]),
]


def _diff_queue_args(args, device):
    sycl_queue = dpctl.SyclQueue(device.sycl_device)
    x = {
        "f": dpnp.full(4, 2.0, sycl_queue=sycl_queue),
        "i": dpnp.full(4, 5, sycl_queue=sycl_queue),
        "p": dpnp.full(4, 0.25, sycl_queue=sycl_queue),
    }
    return [x[a] if isinstance(a, str) else a for a in args]


@pytest.mark.parametrize(
    "func, args",
    _diff_queue_methods
    + [
        pytest.param("integers", ["i"]),
        pytest.param("multivariate_hypergeometric", ["i", 2]),
        pytest.param("multivariate_hypergeometric", [[3, 4], "i"]),
        pytest.param("permuted", ["f"]),
        pytest.param("permuted", [[1.0, 2.0, 3.0, 4.0]], id="permuted-out"),
        pytest.param("random", [4, None], id="random-out"),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_generator_diff_queue(func, args, device):
    rng = dpnp.random.default_rng(1, device=device)
    args = _diff_queue_args(args, device)
    kwargs = {}
    if func in ("permuted", "random") and not dpnp.is_supported_array_type(
        args[0]
    ):
        kwargs["out"] = _diff_queue_args(["f"], device)[0]
    with assert_raises(ExecutionPlacementError):
        getattr(rng, func)(*args, **kwargs)


@pytest.mark.parametrize(
    "func, args", _diff_queue_methods + [pytest.param("randint", ["i"])]
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_random_state_diff_queue(func, args, device):
    rs = dpnp.random.RandomState(1, device=device)
    args = _diff_queue_args(args, device)
    with assert_raises(ExecutionPlacementError):
        getattr(rs, func)(*args)
    if func != "shuffle":  # shuffle has no device keyword, as in NumPy
        with assert_raises(ExecutionPlacementError):
            getattr(dpnp.random, func)(*args, device=device)


@pytest.mark.parametrize(
    "func, args",
    [
        pytest.param("binomial", ["i", "p"]),
        pytest.param("choice", ["f", None, True, "p"]),
        pytest.param("hypergeometric", ["i", "i", 1]),
        pytest.param("normal", ["f", "f"]),
        pytest.param("triangular", [0.0, "f", "f"]),
        pytest.param("uniform", ["f", "f"]),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_random_func_params_diff_queue(func, args, device):
    # each array on its own queue
    args = [
        _diff_queue_args([a], device)[0] if isinstance(a, str) else a
        for a in args
    ]
    n_states = len(dpnp.random.dpnp_iface_random._dpnp_random_states)
    with assert_raises(ExecutionPlacementError):
        getattr(dpnp.random, func)(*args)
    assert len(dpnp.random.dpnp_iface_random._dpnp_random_states) == n_states


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_einsum(device):
    array_list = []
    for _ in range(3):  # create arrays one by one
        a = dpnp.random.rand(10, 10, device=device)
        array_list.append(a)

    result = dpnp.einsum("ij,jk,kl->il", *array_list)
    _, exec_q = get_usm_allocations(array_list)
    assert_sycl_queue_equal(result.sycl_queue, exec_q)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_pad(device):
    all_modes = [
        "constant",
        "edge",
        "linear_ramp",
        "maximum",
        "mean",
        "median",
        "minimum",
        "reflect",
        "symmetric",
        "wrap",
        "empty",
    ]
    x = dpnp.arange(100, device=device)
    for mode in all_modes:
        result = dpnp.pad(x, (25, 20), mode=mode)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_require(device):
    x = dpnp.arange(10, device=device).reshape(2, 5)
    result = dpnp.require(x, dtype="f4", requirements=["F"])
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    # No requirements
    result = dpnp.require(x, dtype="f4")
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_resize(device):
    x = dpnp.arange(10, device=device)
    result = dpnp.resize(x, (2, 5))
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


class TestFft:
    @pytest.mark.parametrize(
        "func", ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"]
    )
    @pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
    def test_fft(self, func, device):
        dtype = dpnp.float32 if func in ["rfft", "ihfft"] else dpnp.complex64
        x = dpnp.arange(20, dtype=dtype, device=device)
        result = getattr(dpnp.fft, func)(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
    def test_fftn(self, device):
        x = dpnp.arange(24, dtype=dpnp.complex64, device=device)
        x = x.reshape(2, 3, 4)

        result = dpnp.fft.fftn(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

        result = dpnp.fft.ifftn(result)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
    def test_rfftn(self, device):
        x = dpnp.arange(24, dtype=dpnp.float32, device=device)
        x = x.reshape(2, 3, 4)

        result = dpnp.fft.rfftn(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

        result = dpnp.fft.irfftn(result)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize("func", ["fftfreq", "rfftfreq"])
    @pytest.mark.parametrize(
        "device", valid_queues + [None], ids=dev_ids + [None]
    )
    def test_fftfreq(self, func, device):
        result = getattr(dpnp.fft, func)(10, 0.5, device=device)

        if device is None:
            # assert against default device
            assert result.sycl_device == dpctl.select_default_device()
        else:
            assert_sycl_queue_equal(result.sycl_queue, device)

    @pytest.mark.parametrize("func", ["fftshift", "ifftshift"])
    @pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
    def test_fftshift(self, func, device):
        x = dpnp.fft.fftfreq(10, 0.5, device=device)
        result = getattr(dpnp.fft, func)(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


class TestToDevice:
    @pytest.mark.parametrize("device_from", valid_queues, ids=dev_ids)
    @pytest.mark.parametrize("device_to", valid_queues, ids=dev_ids)
    def test_basic(self, device_from, device_to):
        # strided view with an offset
        x = dpnp.arange(12, dtype=dpnp.float32, device=device_from)
        x = x.reshape(3, 4)[1:, ::2]
        y = x.to_device(device_to)

        assert_sycl_queue_equal(y.sycl_queue, device_to)
        assert_array_equal(y, x)

    def test_to_queue(self):
        x = dpnp.full(100, 2, dtype=dpnp.int64)
        q_prof = dpctl.SyclQueue(x.sycl_device, property="enable_profiling")
        y = x.to_device(q_prof)

        assert (x.asnumpy() == y.asnumpy()).all()
        assert_sycl_queue_equal(y.sycl_queue, q_prof)

    def test_stream(self):
        x = dpnp.full(100, 2, dtype=dpnp.int64)
        q_prof = dpctl.SyclQueue(x.sycl_device, property="enable_profiling")
        q_exec = dpctl.SyclQueue(x.sycl_device)

        y = x.to_device(q_prof, stream=q_exec)
        assert (x.asnumpy() == y.asnumpy()).all()
        assert_sycl_queue_equal(y.sycl_queue, q_prof)

        q_exec = dpctl.SyclQueue(x.sycl_device)
        _ = dpnp.linspace(0, 20, num=10**5, sycl_queue=q_exec)
        y = x.to_device(q_prof, stream=q_exec)
        assert (x.asnumpy() == y.asnumpy()).all()
        assert_sycl_queue_equal(y.sycl_queue, q_prof)

    def test_stream_no_sync(self):
        x = dpnp.full(100, 2, dtype=dpnp.int64)
        q_prof = dpctl.SyclQueue(x.sycl_device, property="enable_profiling")

        for stream in [None, x.sycl_queue]:
            y = x.to_device(q_prof, stream=stream)
            assert (x.asnumpy() == y.asnumpy()).all()
            assert_sycl_queue_equal(y.sycl_queue, q_prof)

    @pytest.mark.parametrize(
        "stream",
        [1, dict(), dpctl.SyclDevice()],
        ids=["scalar", "dictionary", "device"],
    )
    def test_invalid_stream(self, stream):
        x = dpnp.ones(2, dtype=dpnp.int64)
        q_prof = dpctl.SyclQueue(x.sycl_device, property="enable_profiling")
        assert_raises(TypeError, x.to_device, q_prof, stream=stream)


# device= picks the cached queue, so this runs on devices
@pytest.mark.parametrize("device", valid_dev, ids=dev_ids)
@pytest.mark.parametrize(
    "func",
    [
        "array",
        "asarray",
        "asarray_chkfinite",
        "asanyarray",
        "ascontiguousarray",
        pytest.param(
            "asfarray",
            marks=pytest.mark.filterwarnings("ignore::DeprecationWarning"),
        ),
        "asfortranarray",
    ],
)
@pytest.mark.parametrize(
    "device_param", ["", "None", "sycl_device"], ids=["Empty", "None", "device"]
)
@pytest.mark.parametrize(
    "queue_param", ["", "None", "sycl_queue"], ids=["Empty", "None", "queue"]
)
def test_array_copy(device, func, device_param, queue_param):
    data = numpy.ones(100)
    dpnp_data = getattr(dpnp, func)(data, device=device)

    kwargs_items = {"device": device_param, "sycl_queue": queue_param}.items()
    kwargs = {
        k: getattr(dpnp_data, v, None) for k, v in kwargs_items if v != ""
    }

    result = dpnp.array(dpnp_data, **kwargs)
    assert_sycl_queue_equal(result.sycl_queue, dpnp_data.sycl_queue)


@pytest.mark.parametrize("copy", [True, False, None])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_array_creation_from_dpctl(copy, device):
    dpt_data = dpt.ones((3, 3), device=device)
    result = dpnp.array(dpt_data, copy=copy)

    assert_sycl_queue_equal(result.sycl_queue, dpt_data.sycl_queue)
    assert isinstance(result, dpnp_array)


@pytest.mark.parametrize("device, dt", get_all_dev_dtypes())
@pytest.mark.parametrize("shape", [tuple(), (2,), (3, 0, 1), (2, 2, 2)])
def test_from_dlpack(shape, device, dt):
    X = dpnp.ones(shape=shape, dtype=dt, device=device)
    Y = dpnp.from_dlpack(X)
    assert_array_equal(X, Y)
    assert X.__dlpack_device__() == Y.__dlpack_device__()
    assert_sycl_queue_equal(X.sycl_queue, Y.sycl_queue)
    assert X.usm_type == Y.usm_type
    if Y.ndim:
        V = Y[::-1]
        W = dpnp.from_dlpack(V)
        assert V.strides == W.strides


@pytest.mark.parametrize("device, dt", get_all_dev_dtypes())
def test_from_dlpack_with_dpt(device, dt):
    X = dpt.ones((64,), dtype=dt, device=device)
    Y = dpnp.from_dlpack(X)
    assert_array_equal(X, Y)
    assert isinstance(Y, dpnp.dpnp_array.dpnp_array)
    assert X.__dlpack_device__() == Y.__dlpack_device__()
    assert X.usm_type == Y.usm_type
    assert_sycl_queue_equal(X.sycl_queue, Y.sycl_queue)


@pytest.mark.parametrize(
    "func,data1,data2",
    [
        pytest.param("column_stack", (1, 2, 3), (2, 3, 4)),
        pytest.param("concatenate", [[1, 2], [3, 4]], [[5, 6]]),
        pytest.param("dstack", [[1], [2], [3]], [[2], [3], [4]]),
        pytest.param("hstack", (1, 2, 3), (4, 5, 6)),
        pytest.param("stack", [1, 2, 3], [4, 5, 6]),
        pytest.param("vstack", [0, 1, 2, 3], [4, 5, 6, 7]),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_concat_stack(func, data1, data2, device):
    x1 = dpnp.array(data1, device=device)
    x2 = dpnp.array(data2, device=device)
    result = getattr(dpnp, func)((x1, x2))

    assert_sycl_queue_equal(result.sycl_queue, x1.sycl_queue)
    assert_sycl_queue_equal(result.sycl_queue, x2.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
class TestDelete:
    @pytest.mark.parametrize(
        "obj",
        [slice(None, None, 2), 3, [2, 3]],
        ids=["slice", "scalar", "list"],
    )
    def test_delete(self, obj, device):
        x = dpnp.arange(5, device=device)
        result = dpnp.delete(x, obj)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    def test_obj_ndarray(self, device):
        x = dpnp.arange(5, device=device)
        y = dpnp.array([1, 4], device=device)
        result = dpnp.delete(x, y)

        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, y.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
class TestInsert:
    @pytest.mark.parametrize(
        "obj",
        [slice(None, None, 2), 3, [2, 3]],
        ids=["slice", "scalar", "list"],
    )
    def test_basic(self, obj, device):
        x = dpnp.arange(5, device=device)
        result = dpnp.insert(x, obj, 3)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize(
        "obj",
        [slice(None, None, 3), 3, [2, 3]],
        ids=["slice", "scalar", "list"],
    )
    def test_values_ndarray(self, obj, device):
        x = dpnp.arange(5, device=device)
        y = dpnp.array([1, 4], device=device)
        result = dpnp.insert(x, obj, y)

        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, y.sycl_queue)

    @pytest.mark.parametrize("values", [-2, [-1, -2]], ids=["scalar", "list"])
    def test_obj_ndarray(self, values, device):
        x = dpnp.arange(5, device=device)
        y = dpnp.array([1, 4], device=device)
        result = dpnp.insert(x, y, values)

        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, y.sycl_queue)

    def test_obj_values_ndarray(self, device):
        x = dpnp.arange(5, device=device)
        y = dpnp.array([1, 4], device=device)
        z = dpnp.array([-1, -3], device=device)
        result = dpnp.insert(x, y, z)

        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, y.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, z.sycl_queue)


@pytest.mark.parametrize(
    "func,data1",
    [
        pytest.param("array_split", [1, 2, 3, 4]),
        pytest.param("split", [1, 2, 3, 4]),
        pytest.param("hsplit", [1, 2, 3, 4]),
        pytest.param(
            "dsplit",
            [[[1, 2, 3, 4], [1, 2, 3, 4]], [[1, 2, 3, 4], [1, 2, 3, 4]]],
        ),
        pytest.param("vsplit", [[1, 2, 3, 4], [1, 2, 3, 4]]),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_split(func, data1, device):
    x1 = dpnp.array(data1, device=device)
    result = getattr(dpnp, func)(x1, 2)
    assert_sycl_queue_equal(result[0].sycl_queue, x1.sycl_queue)
    assert_sycl_queue_equal(result[1].sycl_queue, x1.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_apply_along_axis(device):
    x = dpnp.arange(9, device=device).reshape(3, 3)
    result = dpnp.apply_along_axis(dpnp.sum, 0, x)
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_apply_over_axes(device):
    x = dpnp.arange(18, device=device).reshape(2, 3, 3)
    result = dpnp.apply_over_axes(dpnp.sum, x, [0, 1])
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_piecewise(device):
    x = dpnp.array([0, 0], device=device)
    y = dpnp.array([True, False], device=device)
    z = dpnp.array([1, -1], device=device)
    result = dpnp.piecewise(x, y, z)
    res_sycl_queue = result.sycl_queue

    assert_sycl_queue_equal(res_sycl_queue, x.sycl_queue)
    assert_sycl_queue_equal(res_sycl_queue, y.sycl_queue)
    assert_sycl_queue_equal(res_sycl_queue, z.sycl_queue)


@pytest.mark.parametrize("device_x", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("device_y", valid_queues, ids=dev_ids)
def test_asarray(device_x, device_y):
    # strided view with an offset
    x = dpnp.arange(7, device=device_x)[1::2]
    y = dpnp.asarray([x, x, x], device=device_y)
    assert_sycl_queue_equal(y.sycl_queue, x.to_device(device_y).sycl_queue)
    assert_array_equal(y, dpnp.stack([x, x, x]))


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"prepend": 7}),
        pytest.param({"append": -2}),
        pytest.param({"prepend": -4, "append": 5}),
    ],
)
def test_diff_scalar_append(device, kwargs):
    x = dpnp.arange(7, device=device)
    result = dpnp.diff(x, **kwargs)

    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_clip(device):
    x = dpnp.arange(10, device=device)
    y = dpnp.clip(x, 3, 7)
    assert_sycl_queue_equal(x.sycl_queue, y.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_take(device):
    x = dpnp.arange(5, device=device)
    ind = dpnp.array([0, 2, 4], device=device)
    result = dpnp.take(x, ind, axis=None)
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize(
    "data, ind, axis",
    [
        (numpy.arange(6), numpy.array([0, 2, 4]), None),
        (
            numpy.arange(6).reshape((2, 3)),
            numpy.array([0, 1]).reshape((2, 1)),
            1,
        ),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_take_along_axis(data, ind, axis, device):
    x = dpnp.array(data, device=device)
    ind = dpnp.array(ind, device=device)
    result = dpnp.take_along_axis(x, ind, axis=axis)

    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("sparse", [True, False])
def test_indices(device, sparse):
    sycl_queue = dpctl.SyclQueue(device.sycl_device)
    grid = dpnp.indices((2, 3), sparse=sparse, sycl_queue=sycl_queue)
    for dpnp_array in grid:
        assert_sycl_queue_equal(dpnp_array.sycl_queue, sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_nonzero(device):
    a = dpnp.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)
    x = dpnp.nonzero(a)
    for x_el in x:
        assert_sycl_queue_equal(x_el.sycl_queue, a.sycl_queue)


@pytest.mark.parametrize("device", valid_queues + [None], ids=dev_ids + [None])
@pytest.mark.parametrize("func", ["mgrid", "ogrid"])
def test_grid(device, func):
    result = getattr(dpnp, func)(device=device)[0:4]

    if device is None:
        # assert against default device
        assert result.sycl_device == dpctl.select_default_device()
    else:
        assert_sycl_queue_equal(result.sycl_queue, device)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_where(device):
    ia = dpnp.array([[0, 1, 2], [0, 2, 4], [0, 3, 6]], device=device)
    result = dpnp.where(ia < 4, ia, -1)

    assert_sycl_queue_equal(result.sycl_queue, ia.sycl_queue)


@pytest.mark.parametrize("wgt", [None, numpy.arange(7, 12)])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_bincount(wgt, device):
    iv = dpnp.arange(5, device=device)
    iw = None if wgt is None else dpnp.array(wgt, sycl_queue=iv.sycl_queue)
    result_hist = dpnp.bincount(iv, weights=iw)
    assert_sycl_queue_equal(result_hist.sycl_queue, iv.sycl_queue)


@pytest.mark.parametrize("wgt", [None, numpy.arange(7, 12)])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_histogram(wgt, device):
    iv = dpnp.arange(5, device=device)
    iw = None if wgt is None else dpnp.array(wgt, sycl_queue=iv.sycl_queue)
    result_hist, result_edges = dpnp.histogram(iv, weights=iw)

    assert_sycl_queue_equal(result_hist.sycl_queue, iv.sycl_queue)
    assert_sycl_queue_equal(result_edges.sycl_queue, iv.sycl_queue)


@pytest.mark.parametrize("wgt", [None, numpy.arange(7, 12)])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_histogram2d(wgt, device):
    ix = dpnp.arange(5, device=device)
    iy = dpnp.arange(5, device=device)
    iw = None if wgt is None else dpnp.array(wgt, sycl_queue=ix.sycl_queue)
    result_hist, result_edges_x, result_edges_y = dpnp.histogram2d(
        ix, iy, weights=iw
    )

    assert_sycl_queue_equal(result_hist.sycl_queue, ix.sycl_queue)
    assert_sycl_queue_equal(result_edges_x.sycl_queue, ix.sycl_queue)
    assert_sycl_queue_equal(result_edges_y.sycl_queue, ix.sycl_queue)


@pytest.mark.parametrize("wgt", [None, numpy.arange(7, 12)])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_histogramdd(wgt, device):
    iv = dpnp.arange(5, device=device)
    iw = None if wgt is None else dpnp.array(wgt, sycl_queue=iv.sycl_queue)
    result_hist, result_edges = dpnp.histogramdd(iv, weights=iw)

    assert_sycl_queue_equal(result_hist.sycl_queue, iv.sycl_queue)
    for edge in result_edges:
        assert_sycl_queue_equal(edge.sycl_queue, iv.sycl_queue)


@pytest.mark.parametrize(
    "func", ["tril_indices_from", "triu_indices_from", "diag_indices_from"]
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_tri_diag_indices_from(func, device):
    a = dpnp.ones((3, 3), device=device)
    res = getattr(dpnp, func)(a)
    for x in res:
        assert_sycl_queue_equal(x.sycl_queue, a.sycl_queue)


@pytest.mark.parametrize(
    "func", ["tril_indices", "triu_indices", "diag_indices"]
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_tri_diag_indices(func, device):
    sycl_queue = dpctl.SyclQueue(device.sycl_device)
    res = getattr(dpnp, func)(4, sycl_queue=sycl_queue)
    for x in res:
        assert_sycl_queue_equal(x.sycl_queue, sycl_queue)


@pytest.mark.parametrize("mask_func", ["tril", "triu"])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_mask_indices(mask_func, device):
    sycl_queue = dpctl.SyclQueue(device.sycl_device)
    res = dpnp.mask_indices(4, getattr(dpnp, mask_func), sycl_queue=sycl_queue)
    for x in res:
        assert_sycl_queue_equal(x.sycl_queue, sycl_queue)


@pytest.mark.parametrize("wgt", [None, numpy.arange(7, 12)])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_histogram_bin_edges(wgt, device):
    iv = dpnp.arange(5, device=device)
    iw = None if wgt is None else dpnp.array(wgt, sycl_queue=iv.sycl_queue)
    result_edges = dpnp.histogram_bin_edges(iv, weights=iw)
    assert_sycl_queue_equal(result_edges.sycl_queue, iv.sycl_queue)


@pytest.mark.parametrize("device_x", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("device_y", valid_queues, ids=dev_ids)
def test_astype(device_x, device_y):
    # strided view with an offset
    x = dpnp.arange(7, dtype="i4", device=device_x)[1::2]
    expected = dpnp.astype(x, "f4")
    assert_sycl_queue_equal(expected.sycl_queue, x.sycl_queue)

    sycl_queue = dpctl.SyclQueue(device_y.sycl_device)
    y = dpnp.astype(x, "f4", device=sycl_queue)
    assert_sycl_queue_equal(y.sycl_queue, sycl_queue)
    assert_array_equal(y, expected, strict=True)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_select(device):
    condlist = [dpnp.array([True, False], device=device)]
    choicelist = [dpnp.array([1, 2], device=device)]
    res = dpnp.select(condlist, choicelist)
    assert_sycl_queue_equal(res.sycl_queue, condlist[0].sycl_queue)


@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_unique(axis, device):
    ia = dpnp.array([[1, 1], [2, 3]], device=device)
    result = dpnp.unique(ia, True, True, True, axis=axis)
    for iv in result:
        assert_sycl_queue_equal(iv.sycl_queue, ia.sycl_queue)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("sorted", [True, False])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_top_k(k, sorted, device):
    ia = dpnp.array([[3, 1, 4, 1], [5, 9, 2, 6]], device=device)
    result = dpnp.top_k(ia, k, sorted=sorted)
    for iv in result:
        assert_sycl_queue_equal(iv.sycl_queue, ia.sycl_queue)


@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_nan_to_num(copy, device):
    a = dpnp.array([-dpnp.nan, -1, 0, 1, dpnp.nan], device=device)
    result = dpnp.nan_to_num(a, copy=copy)

    assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)
    assert copy == (result is not a)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize(
    ["to_end", "to_begin"],
    [
        (10, None),
        (None, -10),
        (10, -10),
    ],
)
def test_ediff1d(device, to_end, to_begin):
    x = dpnp.array([1, 3, 5, 7], device=device)
    if to_end:
        to_end = dpnp.array(to_end, device=device)

    if to_begin:
        to_begin = dpnp.array(to_begin, device=device)

    res = dpnp.ediff1d(x, to_end=to_end, to_begin=to_begin)
    assert_sycl_queue_equal(res.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_unravel_index(device):
    x = dpnp.array(2, device=device)
    result = dpnp.unravel_index(x, shape=(2, 2))
    for res in result:
        assert_sycl_queue_equal(res.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_ravel_index(device):
    x = dpnp.array([1, 0], device=device)
    result = dpnp.ravel_multi_index(x, (2, 2))
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device_0", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("device_1", valid_queues, ids=dev_ids)
def test_ix(device_0, device_1):
    x0 = dpnp.array([0, 1], device=device_0)
    x1 = dpnp.array([2, 4], device=device_1)
    ixgrid = dpnp.ix_(x0, x1)
    assert_sycl_queue_equal(ixgrid[0].sycl_queue, x0.sycl_queue)
    assert_sycl_queue_equal(ixgrid[1].sycl_queue, x1.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_choose(device):
    chc = dpnp.arange(5, dtype="i4", device=device)
    inds = dpnp.array([0, 1, 3], dtype="i4", device=device)
    result = dpnp.choose(inds, chc)
    assert_sycl_queue_equal(result.sycl_queue, chc.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
@pytest.mark.parametrize("left", [None, -1.0])
@pytest.mark.parametrize("right", [None, 99.0])
@pytest.mark.parametrize("period", [None, 180.0])
def test_interp(device, left, right, period):
    x = dpnp.linspace(0.1, 9.9, 20, device=device)
    xp = dpnp.linspace(0.0, 10.0, 5, sycl_queue=x.sycl_queue)
    fp = dpnp.array(xp * 2 + 1, sycl_queue=x.sycl_queue)

    l = None if left is None else dpnp.array(left, sycl_queue=x.sycl_queue)
    r = None if right is None else dpnp.array(right, sycl_queue=x.sycl_queue)
    result = dpnp.interp(x, xp, fp, left=l, right=r, period=period)

    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize(
    "func, low, high",
    [
        ("erf", -3, 3),
        ("erfc", -3, 3),
        ("erfcx", -3, 3),
        ("erfinv", -1, 1),
        ("erfcinv", 0, 2),
        ("ndtri", 0, 1),
    ],
)
@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
def test_erf_funcs(func, low, high, device):
    x = dpnp.linspace(low, high, num=5, device=device)

    result = getattr(dpnp.scipy.special, func)(x)
    assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)


@pytest.mark.parametrize("device", valid_queues, ids=dev_ids)
class TestLinAlgebra:
    @pytest.mark.parametrize(
        "data, is_empty",
        [
            ([[1, -2], [2, 5]], False),
            ([[[1, -2], [2, 5]], [[1, -2], [2, 5]]], False),
            ((0, 0), True),
            ((3, 0, 0), True),
        ],
        ids=["2D", "3D", "Empty_2D", "Empty_3D"],
    )
    def test_cholesky(self, data, is_empty, device):
        if is_empty:
            x = dpnp.empty(data, device=device)
        else:
            dtype = dpnp.default_float_type(device)
            x = dpnp.array(data, dtype=dtype, device=device)

        result = dpnp.linalg.cholesky(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize(
        "p", [None, -dpnp.inf, -2, -1, 1, 2, dpnp.inf, "fro", "nuc"]
    )
    def test_cond(self, device, p):
        a = generate_random_numpy_array((2, 4, 4))
        ia = dpnp.array(a, device=device)
        result = dpnp.linalg.cond(ia, p=p)
        assert_sycl_queue_equal(result.sycl_queue, ia.sycl_queue)

    def test_det(self, device):
        data = [[[1, 2], [3, 4]], [[1, 2], [2, 1]], [[1, 3], [3, 1]]]
        x = dpnp.array(data, device=device)
        result = dpnp.linalg.det(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize("func", ["eig", "eigvals", "eigh", "eigvalsh"])
    @pytest.mark.parametrize(
        "shape",
        [(4, 4), (0, 0), (2, 3, 3), (0, 2, 2), (1, 0, 0)],
        ids=["(4, 4)", "(0, 0)", "(2, 3, 3)", "(0, 2, 2)", "(1, 0, 0)"],
    )
    def test_eigenvalue(self, func, shape, device):
        dtype = dpnp.default_float_type(device)
        # Set a `hermitian` flag for generate_random_numpy_array() to
        # get a symmetric array for eigh() and eigvalsh() or
        # non-symmetric for eig() and eigvals()
        is_hermitian = func in ("eigh, eigvalsh")
        a = generate_random_numpy_array(shape, dtype, hermitian=is_hermitian)
        ia = dpnp.array(a, device=device)
        expected_queue = ia.sycl_queue

        if func in ("eig", "eigh"):
            dp_val, dp_vec = getattr(dpnp.linalg, func)(ia)
            assert_sycl_queue_equal(dp_vec.sycl_queue, expected_queue)
        else:  # eighvals or eigvalsh
            dp_val = getattr(dpnp.linalg, func)(ia)

        assert_sycl_queue_equal(dp_val.sycl_queue, expected_queue)

    @pytest.mark.parametrize(
        "shape, is_empty",
        [
            ((2, 2), False),
            ((3, 2, 2), False),
            ((0, 0), True),
            ((0, 2, 2), True),
        ],
        ids=["(2, 2)", "(3, 2, 2)", "(0, 0)", "(0, 2, 2)"],
    )
    def test_inv(self, shape, is_empty, device):
        if is_empty:
            x = dpnp.empty(shape, device=device)
        else:
            dtype = dpnp.default_float_type(device)
            count_elem = numpy.prod(shape)
            x = dpnp.arange(
                1, count_elem + 1, dtype=dtype, device=device
            ).reshape(shape)

        result = dpnp.linalg.inv(x)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize(
        ["m", "n", "nrhs"],
        [(4, 2, 2), (4, 0, 1), (4, 2, 0), (0, 0, 0)],
    )
    def test_lstsq(self, m, n, nrhs, device):
        dtype = dpnp.default_float_type(device)
        a = dpnp.arange(m * n, dtype=dtype, device=device)
        a = a.reshape(m, n)
        b = dpnp.ones((m, nrhs), device=device)
        result = dpnp.linalg.lstsq(a, b)

        for param in result:
            param_queue = param.sycl_queue
            assert_sycl_queue_equal(param_queue, a.sycl_queue)
            assert_sycl_queue_equal(param_queue, b.sycl_queue)

    @pytest.mark.parametrize(
        "data",
        [[[1.0, 2.0], [3.0, 5.0]], [[]], [[[1.0, 2.0], [3.0, 5.0]]], [[[]]]],
    )
    def test_lu_factor(self, data, device):
        a = dpnp.array(data, device=device)
        result = dpnp.scipy.linalg.lu_factor(a)

        for param in result:
            param_queue = param.sycl_queue
            assert_sycl_queue_equal(param_queue, a.sycl_queue)

    @pytest.mark.parametrize(
        "data",
        [[[1.0, 2.0], [3.0, 5.0]], [[]], [[[1.0, 2.0], [3.0, 5.0]]], [[[]]]],
    )
    def test_lu(self, data, device):
        a = dpnp.array(data, device=device)
        result = dpnp.scipy.linalg.lu(a)

        for param in result:
            param_queue = param.sycl_queue
            assert_sycl_queue_equal(param_queue, a.sycl_queue)

    @pytest.mark.parametrize(
        "a_data, b_data",
        [
            ([[1.0, 2.0], [3.0, 5.0]], [1.0, 2.0]),
            ([[1.0, 2.0], [3.0, 5.0]], numpy.empty((2, 0))),
            ([[[1.0, 2.0], [3.0, 5.0]]], [1.0, 2.0]),
            ([[[1.0, 2.0], [3.0, 5.0]]], numpy.empty((2, 0, 2))),
        ],
    )
    def test_lu_solve(self, a_data, b_data, device):
        a = dpnp.array(a_data, device=device)
        lu, piv = dpnp.scipy.linalg.lu_factor(a)
        b = dpnp.array(b_data, device=device)

        result = dpnp.scipy.linalg.lu_solve((lu, piv), b)

        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, b.sycl_queue)

    @pytest.mark.parametrize(
        "data",
        [
            [[4.0, 2.0], [2.0, 3.0]],
            numpy.empty((0, 0)),
            [[[4.0, 2.0], [2.0, 3.0]]],
            numpy.empty((1, 0, 0)),
        ],
    )
    def test_cho_factor(self, data, device):
        a = dpnp.array(data, device=device)
        c, _ = dpnp.scipy.linalg.cho_factor(a)
        assert_sycl_queue_equal(c.sycl_queue, a.sycl_queue)

    @pytest.mark.parametrize(
        "a_data, b_data",
        [
            ([[4.0, 2.0], [2.0, 3.0]], [1.0, 2.0]),
            ([[4.0, 2.0], [2.0, 3.0]], numpy.empty((2, 0))),
            ([[[4.0, 2.0], [2.0, 3.0]]], [1.0, 2.0]),
            ([[[4.0, 2.0], [2.0, 3.0]]], numpy.empty((1, 2, 0))),
        ],
    )
    def test_cho_solve(self, a_data, b_data, device):
        a = dpnp.array(a_data, device=device)
        c, low = dpnp.scipy.linalg.cho_factor(a)
        b = dpnp.array(b_data, device=device)

        result = dpnp.scipy.linalg.cho_solve((c, low), b)

        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, b.sycl_queue)

    @pytest.mark.parametrize("c_shape", [(2, 2), (1, 2, 2)])
    def test_cho_solve_diff_queue(self, c_shape, device):
        c = dpnp.full(c_shape, 2.0, device=device)
        b = dpnp.ones(2, sycl_queue=dpctl.SyclQueue(device.sycl_device))

        with assert_raises((ValueError, ExecutionPlacementError)):
            dpnp.scipy.linalg.cho_solve((c, False), b)

    @pytest.mark.parametrize(
        "a_data, b_data",
        [
            ([[2.0, 1.0], [0.0, 3.0]], [1.0, 2.0]),
            ([[2.0, 1.0], [0.0, 3.0]], numpy.empty((2, 0))),
            ([[[2.0, 1.0], [0.0, 3.0]]], [1.0, 2.0]),
            ([[2.0, 1.0], [0.0, 3.0]], [[[1.0], [2.0]]]),
            ([[[2.0, 1.0], [0.0, 3.0]]], numpy.empty((1, 2, 0))),
        ],
    )
    def test_solve_triangular(self, a_data, b_data, device):
        a = dpnp.array(a_data, device=device)
        b = dpnp.array(b_data, device=device)

        result = dpnp.scipy.linalg.solve_triangular(a, b)

        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, b.sycl_queue)

    @pytest.mark.parametrize("a_shape", [(2, 2), (1, 2, 2)])
    def test_solve_triangular_diff_queue(self, a_shape, device):
        a = dpnp.full(a_shape, 2.0, device=device)
        b = dpnp.ones(2, sycl_queue=dpctl.SyclQueue(device.sycl_device))

        with assert_raises((ValueError, ExecutionPlacementError)):
            dpnp.scipy.linalg.solve_triangular(a, b)

    @pytest.mark.parametrize("n", [-1, 0, 1, 2, 3])
    def test_matrix_power(self, n, device):
        x = dpnp.array([[1.0, 2.0], [3.0, 5.0]], device=device)
        result = dpnp.linalg.matrix_power(x, n)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize(
        "data, tol",
        [([1, 2], None), ([[1, 2], [3, 4]], None), ([[1, 2], [3, 4]], 1e-06)],
        ids=["1-D array", "2-D array no tol", "2_d array with tol"],
    )
    def test_matrix_rank(self, data, tol, device):
        x = dpnp.array(data, device=device)
        result = dpnp.linalg.matrix_rank(x, tol=tol)
        assert_sycl_queue_equal(result.sycl_queue, x.sycl_queue)

    def test_multi_dot(self, device):
        array_list = []
        for num_array in [3, 5]:  # number of arrays in multi_dot
            for _ in range(num_array):  # create arrays one by one
                a = dpnp.random.rand(10, 10, device=device)
                array_list.append(a)

            result = dpnp.linalg.multi_dot(array_list)
            _, exec_q = get_usm_allocations(array_list)
            assert_sycl_queue_equal(result.sycl_queue, exec_q)

    def test_multi_dot_out(self, device):
        array_list = []
        for num_array in [3, 5]:  # number of arrays in multi_dot
            for _ in range(num_array):  # create arrays one by one
                a = dpnp.random.rand(10, 10, device=device)
                array_list.append(a)

            dp_out = dpnp.empty((10, 10), device=device)
            result = dpnp.linalg.multi_dot(array_list, out=dp_out)
            assert result is dp_out
            _, exec_q = get_usm_allocations(array_list)
            assert_sycl_queue_equal(result.sycl_queue, exec_q)

    @pytest.mark.parametrize(
        "ord", [None, -dpnp.inf, -2, -1, 1, 2, 3, dpnp.inf, "fro", "nuc"]
    )
    @pytest.mark.parametrize(
        "axis",
        [-1, 0, 1, (0, 1), (-2, -1), None],
        ids=["-1", "0", "1", "(0, 1)", "(-2, -1)", "None"],
    )
    def test_norm(self, device, ord, axis):
        ia = dpnp.arange(120, device=device).reshape(2, 3, 4, 5)
        if (axis in [-1, 0, 1] and ord in ["nuc", "fro"]) or (
            isinstance(axis, tuple) and ord == 3
        ):
            pytest.skip("Invalid norm order for vectors.")
        elif axis is None and ord is not None:
            pytest.skip("Improper number of dimensions to norm")
        else:
            result = dpnp.linalg.norm(ia, ord=ord, axis=axis)
            assert_sycl_queue_equal(result.sycl_queue, ia.sycl_queue)

    @pytest.mark.parametrize(
        "shape, hermitian, rcond_as_array",
        [
            ((4, 4), False, False),
            ((4, 4), False, True),
            ((2, 0), False, False),
            ((4, 4), True, False),
            ((4, 4), True, True),
            ((2, 2, 3), False, False),
            ((2, 2, 3), False, True),
            ((0, 2, 3), False, False),
            ((1, 0, 3), False, False),
        ],
        ids=[
            "(4, 4)",
            "(4, 4), rcond_as_array",
            "(2, 0)",
            "(2, 2), hermitian)",
            "(2, 2), hermitian, rcond_as_array)",
            "(2, 2, 3)",
            "(2, 2, 3), rcond_as_array",
            "(0, 2, 3)",
            "(1, 0, 3)",
        ],
    )
    def test_pinv(self, shape, hermitian, rcond_as_array, device):
        dtype = dpnp.default_float_type(device)
        a = generate_random_numpy_array(shape, dtype, hermitian=hermitian)
        ia = dpnp.array(a, device=device)

        if rcond_as_array:
            rcond_dp = dpnp.array(1e-15, device=device)
            result = dpnp.linalg.pinv(ia, rcond=rcond_dp, hermitian=hermitian)
        else:
            # rcond == 1e-15 by default
            result = dpnp.linalg.pinv(ia, hermitian=hermitian)

        assert_sycl_queue_equal(result.sycl_queue, ia.sycl_queue)

    @pytest.mark.parametrize(
        "shape",
        [(4, 4), (2, 0), (2, 2, 3), (0, 2, 3), (1, 0, 3)],
        ids=["(4, 4)", "(2, 0)", "(2, 2, 3)", "(0, 2, 3)", "(1, 0, 3)"],
    )
    @pytest.mark.parametrize("mode", ["r", "raw", "complete", "reduced"])
    def test_qr(self, shape, mode, device):
        dtype = dpnp.default_float_type(device)
        count_elems = numpy.prod(shape)
        a = dpnp.arange(count_elems, dtype=dtype, device=device).reshape(shape)

        expected_queue = a.sycl_queue

        if mode == "r":
            dp_r = dpnp.linalg.qr(a, mode=mode)
            dp_r_queue = dp_r.sycl_queue
            assert_sycl_queue_equal(dp_r_queue, expected_queue)
        else:
            dp_q, dp_r = dpnp.linalg.qr(a, mode=mode)
            assert_sycl_queue_equal(dp_q.sycl_queue, expected_queue)
            assert_sycl_queue_equal(dp_r.sycl_queue, expected_queue)

    @pytest.mark.parametrize(
        "shape, is_empty",
        [
            ((2, 2), False),
            ((3, 2, 2), False),
            ((0, 0), True),
            ((0, 2, 2), True),
        ],
        ids=["(2, 2)", "(3, 2, 2)", "(0, 0)", "(0, 2, 2)"],
    )
    def test_slogdet(self, shape, is_empty, device):
        if is_empty:
            x = dpnp.empty(shape, device=device)
        else:
            dtype = dpnp.default_float_type(device)
            count_elem = numpy.prod(shape)
            x = dpnp.arange(
                1, count_elem + 1, dtype=dtype, device=device
            ).reshape(shape)

        sign_result, logdet_result = dpnp.linalg.slogdet(x)

        assert_sycl_queue_equal(sign_result.sycl_queue, x.sycl_queue)
        assert_sycl_queue_equal(logdet_result.sycl_queue, x.sycl_queue)

    @pytest.mark.parametrize(
        "matrix, rhs",
        [
            ([[1, 2], [3, 5]], numpy.empty((2, 0))),
            ([[1, 2], [3, 5]], [1, 2]),
            (
                [
                    [[1, 1], [0, 2]],
                    [[3, -1], [1, 2]],
                ],
                [
                    [[6, -4], [9, -6]],
                    [[15, 1], [15, 1]],
                ],
            ),
        ],
        ids=["2D_Matrix_Empty_RHS", "2D_Matrix_1D_RHS", "3D_Matrix_and_3D_RHS"],
    )
    def test_solve(self, matrix, rhs, device):
        a = dpnp.array(matrix, device=device)
        b = dpnp.array(rhs, device=device)
        result = dpnp.linalg.solve(a, b)

        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)
        assert_sycl_queue_equal(result.sycl_queue, b.sycl_queue)

    @pytest.mark.parametrize("full_matrices", [True, False])
    @pytest.mark.parametrize("compute_uv", [True, False])
    @pytest.mark.parametrize(
        "shape",
        [
            (1, 4),
            (3, 2),
            (4, 4),
            (2, 0),
            (0, 2),
            (2, 2, 3),
            (3, 3, 0),
            (0, 2, 3),
            (1, 0, 3),
        ],
        ids=[
            "(1, 4)",
            "(3, 2)",
            "(4, 4)",
            "(2, 0)",
            "(0, 2)",
            "(2, 2, 3)",
            "(3, 3, 0)",
            "(0, 2, 3)",
            "(1, 0, 3)",
        ],
    )
    def test_svd(self, shape, full_matrices, compute_uv, device):
        dtype = dpnp.default_float_type(device)
        count_elems = numpy.prod(shape)
        x = dpnp.arange(count_elems, dtype=dtype, device=device).reshape(shape)

        expected_queue = x.sycl_queue
        if compute_uv:
            dpnp_u, dpnp_s, dpnp_vt = dpnp.linalg.svd(
                x, full_matrices=full_matrices, compute_uv=compute_uv
            )

            assert_sycl_queue_equal(dpnp_u.sycl_queue, expected_queue)
            assert_sycl_queue_equal(dpnp_vt.sycl_queue, expected_queue)
            assert_sycl_queue_equal(dpnp_s.sycl_queue, expected_queue)

        else:
            dpnp_s = dpnp.linalg.svd(
                x, full_matrices=full_matrices, compute_uv=compute_uv
            )
            assert_sycl_queue_equal(dpnp_s.sycl_queue, expected_queue)

    def test_tensorinv(self, device):
        a = dpnp.eye(12, device=device).reshape(12, 4, 3)
        result = dpnp.linalg.tensorinv(a, ind=1)
        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)

    def test_tensorsolve(self, device):
        a = dpnp.random.randn(3, 2, 6, device=device)
        b = dpnp.ones(a.shape[:2], device=device)
        result = dpnp.linalg.tensorsolve(a, b)
        assert_sycl_queue_equal(result.sycl_queue, a.sycl_queue)
