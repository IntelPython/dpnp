# *****************************************************************************
# Copyright (c) 2026, Intel Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# - Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# - Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# - Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
# THE POSSIBILITY OF SUCH DAMAGE.
# *****************************************************************************

"""
The device random number generation API modeled on
:class:`numpy.random.Generator`.

Every distribution is sampled on the device by a port of NumPy's algorithm,
driven by a oneMKL or oneMath device engine. The values differ from NumPy's.

"""

# pylint: disable=no-name-in-module
# pylint: disable=protected-access
# pylint: disable=too-many-lines

import itertools
import math
import operator
import warnings

import numpy

import dpnp
import dpnp.libtensor._rng_impl as ri
import dpnp.libtensor._tensor_impl as ti
import dpnp.tensor as dpt
from dpnp.exceptions import ExecutionPlacementError
from dpnp.tensor import validate_usm_type
from dpnp.tensor._numpy_helper import normalize_axis_index

from ._bit_generator import BitGenerator, Philox4x3210, _normalize_size

__all__ = ["Generator", "default_rng"]

_float_types = (numpy.dtype(numpy.float32), numpy.dtype(numpy.float64))
_integer_types = tuple(
    numpy.dtype(t)
    for t in (
        numpy.bool_,
        numpy.int8,
        numpy.uint8,
        numpy.int16,
        numpy.uint16,
        numpy.int32,
        numpy.uint32,
        numpy.int64,
        numpy.uint64,
    )
)
_int64 = numpy.dtype(numpy.int64)
_INT64_MAX = int(numpy.iinfo(numpy.int64).max)

# The parameter constraints of NumPy's distributions, see
# numpy/random/_common.pyx
_CONS_NONE = 0
_CONS_NON_NEGATIVE = 1
_CONS_POSITIVE = 2
_CONS_POSITIVE_NOT_NAN = 3
_CONS_BOUNDED_0_1 = 4
_CONS_BOUNDED_GT_0_1 = 5
_CONS_BOUNDED_LT_0_1 = 6
_CONS_GT_1 = 7
_CONS_POISSON = 8
_CONS_GTE_1 = 9

_POISSON_LAM_MAX = _INT64_MAX - numpy.sqrt(_INT64_MAX) * 10
_HYPERGEOM_MAX = 10**9

# bounds keeping valid host parameters valid once rounded to float32; the
# smallest normal also survives a device flushing subnormals to zero
_F32_GT_0 = (numpy.finfo(numpy.float32).tiny, None)
_F32_GT_1 = (numpy.nextafter(numpy.float32(1), numpy.float32(2)), None)
_F32_LT_1 = (None, numpy.nextafter(numpy.float32(1), numpy.float32(0)))
_F32_LT_2_63 = (None, numpy.nextafter(numpy.float32(2**63), numpy.float32(0)))

# The draws of a small sample without replacement before it permutes
_CHOICE_DRAWS = 8

# the messages of Generator.choice
_CHOICE_MSGS = {
    "a_type": "a must be a sequence or an integer, not {}",
    "a_int": "a must be a positive integer unless no samples are taken",
    "a_1d": None,
    "a_empty": "a cannot be empty unless no samples are taken",
    "p_1d": "p must be 1-dimensional",
    "p_size": "a and p must have same size",
    "p_nan": "Probabilities contain NaN",
    "p_neg": "Probabilities are not non-negative",
    "p_sum": (
        "Probabilities do not sum to 1. See Notes section of docstring for "
        "more information."
    ),
    "too_large": (
        "Cannot take a larger sample than population when replace is False"
    ),
}


# Python scalars, the most common parameters, skip the NumPy checks
_PY_SCALARS = (float, int, bool)

_FLOAT32_TINY = float(numpy.finfo(numpy.float32).tiny)


def _is_array(x):
    if type(x) in _PY_SCALARS:
        return False
    return dpnp.is_supported_array_type(x) or numpy.ndim(x) > 0


def _permutation_random_bits(n):
    """
    The random bits above the index in the sort key of an element of a
    random permutation of `n` elements, as in PyTorch's randperm: as many as
    keep all of them distinct with probability 0.9.

    """

    nd = float(n)
    return min(
        64, math.ceil(math.log2(nd - (6 * nd * nd + 1) / (12 * math.log(0.9))))
    )


def _repeats_along_samples(param_shape, shape):
    """
    Whether a parameter of `param_shape` broadcasts to `shape` along the
    leading dimensions only, so that the kernel can read its values
    cyclically instead of from a copy of the size of the result.

    """

    trailing = tuple(itertools.dropwhile(lambda d: d == 1, param_shape))
    return not trailing or tuple(shape[-len(trailing) :]) == trailing


def _is_scalar_path(*params):
    """
    Whether NumPy takes the path of scalar parameters, whose error messages
    differ slightly from the ones of array parameters.

    """
    return all(type(p) in _PY_SCALARS or numpy.ndim(p) == 0 for p in params)


def _check_real(value):
    """
    Raise TypeError, as NumPy does on the path of scalar parameters, unless
    the host scalar `value` converts to a Python float.

    """

    t = type(value)
    if not (hasattr(t, "__float__") or hasattr(t, "__index__")):
        raise TypeError(f"must be real number, not {t.__name__}")


def _check_host_cast(value):
    """
    Raise TypeError, as NumPy does, when the host array `value` does not
    cast safely to float64, such as a complex or an object array.

    """

    if isinstance(value, numpy.ndarray) and not numpy.can_cast(
        value.dtype, numpy.float64, "safe"
    ):
        what = "scalar" if value.ndim == 0 else "array data"
        raise TypeError(
            f"Cannot cast {what} from {value.dtype!r} to "
            "dtype('float64') according to the rule 'safe'"
        )


def _check_device_cast(value, dtype):
    """
    Raise TypeError unless the device array `value` casts to `dtype` by the
    ``"same_kind"`` rule, which lets a float64 array feed a float32 draw.

    An integer or boolean parameter only rejects a complex array, as it takes
    floating-point arrays converted as by :meth:`dpnp.ndarray.astype`.

    """

    if dtype.kind == "f":
        castable = dpnp.can_cast(value.dtype, dtype, "same_kind")
    else:
        castable = value.dtype.kind != "c"
    if not castable:
        raise TypeError(
            f"Cannot cast array data from {value.dtype!r} to {dtype!r} "
            "according to the rule 'same_kind'"
        )


def _as_host_float(value):
    if type(value) in _PY_SCALARS:
        return numpy.float64(value)
    _check_host_cast(value)
    return numpy.asarray(value, dtype=numpy.float64)


def _host_or_nan(value, fn):
    """
    `fn` of the host parameter `value`, computed in float64, which a kernel
    takes instead of computing it in its own precision, or NaN for a
    parameter on the device, from which the kernel computes it.

    """

    if dpnp.is_supported_array_type(value):
        return numpy.nan
    with numpy.errstate(divide="ignore", invalid="ignore"):
        res = fn(_as_host_float(value))
    return res if res.ndim else float(res)


def _check_not_complex(value):
    """Raise NumPy's TypeError for the complex device array `value`."""

    if dpnp.issubdtype(value.dtype, dpnp.complexfloating):
        # the error of NumPy, which casts every parameter to float64
        raise TypeError(
            f"Cannot cast array data from {value.dtype!r} to "
            f"{numpy.dtype(numpy.float64)!r} according to the rule 'safe'"
        )


def _on_device(value):
    """
    `value` for a check on the device, as a floating-point array unless it
    already is one.

    """

    value = dpnp.asarray(value)
    _check_not_complex(value)
    if dpnp.issubdtype(value.dtype, dpnp.floating):
        return value
    return value.astype(dpnp.default_float_type(sycl_queue=value.sycl_queue))


def _check_arrays(params, device, dtype=None):
    """
    `params` as arrays to check, with the module to check them by, which is
    ``None`` when some are on the device and `device` is false. The host
    parameters are returned then, and ``None`` for those on the device.

    Host parameters are converted to `dtype`, and moved to the device when
    others are on the device.

    """

    queues = [p.sycl_queue for p in params if dpnp.is_supported_array_type(p)]
    for p in params:
        if not dpnp.is_supported_array_type(p):
            _check_host_cast(p)
    host = [
        None if dpnp.is_supported_array_type(p) else numpy.asarray(p, dtype)
        for p in params
    ]
    if not queues:
        return numpy, host
    if not device:
        return None, host

    def _to_device(p, h):
        if h is None:
            if dtype is not None and numpy.dtype(dtype).kind == "f":
                # NumPy converts to float before its checks
                return _on_device(p)
            return dpnp.asarray(p)
        if (
            h.dtype == numpy.float64
            and not queues[0].sycl_device.has_aspect_fp64
        ):
            h = h.astype(numpy.float32)
        return dpnp.asarray(h, sycl_queue=queues[0])

    return dpnp, [_to_device(p, h) for p, h in zip(params, host)]


def _both_given(x, y):
    return x is not None and y is not None


def _raise_to_float32_tiny(value, tiny=_FLOAT32_TINY):
    """
    Raise a positive host parameter below `tiny`, the smallest normal
    ``float32`` value by default, to it, as one that is 0 in ``float32``
    would be invalid.

    """

    if type(value) in _PY_SCALARS:
        value = float(value)
        return tiny if 0 < value < tiny else value
    if dpnp.is_supported_array_type(value):
        return value
    val = _as_host_float(value)
    val = numpy.where((val > 0) & (val < tiny), tiny, val)
    return val if val.ndim else float(val)


def _uniform_range(low, high, dtype, overflow_msg, device=False):
    """
    ``high - low``, raising OverflowError with `overflow_msg` unless it is
    finite in float64, as NumPy does, and in `dtype`, the sampling type.

    When either param is on the device, the range is checked there if
    `device` is true, and otherwise ``None`` is returned, after checking
    that the other param is finite.

    """

    if device and any(dpnp.is_supported_array_type(p) for p in (low, high)):
        _, (flow, fhigh) = _check_arrays((low, high), True, numpy.float64)
        # NumPy subtracts in float64, also for float32 or integer bounds
        ft = dpnp.default_float_type(sycl_queue=flow.sycl_queue)
        flow = flow.astype(ft, copy=False)
        fhigh = fhigh.astype(ft, copy=False)
        rng = dpnp.subtract(fhigh, flow)
        rng_dtype = dpnp.subtract(fhigh.astype(dtype), flow.astype(dtype))
        if not (dpnp.isfinite(rng).all() and dpnp.isfinite(rng_dtype).all()):
            raise OverflowError(overflow_msg)
        return rng

    host = [p for p in (low, high) if not dpnp.is_supported_array_type(p)]
    values = [_as_host_float(p) for p in host]
    if _is_scalar_path(low, high):
        for p in host:
            _check_real(p)

    with numpy.errstate(over="ignore", invalid="ignore"):
        if len(host) < 2:
            # the range is unknown, but a host bound that is not finite in
            # `dtype` makes it overflow
            if not all(numpy.isfinite(v.astype(dtype)).all() for v in values):
                raise OverflowError(overflow_msg)
            return None

        flow, fhigh = values
        rng = numpy.subtract(fhigh, flow)
        # the kernel subtracts in `dtype`
        rng_dtype = numpy.subtract(fhigh.astype(dtype), flow.astype(dtype))
    if not (numpy.isfinite(rng).all() and numpy.isfinite(rng_dtype).all()):
        raise OverflowError(overflow_msg)
    return rng


def _usm_type_of(*values):
    """The coerced USM type of the arrays in `values`, or ``"device"``."""

    usm_types = [x.usm_type for x in values if dpnp.is_supported_array_type(x)]
    return dpt.get_coerced_usm_type(usm_types) if usm_types else "device"


# pylint: disable=too-many-branches
def _check_constraint(value, name, cons, scalar, device=False):
    """
    Raise ValueError, as NumPy does, when the parameter `value` violates the
    constraint `cons`.

    Parameters on the device are checked only with `device`, as the check
    waits for the device. `scalar` selects the messages of NumPy's scalar
    path.

    """

    if dpnp.is_supported_array_type(value):
        if not device:
            return
        if cons == _CONS_NONE:
            # a device parameter without a constraint needs no conversion
            _check_not_complex(value)
            return
        xp = dpnp
        val = _on_device(value)
    else:
        xp = numpy
        val = _as_host_float(value)
        if scalar:
            _check_real(value)
    if cons == _CONS_NONE:
        return

    nan_msg = "is NaN" if scalar else "contains NaNs"
    if cons == _CONS_NON_NEGATIVE:
        if xp.any(~xp.isnan(val) & xp.signbit(val)):
            raise ValueError(f"{name} < 0")
    elif cons in (_CONS_POSITIVE, _CONS_POSITIVE_NOT_NAN):
        if cons == _CONS_POSITIVE_NOT_NAN and xp.any(xp.isnan(val)):
            raise ValueError(f"{name} must not be NaN")
        if xp.any(val <= 0):
            raise ValueError(f"{name} <= 0")
    elif cons == _CONS_BOUNDED_0_1:
        if not xp.all((val >= 0) & (val <= 1)):
            raise ValueError(f"{name} < 0, {name} > 1 or {name} {nan_msg}")
    elif cons == _CONS_BOUNDED_GT_0_1:
        if not xp.all((val > 0) & (val <= 1)):
            raise ValueError(f"{name} <= 0, {name} > 1 or {name} contains NaNs")
    elif cons == _CONS_BOUNDED_LT_0_1:
        if not xp.all((val >= 0) & (val < 1)):
            raise ValueError(f"{name} < 0, {name} >= 1 or {name} {nan_msg}")
    elif cons == _CONS_GT_1:
        if not xp.all(val > 1):
            raise ValueError(f"{name} <= 1 or {name} {nan_msg}")
    elif cons == _CONS_GTE_1:
        if not xp.all(val >= 1):
            raise ValueError(f"{name} < 1 or {name} {nan_msg}")
    elif cons == _CONS_POISSON:
        # the array path checks the upper bound first, so NaN fails it
        if scalar:
            if not val >= 0:
                raise ValueError(f"{name} < 0 or {name} is NaN")
            if val > _POISSON_LAM_MAX:
                raise ValueError(f"{name} value too large")
        else:
            lam_max = _POISSON_LAM_MAX
            if xp is dpnp and val.dtype == dpnp.float32:
                # the bound rounds up to 2**63 in float32 without fp64
                lam_max = _F32_LT_2_63[1]
            if not xp.all(val <= lam_max):
                raise ValueError(f"{name} value too large")
            if not xp.all(val >= 0):
                raise ValueError(f"{name} < 0 or {name} contains NaNs")


def _host_float32(value, bounds):
    """
    Round a host parameter to ``float32`` and clip it to `bounds`, which
    rounding a valid parameter to the nearest ``float32`` may cross.

    """

    if dpnp.is_supported_array_type(value):
        return value
    with numpy.errstate(over="ignore"):
        value = numpy.asarray(value, dtype=numpy.float64).astype(numpy.float32)
    value = numpy.clip(value, *bounds)
    return value if value.ndim else float(value)


def _as_int64(x):
    """
    Truncate an integer parameter to int64, as NumPy does, which raises
    TypeError for a NumPy array that does not cast safely to int64.

    """

    if dpnp.is_supported_array_type(x):
        _check_device_cast(x, _int64)
        return dpnp.asarray(x).astype(_int64, copy=False)
    if isinstance(x, numpy.ndarray):
        if not numpy.can_cast(x.dtype, _int64, "safe"):
            what = "scalar" if x.ndim == 0 else "array data"
            raise TypeError(
                f"Cannot cast {what} from {x.dtype!r} to {_int64!r} "
                "according to the rule 'safe'"
            )
        return x.astype(_int64) if x.ndim else int(x)
    if numpy.ndim(x) > 0:
        return numpy.asarray(x, dtype=_int64)
    x = int(x)
    # raises NumPy's OverflowError outside of int64
    numpy.asarray(x, dtype=_int64)
    return x


# pylint: disable=too-many-public-methods
class Generator:
    """
    A container for the bit generator and the distribution samplers.

    The counterpart of :class:`numpy.random.Generator`, drawing all samples on
    the SYCL queue of its bit generator. Use :func:`dpnp.random.default_rng`
    to create one.

    For full documentation refer to :obj:`numpy.random.Generator`.

    Parameters
    ----------
    bit_generator : BitGenerator
        The bit generator, such as :class:`dpnp.random.Philox4x3210` or
        :class:`dpnp.random.PCG64DXSM`.

    Limitations
    -----------
    Every method returns a :class:`dpnp.ndarray`, zero-dimensional when
    `size` is ``None`` and the parameters are scalars, rather than a Python
    scalar. The methods take a `usm_type` keyword, and the floating-point
    ones a `dtype` keyword, as in CuPy, whose default is the default
    floating-point type of the device. With ``usm_type=None``, the output
    takes the USM type of the array parameters, or ``"device"`` when there
    are none.

    Pickling and deep copying are not supported, and only
    :class:`dpnp.random.PCG64DXSM` has the ``advance`` and ``jumped``
    methods of NumPy's bit generators.

    Parameters on the host (scalars, lists and NumPy arrays) are checked as
    in NumPy. Parameters on the device are not, since that would wait for
    the device. Invalid ones give undefined values, such as NaN or the
    smallest ``int64``, but never make the kernels loop without end or
    access memory out of bounds.

    The discrete distributions return ``int64`` values, and compute in
    double precision on devices supporting it, and in single precision
    otherwise. On the latter, the samples for very large parameters, such
    as a Poisson `lam` beyond about ``1e7``, are less accurate than NumPy's.

    Parameters given as lists or NumPy arrays are copied to the device
    first, which waits for the work already submitted to the queue.
    Scalars and parameters on the device don't wait.

    In single precision, the parameters are rounded to ``float32``, so one
    above its range is inf, and one below its smallest normal value can be
    0. The samples can then be NaN, inf or 0 where NumPy's are finite. The
    positive host parameters of ``beta``, ``f``, ``noncentral_f`` and
    ``wald`` are raised to the smallest normal value instead, and the `df`
    of ``standard_t`` to twice it.

    """

    # Whether parameters on the device are checked, waiting for the device
    _check_device = False

    def __init__(self, bit_generator):
        if not isinstance(bit_generator, BitGenerator):
            raise TypeError(
                "bit_generator must be an instance of dpnp.random.BitGenerator"
            )
        self._bit_generator = bit_generator

    def __repr__(self):
        return self.__str__() + f" at 0x{id(self):X}"

    def __str__(self):
        return f"{self.__class__.__name__}({self._bit_generator})"

    @property
    def bit_generator(self):
        """
        The bit generator used by the generator.

        Unlike NumPy, and as in CuPy, it can be replaced.

        """
        return self._bit_generator

    @bit_generator.setter
    def bit_generator(self, value):
        if not isinstance(value, BitGenerator):
            raise TypeError(
                "bit_generator must be an instance of dpnp.random.BitGenerator"
            )
        self._bit_generator = value

    @property
    def sycl_queue(self):
        """The SYCL queue samples are drawn on."""
        return self._bit_generator.sycl_queue

    @property
    def sycl_device(self):
        """The SYCL device samples are drawn on."""
        return self._bit_generator.sycl_device

    def _check_queues(self, *values):
        """
        Raise ExecutionPlacementError unless every array of `values` is on
        the queue of the generator.

        """

        queues = [
            x.sycl_queue for x in values if dpnp.is_supported_array_type(x)
        ]
        if (
            queues
            and dpt.get_execution_queue([self.sycl_queue] + queues) is None
        ):
            raise ExecutionPlacementError(
                "Input arrays and the generator have incompatible allocation "
                "queues"
            )

    def spawn(self, n_children):
        """
        Create new independent child generators on the same SYCL queue.

        For full documentation refer to :obj:`numpy.random.Generator.spawn`.

        Parameters
        ----------
        n_children : int
            The number of children to create.

        Returns
        -------
        out : list of Generator
            The child generators.

        Raises
        ------
        TypeError
            When the underlying seed sequence does not implement spawning,
            as when `key` is given to :class:`dpnp.random.Philox4x3210`.

        """
        return [type(self)(bg) for bg in self._bit_generator.spawn(n_children)]

    def _float_dtype(self, dtype, name):
        if dtype is None:
            return numpy.dtype(
                dpnp.default_float_type(sycl_queue=self.sycl_queue)
            )

        dtype = numpy.dtype(dtype)
        if dtype not in _float_types:
            raise TypeError(f"Unsupported dtype {dtype!r} for {name}")
        return dtype

    def _discrete_float_type(self):
        """The floating-point type the discrete distributions compute in."""

        if self.sycl_device.has_aspect_fp64:
            return numpy.dtype(numpy.float64)
        return numpy.dtype(numpy.float32)

    def _prepare_out(self, out, size, dtype, name, *, allow_f=False):
        """
        Resolve `size` and `dtype` against a user-supplied `out`.

        As in NumPy, `out` may be F-contiguous when `allow_f` is set, which
        the methods without array parameters do.

        """

        dpnp.check_supported_arrays_type(out)
        # as in NumPy, the default dtype applies even when `out` is given
        dtype = self._float_dtype(dtype, name)
        if out.dtype != dtype:
            raise TypeError(
                "Supplied output array has the wrong type. "
                f"Expected {dtype}, got {out.dtype}"
            )
        flags = out.flags
        if allow_f:
            if not (
                (flags.c_contiguous or flags.f_contiguous) and flags.writable
            ):
                raise ValueError(
                    "Supplied output array must be contiguous, writable, "
                    "aligned, and in machine byte-order."
                )
        elif not (flags.c_contiguous and flags.writable):
            raise ValueError(
                "Supplied output array must be C-contiguous, writable, "
                "aligned, and in machine byte-order."
            )
        if size is not None and _normalize_size(size) != out.shape:
            raise ValueError("size must match out.shape when used together")
        return out.shape, dtype

    def _sample(
        self,
        kernel,
        params,
        size,
        dtype,
        usm_type,
        *,
        out=None,
        kernel_params=None,
        param_types=None,
        **kwargs,
    ):
        """
        Draw samples by `kernel` of the extension into a new array, or into
        `out`.

        `params` are the user's distribution parameters, which set the output
        shape along with `size`. `kernel_params` are the parameters passed to
        the kernel, `params` by default, and `param_types` their data types,
        `dtype` by default. A kernel parameter that is an array is passed as
        it is when it broadcasts along the leading dimensions of the output
        only, which makes its size divide the size of the output, and
        broadcast to the output shape otherwise. `kwargs` are passed to the
        kernel.

        With ``usm_type=None``, the output and the temporaries take the USM
        type of the array parameters and `out`, or ``"device"``.

        """

        self._check_queues(*params, *(kernel_params or ()), out)
        queue = self.sycl_queue
        if usm_type is None:
            usm_type = _usm_type_of(*params, *(kernel_params or ()), out)

        array_params = [p for p in params if _is_array(p)]
        param_shape = (
            numpy.broadcast_shapes(*(numpy.shape(p) for p in array_params))
            if array_params
            else ()
        )
        shape = _normalize_size(size)
        if shape is None:
            shape = param_shape
        elif array_params:
            try:
                compatible = numpy.broadcast_shapes(shape, param_shape) == shape
            except ValueError:
                compatible = False
            if not compatible:
                raise ValueError(
                    f"Output size {shape} is not compatible with broadcast "
                    f"dimensions of inputs {param_shape}."
                )

        if kernel_params is None:
            kernel_params = params
        if param_types is None:
            param_types = (dtype,) * len(kernel_params)

        def _to_kernel_param(p, dt):
            if _is_array(p):
                if dpnp.is_supported_array_type(p):
                    _check_device_cast(p, dt)
                else:
                    _check_host_cast(p)
                    # NumPy converts None to NaN, dpnp.asarray does not
                    p = numpy.asarray(p, dtype=dt)
                p = dpnp.asarray(
                    p, dtype=dt, usm_type=usm_type, sycl_queue=queue
                )
                if _repeats_along_samples(p.shape, shape):
                    p = dpnp.ascontiguousarray(p)
                else:
                    p = dpnp.ascontiguousarray(dpnp.broadcast_to(p, shape))
                if out is not None:
                    usm_p, usm_out = map(dpnp.get_usm_ndarray, (p, out))
                    # the kernel reads element i % p.size of `p` before
                    # writing element i of `out`, so only an exact alias is
                    # safe
                    if ti._array_overlap(
                        usm_p, usm_out
                    ) and not ti._same_logical_tensors(usm_p, usm_out):
                        p = dpnp.copy(p)
                return p
            if dt.kind == "f":
                # as in NumPy, None is NaN along with array parameters
                return float(_as_host_float(p))
            if dt.kind == "b":
                return bool(p)
            return int(p)

        kernel_params = tuple(
            _to_kernel_param(p, dt) for p, dt in zip(kernel_params, param_types)
        )

        if out is None:
            out = dpnp.empty(
                shape, dtype=dtype, usm_type=usm_type, sycl_queue=queue
            )
            target = out
        elif out.flags.c_contiguous:
            target = out
        else:
            # an F-contiguous `out` of a method without array parameters is
            # filled in memory order, through its C-contiguous transpose
            usm_out = dpnp.get_usm_ndarray(out)
            target = dpt.permute_dims(usm_out, tuple(range(out.ndim))[::-1])
        self._bit_generator._fill(kernel, kernel_params, target, **kwargs)
        return out

    def _float_sample(
        self,
        kernel,
        params,
        size,
        dtype,
        usm_type,
        name,
        *,
        out=None,
        kernel_params=None,
    ):
        validate_usm_type(usm_type, allow_none=True)
        if out is not None:
            size, dtype = self._prepare_out(
                out, size, dtype, name, allow_f=not params
            )
        else:
            dtype = self._float_dtype(dtype, name)
        return self._sample(
            kernel,
            params,
            size,
            dtype,
            usm_type,
            out=out,
            kernel_params=kernel_params,
        )

    def _cont(
        self,
        kernel,
        name,
        size,
        dtype,
        usm_type,
        *params,
        out=None,
        kernel_params=None,
    ):
        """
        Draw samples of a continuous distribution after checking `params`,
        triples of the value, the name and the constraint of a parameter.
        `kernel_params` replace the values passed to the kernel.

        """

        values = tuple(p[0] for p in params)
        self._check_queues(*values, out)
        scalar = _is_scalar_path(*values)
        for value, pname, cons in params:
            _check_constraint(
                value, pname, cons, scalar, device=self._check_device
            )
        return self._float_sample(
            kernel,
            values,
            size,
            dtype,
            usm_type,
            name,
            out=out,
            kernel_params=kernel_params,
        )

    def _discrete_sample(
        self,
        kernel,
        params,
        size,
        usm_type,
        *,
        kernel_params=None,
        param_types=None,
        f32_bounds=None,
    ):
        """
        Draw ``int64`` samples of a discrete distribution.

        A ``None`` in `param_types` stands for the floating-point type the
        distribution computes in, which is also the default for every
        parameter. When that type is ``float32``, the host kernel parameters
        are clipped to the matching `f32_bounds`, unless they are ``None``.

        """

        validate_usm_type(usm_type, allow_none=True)
        ft = self._discrete_float_type()
        if kernel_params is None:
            kernel_params = params
        if f32_bounds is not None and ft == numpy.float32:
            kernel_params = tuple(
                p if b is None else _host_float32(p, b)
                for p, b in zip(kernel_params, f32_bounds)
            )
        if param_types is None:
            param_types = (None,) * len(kernel_params)
        param_types = tuple(ft if t is None else t for t in param_types)
        return self._sample(
            kernel,
            params,
            size,
            _int64,
            usm_type,
            kernel_params=kernel_params,
            param_types=param_types,
            double_precision=ft == numpy.float64,
        )

    def _permutation_index(self, n, usm_type=None, rows=None):
        """
        A random permutation of ``arange(n)``, as ``int64`` values allocated
        with `usm_type`, or with `rows`, an array of shape ``(rows, n)``
        holding an independent permutation in each row.

        Every element takes a sort key of random bits above its index, so
        that the keys of a row are distinct and one radix sort of their
        values orders a row. As in PyTorch's randperm, the random bits are
        as many as make equal ones unlikely, and the elements of a run of
        equal random bits are then shuffled, which makes every permutation
        equally likely.

        """

        n = max(n, 0)
        shape = (n,) if rows is None else (rows, n)
        if n <= 1 or math.prod(shape) == 0:
            return dpnp.zeros(
                shape,
                dtype=_int64,
                usm_type="device" if usm_type is None else usm_type,
                sycl_queue=self.sycl_queue,
            )
        usm_type = "device" if usm_type is None else usm_type
        idx_bits = (n - 1).bit_length()
        key_dt = (
            numpy.dtype(numpy.uint32)
            if idx_bits + _permutation_random_bits(n) <= 32
            else numpy.dtype(numpy.uint64)
        )
        if idx_bits >= key_dt.itemsize * 8:
            raise ValueError(f"cannot permute {n} elements")
        bg = self._bit_generator
        keys = dpnp.empty(
            shape, dtype=key_dt, usm_type=usm_type, sycl_queue=self.sycl_queue
        )
        bg._fill(ri._permutation_keys, ((1 << idx_bits) - 1, n), keys)
        # radix sort pays off only for long rows
        keys = dpnp.sort(
            keys, axis=-1, kind="radixsort" if n >= 2**16 else None
        )
        idx = dpnp.empty(
            shape, dtype=_int64, usm_type=usm_type, sycl_queue=self.sycl_queue
        )
        bg._fill(ri._permutation_from_keys, (keys, idx_bits, n), idx)
        return idx

    def random(self, size=None, dtype=None, out=None, *, usm_type=None):
        """
        Return random floats in the half-open interval [0.0, 1.0).

        For full documentation refer to :obj:`numpy.random.Generator.random`.

        Parameters
        ----------
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, a zero-dimensional array is returned.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        out : {None, dpnp.ndarray, usm_ndarray}, optional
            A C- or F-contiguous array to fill, of the data type `dtype` and
            on the SYCL queue of the generator. If `size` is given as well,
            it must be the shape of `out`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array. Ignored
            when `out` is given.

            Default: ``None``, which means ``"device"``.

        Returns
        -------
        out : dpnp.ndarray
            The samples, or `out` when it is given.

        Limitations
        -----------
        `dtype` defaults to the default floating-point type of the device, and
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.random((2, 3))
        >>> x.shape, bool(((0 <= x) & (x < 1)).all())
        ((2, 3), True)

        """
        return self._float_sample(
            ri._uniform,
            (),
            size,
            dtype,
            usm_type,
            "random",
            out=out,
            kernel_params=(0.0, 1.0),
        )

    def uniform(
        self, low=0.0, high=1.0, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from a uniform distribution over [low, high).

        For full documentation refer to :obj:`numpy.random.Generator.uniform`.

        Parameters
        ----------
        low : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The lower bound of the output interval.

            Default: ``0.0``.
        high : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The upper bound of the output interval. All values generated
            will be less than `high`, but the high limit may be included in
            the result due to floating-point rounding in
            ``low + (high - low) * u``, with `u` on [0, 1), and more often in
            float32. ``high - low`` must be non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `low`
            and `high`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. A `high - low`
        range that overflows `dtype` raises :class:`OverflowError`, as it
        does in float64.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.uniform(-1, 0, 1000)
        >>> bool(((-1 <= x) & (x < 0)).all())
        True

        """

        self._check_queues(low, high)
        scalar = _is_scalar_path(low, high)
        dtype = self._float_dtype(dtype, "uniform")
        rng = _uniform_range(
            low,
            high,
            dtype,
            (
                "high - low range exceeds valid bounds"
                if scalar
                else "Range exceeds valid bounds"
            ),
            self._check_device,
        )
        if rng is not None:
            _check_constraint(
                rng,
                "high - low",
                _CONS_NON_NEGATIVE,
                scalar,
                device=self._check_device,
            )
        return self._float_sample(
            ri._uniform, (low, high), size, dtype, usm_type, "uniform"
        )

    def standard_normal(
        self, size=None, dtype=None, out=None, *, usm_type=None
    ):
        """
        Draw samples from a standard normal distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.standard_normal`.

        Parameters
        ----------
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, a zero-dimensional array is returned.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        out : {None, dpnp.ndarray, usm_ndarray}, optional
            A C- or F-contiguous array to fill, of the data type `dtype` and
            on the SYCL queue of the generator. If `size` is given as well,
            it must be the shape of `out`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array. Ignored
            when `out` is given.

            Default: ``None``, which means ``"device"``.

        Returns
        -------
        out : dpnp.ndarray
            The samples, or `out` when it is given.

        Limitations
        -----------
        `dtype` defaults to the default floating-point type of the device, and
        `usm_type` is not in NumPy's signature. The Box-Muller transform is
        used rather than NumPy's ziggurat, so the magnitude of the samples is
        bounded: by about 6.8 in float32, and 8.6 in float64.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.standard_normal(10**6)
        >>> bool(abs(x.mean()) < 0.01), bool(abs(x.std() - 1) < 0.01)
        (True, True)

        """
        return self._float_sample(
            ri._normal,
            (),
            size,
            dtype,
            usm_type,
            "standard_normal",
            out=out,
            kernel_params=(0.0, 1.0),
        )

    def normal(
        self, loc=0.0, scale=1.0, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from a normal (Gaussian) distribution.

        For full documentation refer to :obj:`numpy.random.Generator.normal`.

        Parameters
        ----------
        loc : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The mean of the distribution.

            Default: ``0.0``.
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The standard deviation of the distribution, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `loc`
            and `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. The samples are
        drawn as in :meth:`standard_normal`.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.normal(np.array([0.0, 10.0]), 1.0, size=(10**5, 2))
        >>> m = x.mean(axis=0)
        >>> bool(abs(m[0]) < 0.05), bool(abs(m[1] - 10) < 0.05)
        (True, True)

        """
        return self._cont(
            ri._normal,
            "normal",
            size,
            dtype,
            usm_type,
            (loc, "loc", _CONS_NONE),
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def lognormal(
        self, mean=0.0, sigma=1.0, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from a log-normal distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.lognormal`.

        Parameters
        ----------
        mean : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The mean of the underlying normal distribution.

            Default: ``0.0``.
        sigma : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The standard deviation of the underlying normal distribution,
            non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `mean` and
            `sigma`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> y = np.log(rng.lognormal(0.0, 0.5, 10**5))
        >>> bool(abs(y.mean()) < 0.01), bool(abs(y.std() - 0.5) < 0.01)
        (True, True)

        """
        return self._cont(
            ri._lognormal,
            "lognormal",
            size,
            dtype,
            usm_type,
            (mean, "mean", _CONS_NONE),
            (sigma, "sigma", _CONS_NON_NEGATIVE),
        )

    def standard_cauchy(self, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a standard Cauchy distribution with mode = 0.

        For full documentation refer to
        :obj:`numpy.random.Generator.standard_cauchy`.

        Parameters
        ----------
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, a zero-dimensional array is returned.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means ``"device"``.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.standard_cauchy(10**5)
        >>> bool(abs(np.median(x)) < 0.05)
        True

        """
        return self._float_sample(
            ri._standard_cauchy, (), size, dtype, usm_type, "standard_cauchy"
        )

    def wald(self, mean, scale, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a Wald, or inverse Gaussian, distribution.

        For full documentation refer to :obj:`numpy.random.Generator.wald`.

        Parameters
        ----------
        mean : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The mean of the distribution, positive.
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The scale parameter of the distribution, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `mean` and
            `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. In single
        precision, positive `mean` and `scale` on the host below the smallest
        normal ``float32`` value are raised to it. Unlike NumPy, a `mean`
        close to the largest value of `dtype` gives inf only for samples
        above that value, where NumPy's intermediates overflow.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.wald(1.0, 2.0, 10**5)
        >>> bool((x > 0).all()), bool(abs(x.mean() - 1) < 0.02)
        (True, True)

        """
        kernel_params = None
        if self._float_dtype(dtype, "wald") == numpy.float32:
            kernel_params = (
                _raise_to_float32_tiny(mean),
                _raise_to_float32_tiny(scale),
            )
        return self._cont(
            ri._wald,
            "wald",
            size,
            dtype,
            usm_type,
            (mean, "mean", _CONS_POSITIVE),
            (scale, "scale", _CONS_POSITIVE),
            kernel_params=kernel_params,
        )

    def standard_exponential(
        self,
        size=None,
        dtype=None,
        method="zig",  # pylint: disable=unused-argument
        out=None,
        *,
        usm_type=None,
    ):
        """
        Draw samples from the standard exponential distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.standard_exponential`.

        Parameters
        ----------
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, a zero-dimensional array is returned.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        method : {"zig", "inv"}, optional
            The sampling method. Both draw by inversion, see Limitations.

            Default: ``"zig"``.
        out : {None, dpnp.ndarray, usm_ndarray}, optional
            A C- or F-contiguous array to fill, of the data type `dtype` and on
            the SYCL queue of the generator. If `size` is given as well, it
            must be the shape of `out`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array. Ignored when
            `out` is given.

            Default: ``None``, which means ``"device"``.

        Returns
        -------
        out : dpnp.ndarray
            The samples, or `out` when it is given.

        Limitations
        -----------
        `dtype` defaults to the default floating-point type of the device, and
        `usm_type` is not in NumPy's signature. Both methods use inversion;
        ``"zig"`` is accepted for compatibility.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.standard_exponential(10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 1) < 0.02)
        (True, True)

        """
        return self._float_sample(
            ri._exponential,
            (),
            size,
            dtype,
            usm_type,
            "standard_exponential",
            out=out,
            kernel_params=(1.0,),
        )

    def exponential(self, scale=1.0, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from an exponential distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.exponential`.

        Parameters
        ----------
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The scale parameter of the distribution, the inverse of the rate,
            non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.exponential(2.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 2) < 0.04)
        (True, True)

        """
        return self._cont(
            ri._exponential,
            "exponential",
            size,
            dtype,
            usm_type,
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def pareto(self, a, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a Pareto II (AKA Lomax) distribution with the
        specified shape.

        For full documentation refer to :obj:`numpy.random.Generator.pareto`.

        Parameters
        ----------
        a : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The shape of the distribution, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `a`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.pareto(3.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs((x > 1).mean() - 0.125) < 0.01)
        (True, True)

        """
        return self._cont(
            ri._pareto,
            "pareto",
            size,
            dtype,
            usm_type,
            (a, "a", _CONS_POSITIVE),
        )

    def weibull(self, a, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a Weibull distribution.

        For full documentation refer to :obj:`numpy.random.Generator.weibull`.

        Parameters
        ----------
        a : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The shape of the distribution, non-negative.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `a`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.weibull(2.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs((x**2).mean() - 1) < 0.02)
        (True, True)

        """
        return self._cont(
            ri._weibull,
            "weibull",
            size,
            dtype,
            usm_type,
            (a, "a", _CONS_NON_NEGATIVE),
        )

    def power(self, a, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples in [0, 1] from a power distribution with positive
        exponent ``a - 1``.

        For full documentation refer to :obj:`numpy.random.Generator.power`.

        Parameters
        ----------
        a : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The parameter of the distribution, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `a`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Raises
        ------
        ValueError
            If `a` <= 0, for an `a` on the host.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.power(3.0, 10**5)
        >>> a = bool(((0 <= x) & (x <= 1)).all())
        >>> b = bool(abs(x.mean() - 0.75) < 0.005)
        >>> a, b
        (True, True)

        """
        return self._cont(
            ri._power, "power", size, dtype, usm_type, (a, "a", _CONS_POSITIVE)
        )

    def rayleigh(self, scale=1.0, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a Rayleigh distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.rayleigh`.

        Parameters
        ----------
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The scale of the distribution, also its mode, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.rayleigh(2.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs((x**2).mean() - 8) < 0.2)
        (True, True)

        """
        return self._cont(
            ri._rayleigh,
            "rayleigh",
            size,
            dtype,
            usm_type,
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def laplace(
        self, loc=0.0, scale=1.0, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from the Laplace or double exponential distribution
        with specified location (or mean) and scale (decay).

        For full documentation refer to :obj:`numpy.random.Generator.laplace`.

        Parameters
        ----------
        loc : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The position of the peak of the distribution.

            Default: ``0.0``.
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The exponential decay of the distribution, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `loc` and
            `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.laplace(1.0, 2.0, 10**5)
        >>> a = bool(abs(x.mean() - 1) < 0.06)
        >>> b = bool(abs(abs(x - 1).mean() - 2) < 0.05)
        >>> a, b
        (True, True)

        """
        return self._cont(
            ri._laplace,
            "laplace",
            size,
            dtype,
            usm_type,
            (loc, "loc", _CONS_NONE),
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def gumbel(
        self, loc=0.0, scale=1.0, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from a Gumbel distribution.

        For full documentation refer to :obj:`numpy.random.Generator.gumbel`.

        Parameters
        ----------
        loc : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The location of the mode of the distribution.

            Default: ``0.0``.
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The scale parameter of the distribution, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `loc` and
            `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.gumbel(0.0, 1.0, 10**5)
        >>> bool(abs(x.mean() - np.euler_gamma) < 0.03)
        True

        """
        return self._cont(
            ri._gumbel,
            "gumbel",
            size,
            dtype,
            usm_type,
            (loc, "loc", _CONS_NONE),
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def logistic(
        self, loc=0.0, scale=1.0, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from a logistic distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.logistic`.

        Parameters
        ----------
        loc : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The mean of the distribution.

            Default: ``0.0``.
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The scale parameter of the distribution, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `loc` and
            `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.logistic(1.0, 2.0, 10**5)
        >>> a = bool(abs(x.mean() - 1) < 0.08)
        >>> b = bool(abs((x < 1).mean() - 0.5) < 0.01)
        >>> a, b
        (True, True)

        """
        return self._cont(
            ri._logistic,
            "logistic",
            size,
            dtype,
            usm_type,
            (loc, "loc", _CONS_NONE),
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def triangular(
        self, left, mode, right, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from the triangular distribution over the interval
        [left, right].

        For full documentation refer to
        :obj:`numpy.random.Generator.triangular`.

        Parameters
        ----------
        left : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The lower limit of the distribution.
        mode : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The value where the peak of the distribution occurs, with
            ``left <= mode <= right``.
        right : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The upper limit of the distribution, greater than `left`.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `left`, `mode`
            and `right`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. Unlike NumPy,
        the samples are inside [`left`, `right`] also where NumPy's products
        with ``right - left`` overflow or underflow, and NaN where
        ``right - left`` itself overflows in `dtype`.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.triangular(-1.0, 0.0, 2.0, 10**5)
        >>> a = bool(((-1 <= x) & (x <= 2)).all())
        >>> b = bool(abs(x.mean() - 1 / 3) < 0.015)
        >>> a, b
        (True, True)

        """

        params = (left, mode, right)
        self._check_queues(*params)
        xp, (fleft, fmode, fright) = _check_arrays(
            params, self._check_device, numpy.float64
        )
        if xp is numpy and _is_scalar_path(*params):
            for p in params:
                _check_real(p)
        # with a parameter on the device, the comparisons of the host ones
        # still run
        xp = xp or numpy
        if _both_given(fleft, fmode) and xp.any(fleft > fmode):
            raise ValueError("left > mode")
        if _both_given(fmode, fright) and xp.any(fmode > fright):
            raise ValueError("mode > right")
        if _both_given(fleft, fright) and xp.any(fleft == fright):
            raise ValueError("left == right")
        # invalid for any mode, which NumPy reports as left > mode or
        # mode > right
        if fmode is None and _both_given(fleft, fright):
            if xp.any(fleft > fright):
                raise ValueError("left > right")
        return self._float_sample(
            ri._triangular, params, size, dtype, usm_type, "triangular"
        )

    def vonmises(self, mu, kappa, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a von Mises distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.vonmises`.

        Parameters
        ----------
        mu : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The mode of the distribution.
        kappa : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The concentration of the distribution, non-negative.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `mu` and
            `kappa`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. Unlike NumPy,
        the samples are in [-pi, pi] also for `kappa` above ``1e6`` and a
        finite `mu` outside [-3 pi, 3 pi].

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.vonmises(1.0, 4.0, 10**5)
        >>> a = bool((abs(x) <= np.pi).all())
        >>> b = bool(abs(np.sin(x - 1).mean()) < 0.01)
        >>> a, b
        (True, True)

        """
        return self._cont(
            ri._vonmises,
            "vonmises",
            size,
            dtype,
            usm_type,
            (mu, "mu", _CONS_NONE),
            (kappa, "kappa", _CONS_NON_NEGATIVE),
        )

    def standard_gamma(
        self, shape, size=None, dtype=None, out=None, *, usm_type=None
    ):
        """
        Draw samples from a standard gamma distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.standard_gamma`.

        Parameters
        ----------
        shape : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The shape of the distribution, non-negative.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `shape`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        out : {None, dpnp.ndarray, usm_ndarray}, optional
            A C-contiguous array to fill, of the data type `dtype` and on the
            SYCL queue of the generator. If `size` is given as well, it must be
            the shape of `out`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array. Ignored when
            `out` is given.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, or `out` when it is given.

        Limitations
        -----------
        `dtype` defaults to the default floating-point type of the device, and
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.standard_gamma(2.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 2) < 0.03)
        (True, True)

        """

        return self._cont(
            ri._gamma,
            "standard_gamma",
            size,
            dtype,
            usm_type,
            (shape, "shape", _CONS_NON_NEGATIVE),
            out=out,
            kernel_params=(shape, 1.0),
        )

    def gamma(self, shape, scale=1.0, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a gamma distribution.

        For full documentation refer to :obj:`numpy.random.Generator.gamma`.

        Parameters
        ----------
        shape : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The shape of the distribution, non-negative.
        scale : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, \
                optional
            The scale of the distribution, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `shape` and
            `scale`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.gamma(2.0, 3.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 6) < 0.1)
        (True, True)

        """
        return self._cont(
            ri._gamma,
            "gamma",
            size,
            dtype,
            usm_type,
            (shape, "shape", _CONS_NON_NEGATIVE),
            (scale, "scale", _CONS_NON_NEGATIVE),
        )

    def chisquare(self, df, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a chi-square distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.chisquare`.

        Parameters
        ----------
        df : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The number of degrees of freedom, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `df`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Raises
        ------
        ValueError
            When `df` <= 0, for a `df` on the host, or when an inappropriate
            `size` (e.g. ``size=-1``) is given.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.chisquare(4.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 4) < 0.06)
        (True, True)

        """
        return self._cont(
            ri._chisquare,
            "chisquare",
            size,
            dtype,
            usm_type,
            (df, "df", _CONS_POSITIVE),
        )

    def noncentral_chisquare(
        self, df, nonc, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from a noncentral chi-square distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.noncentral_chisquare`.

        Parameters
        ----------
        df : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            Degrees of freedom, positive.
        nonc : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            Non-centrality, non-negative.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `df` and `nonc`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. Unlike NumPy,
        the samples are near `nonc` also for `df` at most 1 and `nonc` of at
        least ``2**64``, where NumPy's Poisson draw of the mixture overflows.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.noncentral_chisquare(3.0, 2.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 5) < 0.08)
        (True, True)

        """
        return self._cont(
            ri._noncentral_chisquare,
            "noncentral_chisquare",
            size,
            dtype,
            usm_type,
            (df, "df", _CONS_POSITIVE),
            (nonc, "nonc", _CONS_NON_NEGATIVE),
        )

    def standard_t(self, df, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a standard Student's t distribution with `df`
        degrees of freedom.

        For full documentation refer to
        :obj:`numpy.random.Generator.standard_t`.

        Parameters
        ----------
        df : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The number of degrees of freedom, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the shape of `df`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. In single
        precision, a positive `df` on the host below twice the smallest
        normal ``float32`` value is raised to it.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.standard_t(10.0, 10**5)
        >>> bool(abs(x.mean()) < 0.025), bool(abs(x.var() - 1.25) < 0.05)
        (True, True)

        """
        kernel_params = None
        if self._float_dtype(dtype, "standard_t") == numpy.float32:
            # the kernel takes df / 2, which must not be 0 either
            kernel_params = (_raise_to_float32_tiny(df, 2 * _FLOAT32_TINY),)
        return self._cont(
            ri._standard_t,
            "standard_t",
            size,
            dtype,
            usm_type,
            (df, "df", _CONS_POSITIVE),
            kernel_params=kernel_params,
        )

    def f(self, dfnum, dfden, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from an F distribution.

        For full documentation refer to :obj:`numpy.random.Generator.f`.

        Parameters
        ----------
        dfnum : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The number of degrees of freedom in the numerator, positive.
        dfden : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The number of degrees of freedom in the denominator, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `dfnum` and
            `dfden`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. In single
        precision, positive `dfnum` and `dfden` on the host below the
        smallest normal ``float32`` value are raised to it.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.f(5.0, 10.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 1.25) < 0.03)
        (True, True)

        """
        kernel_params = None
        if self._float_dtype(dtype, "f") == numpy.float32:
            kernel_params = (
                _raise_to_float32_tiny(dfnum),
                _raise_to_float32_tiny(dfden),
            )
        return self._cont(
            ri._f,
            "f",
            size,
            dtype,
            usm_type,
            (dfnum, "dfnum", _CONS_POSITIVE),
            (dfden, "dfden", _CONS_POSITIVE),
            kernel_params=kernel_params,
        )

    def noncentral_f(
        self, dfnum, dfden, nonc, size=None, dtype=None, *, usm_type=None
    ):
        """
        Draw samples from the noncentral F distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.noncentral_f`.

        Parameters
        ----------
        dfnum : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            Numerator degrees of freedom, positive.
        dfden : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            Denominator degrees of freedom, positive.
        nonc : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            Non-centrality, non-negative.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `dfnum`, `dfden`
            and `nonc`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. In single
        precision, positive `dfnum` and `dfden` on the host below the
        smallest normal ``float32`` value are raised to it. As in
        :meth:`noncentral_chisquare`, unlike NumPy, the numerator is near
        `nonc` also for `dfnum` at most 1 and `nonc` of at least ``2**64``.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.noncentral_f(3.0, 20.0, 2.0, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 1.852) < 0.035)
        (True, True)

        """
        kernel_params = None
        if self._float_dtype(dtype, "noncentral_f") == numpy.float32:
            kernel_params = (
                _raise_to_float32_tiny(dfnum),
                _raise_to_float32_tiny(dfden),
                nonc,
            )
        return self._cont(
            ri._noncentral_f,
            "noncentral_f",
            size,
            dtype,
            usm_type,
            (dfnum, "dfnum", _CONS_POSITIVE),
            (dfden, "dfden", _CONS_POSITIVE),
            (nonc, "nonc", _CONS_NON_NEGATIVE),
            kernel_params=kernel_params,
        )

    def beta(self, a, b, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from a beta distribution.

        For full documentation refer to :obj:`numpy.random.Generator.beta`.

        Parameters
        ----------
        a : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The alpha parameter of the distribution, positive.
        b : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The beta parameter of the distribution, positive.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `a` and `b`.

            Default: ``None``.
        dtype : {None, dtype}, optional
            The data type of the output, :obj:`dpnp.float32` or
            :obj:`dpnp.float64`.

            Default: ``None``, which means the default floating-point type of
            the device.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. In single
        precision, positive `a` and `b` on the host below the smallest normal
        ``float32`` value are raised to it, so when both are, 0 and 1 are
        equally likely. Unlike NumPy, `a` and `b` close to the largest value
        of `dtype` give samples near ``a / (a + b)``, where NumPy's sum of the
        gamma draws overflows.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.beta(2.0, 3.0, 10**5)
        >>> a = bool(((0 <= x) & (x <= 1)).all())
        >>> b = bool(abs(x.mean() - 0.4) < 0.005)
        >>> a, b
        (True, True)

        """
        kernel_params = None
        if self._float_dtype(dtype, "beta") == numpy.float32:
            kernel_params = (
                _raise_to_float32_tiny(a),
                _raise_to_float32_tiny(b),
            )
        return self._cont(
            ri._beta,
            "beta",
            size,
            dtype,
            usm_type,
            (a, "a", _CONS_POSITIVE),
            (b, "b", _CONS_POSITIVE),
            kernel_params=kernel_params,
        )

    def poisson(self, lam=1.0, size=None, *, usm_type=None):
        """
        Draw samples from a Poisson distribution.

        For full documentation refer to :obj:`numpy.random.Generator.poisson`.

        Parameters
        ----------
        lam : {float, array_like of floats, dpnp.ndarray, usm_ndarray}, optional
            The expected number of events, non-negative.

            Default: ``1.0``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `lam`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.poisson(5.0, 10**5)
        >>> x.dtype, bool((x >= 0).all()), bool(abs(x.mean() - 5) < 0.05)
        (dtype('int64'), True, True)

        """

        self._check_queues(lam)
        _check_constraint(
            lam,
            "lam",
            _CONS_POISSON,
            _is_scalar_path(lam),
            device=self._check_device,
        )
        return self._discrete_sample(
            ri._poisson, (lam,), size, usm_type, f32_bounds=(_F32_LT_2_63,)
        )

    def binomial(self, n, p, size=None, *, usm_type=None):
        """
        Draw samples from a binomial distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.binomial`.

        Parameters
        ----------
        n : {int, array_like of ints, dpnp.ndarray, usm_ndarray}
            The number of trials, non-negative. Floating-point values are
            truncated to integers.
        p : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The probability of success, in [0, 1].
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `n` and `p`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.binomial(10, 0.3, 10**5)
        >>> bool(((0 <= x) & (x <= 10)).all()), bool(abs(x.mean() - 3) < 0.03)
        (True, True)

        """

        self._check_queues(n, p)
        scalar = _is_scalar_path(n, p)
        # NumPy converts p, then n, before checking either
        q = _host_or_nan(p, lambda v: 1 - v)
        n = _as_int64(n)
        _check_constraint(
            p, "p", _CONS_BOUNDED_0_1, scalar, device=self._check_device
        )
        _check_constraint(
            n, "n", _CONS_NON_NEGATIVE, scalar, device=self._check_device
        )
        return self._discrete_sample(
            ri._binomial,
            (n, p),
            size,
            usm_type,
            kernel_params=(n, p, q),
            param_types=(_int64, None, None),
        )

    def negative_binomial(self, n, p, size=None, *, usm_type=None):
        """
        Draw samples from a negative binomial distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.negative_binomial`.

        Parameters
        ----------
        n : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The number of successes, positive.
        p : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The probability of success, in (0, 1].
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `n` and `p`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.negative_binomial(5, 0.5, 10**5)
        >>> bool((x >= 0).all()), bool(abs(x.mean() - 5) < 0.06)
        (True, True)

        """

        self._check_queues(n, p)
        # NumPy takes scalar parameters as arrays here, so None gives NaN
        _check_constraint(
            n, "n", _CONS_POSITIVE_NOT_NAN, False, device=self._check_device
        )
        _check_constraint(
            p, "p", _CONS_BOUNDED_GT_0_1, False, device=self._check_device
        )
        if not (
            dpnp.is_supported_array_type(n) or dpnp.is_supported_array_type(p)
        ):
            dn = numpy.asarray(n, dtype=numpy.float64)
            dp = numpy.asarray(p, dtype=numpy.float64)
            with numpy.errstate(all="ignore"):
                max_lam = (1 - dp) / dp * (dn + 10 * numpy.sqrt(dn))
            if numpy.any(max_lam > _POISSON_LAM_MAX):
                raise ValueError(
                    "n too large or p too small, see "
                    "Generator.negative_binomial Notes"
                )
        return self._discrete_sample(
            ri._negative_binomial,
            (n, p),
            size,
            usm_type,
            kernel_params=(n, p, _host_or_nan(p, lambda v: 1 - v)),
        )

    def geometric(self, p, size=None, *, usm_type=None):
        """
        Draw samples from the geometric distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.geometric`.

        Parameters
        ----------
        p : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The probability of success of a trial, in (0, 1].
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `p`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.geometric(0.25, 10**5)
        >>> bool((x >= 1).all()), bool(abs(x.mean() - 4) < 0.07)
        (True, True)

        """

        self._check_queues(p)
        _check_constraint(
            p,
            "p",
            _CONS_BOUNDED_GT_0_1,
            _is_scalar_path(p),
            device=self._check_device,
        )
        return self._discrete_sample(
            ri._geometric, (p,), size, usm_type, f32_bounds=(_F32_GT_0,)
        )

    def logseries(self, p, size=None, *, usm_type=None):
        """
        Draw samples from a logarithmic series distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.logseries`.

        Parameters
        ----------
        p : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The shape parameter, in [0, 1).
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `p`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature. For `p` within about
        ``1e-15`` of 1, the samples follow the distribution, while NumPy's
        tail is too heavy, as its ``log(q)`` is coarse for ``q`` next to 1.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.logseries(0.6, 10**5)
        >>> bool((x >= 1).all()), bool(abs(x.mean() - 1.637) < 0.03)
        (True, True)

        """

        self._check_queues(p)
        _check_constraint(
            p,
            "p",
            _CONS_BOUNDED_LT_0_1,
            _is_scalar_path(p),
            device=self._check_device,
        )
        return self._discrete_sample(
            ri._logseries,
            (p,),
            size,
            usm_type,
            kernel_params=(p, _host_or_nan(p, lambda v: numpy.log1p(-v))),
            f32_bounds=(_F32_LT_1, None),
        )

    def zipf(self, a, size=None, *, usm_type=None):
        """
        Draw samples from a Zipf distribution.

        For full documentation refer to :obj:`numpy.random.Generator.zipf`.

        Parameters
        ----------
        a : {float, array_like of floats, dpnp.ndarray, usm_ndarray}
            The distribution parameter, greater than 1.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `a`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature. The samples follow the Zipf
        distribution truncated to the largest ``int64``, while NumPy's
        rejection test rounds to accepting every sample above ``2**53``,
        which makes its tail too heavy for `a` close to 1. For `a` within a
        few ulp of 1, NumPy's samples take only about 90 values, as its
        uniform draw rounds near 1, and its ``2**(a - 1) - 1`` rounds so far
        that every proposal is accepted; here the samples keep every random
        bit and follow the Zipf distribution.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.zipf(2.0, 10**5)
        >>> ones = float((x == 1).mean())  # 1 / zeta(2) = 0.6079...
        >>> bool((x >= 1).all()), bool(abs(ones - 0.6079) < 0.01)
        (True, True)

        """

        self._check_queues(a)
        _check_constraint(
            a, "a", _CONS_GT_1, _is_scalar_path(a), device=self._check_device
        )
        return self._discrete_sample(
            ri._zipf, (a,), size, usm_type, f32_bounds=(_F32_GT_1,)
        )

    def hypergeometric(self, ngood, nbad, nsample, size=None, *, usm_type=None):
        """
        Draw samples from a hypergeometric distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.hypergeometric`.

        Parameters
        ----------
        ngood : {int, array_like of ints, dpnp.ndarray, usm_ndarray}
            The number of good items, non-negative and less than ``10**9``.
        nbad : {int, array_like of ints, dpnp.ndarray, usm_ndarray}
            The number of bad items, non-negative and less than ``10**9``.
        nsample : {int, array_like of ints, dpnp.ndarray, usm_ndarray}
            The number of items drawn, non-negative and at most
            ``ngood + nbad``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `ngood`, `nbad`
            and `nsample`.

            Default: ``None``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type :obj:`dpnp.int64`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.hypergeometric(7, 5, 6, 10**5)
        >>> a = bool(((1 <= x) & (x <= 6)).all())
        >>> b = bool(abs(x.mean() - 3.5) < 0.02)
        >>> a, b
        (True, True)

        """

        self._check_queues(ngood, nbad, nsample)
        params = tuple(_as_int64(x) for x in (ngood, nbad, nsample))
        names = ("ngood", "nbad", "nsample")
        scalar = _is_scalar_path(*params)

        for x in params[:2]:
            xp, (xa,) = _check_arrays((x,), self._check_device)
            if xp is not None and xp.any(xa >= _HYPERGEOM_MAX):
                raise ValueError(
                    "both ngood and nbad must be less than " f"{_HYPERGEOM_MAX}"
                )
        xp, (good, bad, sample) = _check_arrays(params, self._check_device)
        if xp is not None and xp.any(good + bad < sample):
            raise ValueError("ngood + nbad < nsample")
        for x, name in zip(params, names):
            _check_constraint(
                x, name, _CONS_NON_NEGATIVE, scalar, device=self._check_device
            )

        return self._discrete_sample(
            ri._hypergeometric,
            params,
            size,
            usm_type,
            param_types=(_int64,) * 3,
        )

    def dirichlet(self, alpha, size=None, dtype=None, *, usm_type=None):
        """
        Draw samples from the Dirichlet distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.dirichlet`.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. `alpha` is
        copied to the host, where it is checked. Unlike NumPy, which breaks
        a stick when all of `alpha` is less than 0.1, the samples are then
        drawn from the logarithms of gamma variates, so that small
        components are 0 only where they underflow; in single precision this
        is also done for a sum of `alpha` below 1. In single precision,
        `alpha` below the smallest ``float32`` value is 0. Unlike NumPy, a
        sum of `alpha` near the largest value of `dtype` still gives rows
        that sum to 1, where NumPy's sum of the gamma variates overflows.

        """

        self._check_queues(alpha)
        validate_usm_type(usm_type, allow_none=True)
        if usm_type is None:
            usm_type = _usm_type_of(alpha)
        dtype = self._float_dtype(dtype, "dirichlet")

        k = len(alpha)
        if dpnp.is_supported_array_type(alpha):
            alpha = dpnp.asnumpy(alpha)
        _check_host_cast(alpha)
        alpha = numpy.asarray(alpha, dtype=numpy.float64)
        if alpha.ndim != 1:
            raise ValueError(
                "setting an array element with a sequence. The requested "
                "array would exceed the maximum number of dimension of 1."
            )
        if numpy.any(alpha < 0):
            raise ValueError("alpha < 0")

        size = _normalize_size(size)
        shape = (() if size is None else size) + (k,)

        if k and numpy.finfo(dtype).max < alpha.max() < numpy.inf:
            return self._dirichlet_huge_alpha(alpha, shape, dtype, usm_type)

        # NumPy breaks a stick when all of alpha is below 0.1, where the
        # gamma variates underflow, but the stick rounds its later components
        # to 0 far more often than they are. In single precision a row is
        # also 0 / 0 when all its gamma variates underflow, which is likely
        # only for a sum of alpha below 1
        if k == 0 or not (
            alpha.max() < 0.1 or (dtype == numpy.float32 and alpha.sum() < 1)
        ):
            # normalize gamma variates, NaN in alpha giving NaN
            res = self._float_sample(
                ri._gamma,
                (),
                shape,
                dtype,
                usm_type,
                "dirichlet",
                kernel_params=(alpha, 1.0),
            )
            if not alpha.sum() < numpy.finfo(dtype).max / 2:
                # the gamma variates follow alpha, and their sum overflows
                res /= res.max(axis=-1, keepdims=True)
            res /= res.sum(axis=-1, keepdims=True)
            return res
        return self._dirichlet_log_gamma(alpha, shape, dtype, usm_type)

    def _dirichlet_huge_alpha(self, alpha, shape, dtype, usm_type):
        """
        Draw Dirichlet samples of a host `alpha` above the range of `dtype`.
        The gamma variate of an alpha above 2**64 is alpha to within float32
        precision, so its component is alpha / sum(alpha) in every row, and
        the other components are their gamma variates over sum(alpha).

        """

        queue = self.sycl_queue
        big = alpha > 2.0**64
        a = alpha / alpha.max()
        # sum(alpha) = m * 2**e, which would overflow as a float
        m1, e1 = numpy.frexp(alpha.max())
        m2, e2 = numpy.frexp(a.sum())

        res = self._float_sample(
            ri._gamma,
            (),
            shape,
            dtype,
            usm_type,
            "dirichlet",
            kernel_params=(numpy.where(big, 1.0, alpha), 1.0),
        )
        res /= m1 * m2
        res = dpnp.ldexp(res, -int(e1 + e2))

        def _on_device(x):
            return dpnp.asarray(x, usm_type=usm_type, sycl_queue=queue)

        return dpnp.where(
            _on_device(big), _on_device((a / a.sum()).astype(dtype)), res
        )

    def _dirichlet_log_gamma(self, alpha, shape, dtype, usm_type):
        """
        Draw Dirichlet samples of the host `alpha` from the logarithms of the
        gamma variates, log G(a) = log G(a + 1) - E / a with E standard
        exponential, normalized by a softmax, so that neither small
        components nor whole rows underflow.

        """

        queue = self.sycl_queue
        with numpy.errstate(under="ignore"):
            alpha = alpha.astype(dtype)
        nonzero = alpha > 0
        if nonzero.sum() <= 1:
            # every row is the one-hot row of the nonzero component, if any
            res = dpnp.zeros(
                shape, dtype=dtype, usm_type=usm_type, sycl_queue=queue
            )
            if nonzero.any():
                res[..., int(numpy.flatnonzero(nonzero)[0])] = 1
            return res

        log_g = self._float_sample(
            ri._gamma,
            (),
            shape,
            dtype,
            usm_type,
            "dirichlet",
            kernel_params=(alpha + 1, 1.0),
        )
        dpnp.log(log_g, out=log_g)
        e = self._float_sample(
            ri._exponential,
            (),
            shape,
            dtype,
            usm_type,
            "dirichlet",
            kernel_params=(1.0,),
        )

        def _on_device(x):
            return dpnp.asarray(x, usm_type=usm_type, sycl_queue=queue)

        # E / a overflows only for tiny alpha, and then the component of the
        # smallest E / a takes the whole row
        tiny = alpha[nonzero].min() < 64 / numpy.finfo(dtype).max
        if tiny:
            # log(E / a), +inf for a component of zero alpha
            with numpy.errstate(divide="ignore"):
                log_alpha = numpy.where(nonzero, numpy.log(alpha), -numpy.inf)
            log_e = dpnp.log(e)
            log_e -= _on_device(log_alpha.astype(dtype))

        e /= _on_device(numpy.where(nonzero, alpha, 1))
        log_g -= e
        if not nonzero.all():
            # a component of zero alpha is exactly 0
            zero_inf = numpy.where(nonzero, 0, numpy.inf).astype(dtype)
            log_g -= _on_device(zero_inf)

        log_max = log_g.max(axis=-1, keepdims=True)
        if tiny:
            dead = log_max == -numpy.inf
            log_max = dpnp.where(dead, 0, log_max)
        log_g -= log_max
        res = dpnp.exp(log_g, out=log_g)
        res /= res.sum(axis=-1, keepdims=True)
        if not tiny:
            return res
        one_hot = (
            dpnp.arange(alpha.size, usm_type=usm_type, sycl_queue=queue)
            == dpnp.argmin(log_e, axis=-1)[..., None]
        )
        return dpnp.where(dead, one_hot, res)

    def multinomial(self, n, pvals, size=None, *, usm_type=None):
        """
        Draw samples from a multinomial distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.multinomial`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature. One binomial kernel is
        launched for every category but the last. `pvals` is checked only
        when it is on the host.

        """

        self._check_queues(n, pvals)
        validate_usm_type(usm_type, allow_none=True)
        if usm_type is None:
            usm_type = _usm_type_of(n, pvals)
        queue = self.sycl_queue
        ft = self._discrete_float_type()

        # NumPy's message for a sum above 1 depends on the type of pvals
        pvals_dtype = getattr(pvals, "dtype", None)
        on_host = not dpnp.is_supported_array_type(pvals)
        if on_host:
            _check_host_cast(pvals)
            pvals = numpy.asarray(pvals, dtype=numpy.float64)
        else:
            # a usm_ndarray has no sum method for the checks
            pvals = dpnp.asarray(pvals)
            _check_not_complex(pvals)
        if pvals.ndim == 0 or pvals.shape[-1] == 0:
            raise ValueError(
                "pvals must have at least 1 dimension and the last dimension "
                "of pvals must be greater than 0."
            )
        if on_host or self._check_device:
            xp = numpy if on_host else dpnp
            _check_constraint(
                pvals, "pvals", _CONS_BOUNDED_0_1, False, device=True
            )
            # NumPy sums in float64, as the device does where it has it
            sum_dtype = (
                numpy.float64
                if on_host
                else dpnp.default_float_type(sycl_queue=pvals.sycl_queue)
            )
            p_sum = pvals[..., :-1].sum(axis=-1, dtype=sum_dtype)
            if xp.any(p_sum > 1.0 + 1e-12):
                sl = "[:-1]" if pvals.ndim == 1 else "[...,:-1]"
                if (
                    pvals_dtype is not None
                    and pvals_dtype.kind == "f"
                    and pvals_dtype != numpy.float64
                    and float(pvals.sum()) < 1.0001
                ):
                    raise ValueError(
                        f"sum(pvals{sl}.astype(np.float64)) > 1.0. The pvals "
                        "array is cast to 64-bit floating point prior to "
                        "checking the sum. Precision changes when casting may "
                        "cause problems even if the sum of the original pvals "
                        "is valid."
                    )
                raise ValueError(f"sum(pvals{sl}) > 1.0")

        n = _as_int64(n)
        _check_constraint(
            n,
            "n",
            _CONS_NON_NEGATIVE,
            numpy.ndim(n) == 0,
            device=self._check_device,
        )

        d = pvals.shape[-1]
        batch = numpy.broadcast_shapes(numpy.shape(n), pvals.shape[:-1])
        size = _normalize_size(size)
        if size is not None:
            try:
                compatible = numpy.broadcast_shapes(size, batch) == size
            except ValueError:
                compatible = False
            if not compatible:
                raise ValueError(
                    f"Output size {size} is not compatible with broadcast "
                    f"dimensions of inputs {batch}."
                )
            batch = size

        res = dpnp.empty(
            batch + (d,), dtype=_int64, usm_type=usm_type, sycl_queue=queue
        )
        rows = math.prod(batch)
        if rows == 0:
            return res

        # The kernel draws each row from the binomials of its categories in
        # turn, of the trials left with the probability of the category
        # conditioned on not being any of the previous ones. Parameters
        # broadcast along the leading dimensions only repeat along the rows.
        p_params = (pvals,)
        if on_host and ft == numpy.float32:
            # a float32 complement of a conditional p rounded to 1 is 0, so
            # the host takes the conditionals and complements in float64
            remaining = numpy.subtract.accumulate(
                numpy.concatenate(
                    (numpy.ones_like(pvals[..., :1]), pvals[..., :-1]), axis=-1
                ),
                axis=-1,
            )
            live = remaining > 0
            with numpy.errstate(divide="ignore", invalid="ignore"):
                prob = numpy.where(live, pvals / remaining, 0.0)
                q = numpy.where(live, (remaining - pvals) / remaining, 1.0)
            p_params = (prob.clip(0, 1), q.clip(0, 1))
        pv_params = []
        for x in p_params:
            pv = dpnp.asarray(x, dtype=ft, usm_type=usm_type, sycl_queue=queue)
            if not _repeats_along_samples(pv.shape[:-1], batch):
                pv = dpnp.broadcast_to(pv, batch + (d,))
            pv_params.append(dpnp.ascontiguousarray(pv).reshape(-1, d))
        if _is_array(n):
            dn = dpnp.asarray(
                n, dtype=_int64, usm_type=usm_type, sycl_queue=queue
            )
            if not _repeats_along_samples(dn.shape, batch):
                dn = dpnp.broadcast_to(dn, batch)
            dn = dpnp.ascontiguousarray(dn).reshape(-1)
        else:
            dn = int(n)
        self._bit_generator._fill(
            ri._multinomial,
            (dn, *pv_params),
            res.reshape(rows, d),
            n_items=rows,
            double_precision=ft == numpy.float64,
        )
        return res

    def multivariate_hypergeometric(
        self,
        colors,
        nsample,
        size=None,
        method="marginals",
        *,
        usm_type=None,
    ):
        """
        Generate variates from a multivariate hypergeometric distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.multivariate_hypergeometric`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature. Both methods draw by the
        marginals algorithm, launching one kernel for every color but the
        last, so ``sum(colors)`` must be less than 1000000000 for the
        ``"count"`` method as well.

        """

        self._check_queues(colors, nsample)
        validate_usm_type(usm_type, allow_none=True)
        if usm_type is None:
            usm_type = _usm_type_of(colors, nsample)
        if method not in ("count", "marginals"):
            raise ValueError('method must be "count" or "marginals".')

        try:
            nsample = operator.index(nsample)
        except TypeError:
            raise ValueError("nsample must be an integer") from None
        if nsample < 0:
            raise ValueError("nsample must be nonnegative.")
        if nsample > _INT64_MAX:
            raise ValueError(f"nsample must not exceed {_INT64_MAX}")

        if dpnp.is_supported_array_type(colors):
            colors = dpnp.asnumpy(colors)
        invalid_colors = False
        try:
            colors = numpy.asarray(colors)
            if colors.ndim != 1:
                invalid_colors = True
            elif colors.size > 0 and not numpy.issubdtype(
                colors.dtype, numpy.integer
            ):
                invalid_colors = True
            elif numpy.any((colors < 0) | (colors > _INT64_MAX)):
                invalid_colors = True
        except ValueError:
            invalid_colors = True
        if invalid_colors:
            raise ValueError(
                "colors must be a one-dimensional sequence of nonnegative "
                f"integers not exceeding {_INT64_MAX}."
            )

        colors = numpy.ascontiguousarray(colors, dtype=_int64)
        total = sum(int(c) for c in colors)
        if total > _INT64_MAX:
            raise ValueError(
                "sum(colors) must not exceed the maximum value of a 64 bit "
                f"signed integer ({_INT64_MAX})"
            )
        if total >= _HYPERGEOM_MAX:
            raise ValueError(
                f'When method is "{method}", sum(colors) must be less than '
                f"{_HYPERGEOM_MAX}."
            )
        if nsample > total:
            raise ValueError("nsample > sum(colors)")

        size = _normalize_size(size)
        batch = () if size is None else size
        k = colors.size
        res = dpnp.zeros(
            batch + (k,),
            dtype=_int64,
            usm_type=usm_type,
            sycl_queue=self.sycl_queue,
        )
        if k == 0 or nsample == 0 or res.size == 0:
            return res

        # draw the complement when it is smaller
        more_than_half = nsample > total // 2
        num_to_sample = total - nsample if more_than_half else nsample
        remaining = total
        for j in range(k - 1):
            remaining -= int(colors[j])
            x = self._discrete_sample(
                ri._hypergeometric,
                (),
                batch,
                usm_type,
                kernel_params=(int(colors[j]), remaining, num_to_sample),
                param_types=(_int64,) * 3,
            )
            res[..., j] = x
            num_to_sample = num_to_sample - x
        res[..., k - 1] = num_to_sample

        if more_than_half:
            dpnp.subtract(
                dpnp.asarray(
                    colors, usm_type=usm_type, sycl_queue=res.sycl_queue
                ),
                res,
                out=res,
            )
        return res

    def multivariate_normal(
        self,
        mean,
        cov,
        size=None,
        check_valid="warn",
        tol=1e-8,
        *,
        method="svd",
        dtype=None,
        usm_type=None,
    ):
        """
        Draw random samples from a multivariate normal distribution.

        For full documentation refer to
        :obj:`numpy.random.Generator.multivariate_normal`.

        Limitations
        -----------
        `dtype` and `usm_type` are not in NumPy's signature. The covariance
        matrix is factorized on the device by :mod:`dpnp.linalg`, in double
        precision if the device supports it. Otherwise it is factorized in
        single precision, and `tol` is taken to be at least ``100 * eps`` of
        :obj:`dpnp.float32`.

        """
        return self._multivariate_normal(
            mean,
            cov,
            size,
            check_valid,
            tol,
            method,
            dtype,
            usm_type,
            stacklevel=3,
        )

    def _multivariate_normal(
        self,
        mean,
        cov,
        size,
        check_valid,
        tol,
        method,
        dtype,
        usm_type,
        stacklevel,
    ):
        if method not in {"eigh", "svd", "cholesky"}:
            raise ValueError(
                "method must be one of {'eigh', 'svd', 'cholesky'}"
            )

        self._check_queues(mean, cov)
        validate_usm_type(usm_type, allow_none=True)
        if usm_type is None:
            usm_type = _usm_type_of(mean, cov)
        dtype = self._float_dtype(dtype, "multivariate_normal")
        queue = self.sycl_queue
        mean = dpnp.asarray(mean, usm_type=usm_type, sycl_queue=queue)
        cov = dpnp.asarray(cov, usm_type=usm_type, sycl_queue=queue)
        if dpnp.issubdtype(mean.dtype, dpnp.complexfloating) or dpnp.issubdtype(
            cov.dtype, dpnp.complexfloating
        ):
            raise TypeError("mean and cov must not be complex")

        if mean.ndim != 1:
            raise ValueError("mean must be 1 dimensional")
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError("cov must be 2 dimensional and square")
        if mean.shape[0] != cov.shape[0]:
            raise ValueError("mean and cov must have same length")

        cov = cov.astype(dpnp.default_float_type(sycl_queue=queue))
        if cov.dtype == dpnp.float32:
            tol = max(tol, 100 * dpnp.finfo(dpnp.float32).eps)
        # as in NumPy, check_valid is ignored by the cholesky method
        if method != "cholesky" and check_valid not in (
            "warn",
            "raise",
            "ignore",
        ):
            raise ValueError(
                "check_valid must equal 'warn', 'raise', or 'ignore'"
            )

        psd = True
        if method == "svd":
            u, s, vh = dpnp.linalg.svd(cov)
            if check_valid != "ignore":
                psd = dpnp.allclose(
                    dpnp.dot(vh.T * s, vh), cov, rtol=tol, atol=tol
                )
            factor = u * dpnp.sqrt(s)
        elif method == "eigh":
            s, u = dpnp.linalg.eigh(cov)
            if check_valid != "ignore":
                psd = not dpnp.any(s < -tol)
            factor = u * dpnp.sqrt(dpnp.abs(s))
        else:
            factor = dpnp.linalg.cholesky(cov)

        if not psd:
            msg = "covariance is not symmetric positive-semidefinite."
            if check_valid == "warn":
                warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel)
            else:
                raise ValueError(msg)

        size = _normalize_size(size)
        shape = (() if size is None else size) + mean.shape
        x = self._float_sample(
            ri._normal,
            (),
            shape,
            dtype,
            usm_type,
            "multivariate_normal",
            kernel_params=(0.0, 1.0),
        )
        factor = factor.astype(dtype)
        x = mean.astype(dtype) + x.reshape(-1, mean.shape[0]) @ factor.T
        return x.reshape(shape)

    def permutation(self, x, axis=0):
        """
        Randomly permute a sequence, or return a permuted range.

        For full documentation refer to
        :obj:`numpy.random.Generator.permutation`.

        """

        if isinstance(x, (int, numpy.integer)):
            return self._permutation_index(int(x))

        self._check_queues(x)
        arr = dpnp.asarray(x, sycl_queue=self.sycl_queue)
        axis = normalize_axis_index(axis, arr.ndim)
        idx = self._permutation_index(arr.shape[axis], arr.usm_type)
        return dpnp.take(arr, idx, axis=axis)

    def shuffle(self, x, axis=0):
        """
        Modify an array in place by shuffling its contents.

        For full documentation refer to
        :obj:`numpy.random.Generator.shuffle`.

        Limitations
        -----------
        As in CuPy, `x` must be an array on the device, a
        :class:`dpnp.ndarray` or :class:`dpnp.tensor.usm_ndarray`.

        """

        dpnp.check_supported_arrays_type(x)
        self._check_queues(x)
        if x.ndim == 0:
            raise TypeError("len() of unsized object")
        axis = normalize_axis_index(axis, x.ndim)
        idx = self._permutation_index(x.shape[axis], x.usm_type)
        x[...] = dpnp.take(x, idx, axis=axis)

    def permuted(self, x, *, axis=None, out=None):
        """
        Randomly permute `x` along axis `axis`.

        For full documentation refer to
        :obj:`numpy.random.Generator.permuted`.

        Limitations
        -----------
        `out` must be a :class:`dpnp.ndarray` or
        :class:`dpnp.tensor.usm_ndarray`, not a :class:`numpy.ndarray`.

        """

        self._check_queues(x, out)
        x = dpnp.asarray(x, sycl_queue=self.sycl_queue)

        if out is not None:
            dpnp.check_supported_arrays_type(out)
            if out.shape != x.shape:
                raise ValueError("out must have the same shape as x")
            if not dpnp.can_cast(x.dtype, out.dtype, casting="safe"):
                raise TypeError(
                    f"Cannot cast array data from {x.dtype!r} to {out.dtype!r} "
                    "according to the rule 'safe'"
                )

        if axis is None:
            if x.ndim == 0:
                raise TypeError("len() of unsized object")
            idx = self._permutation_index(x.size, x.usm_type)
            res = dpnp.take(dpnp.ravel(x), idx).reshape(x.shape)
        else:
            axis = normalize_axis_index(axis, x.ndim)
            moved = dpnp.moveaxis(x, axis, -1)
            n = moved.shape[-1]
            rows = math.prod(moved.shape[:-1])
            idx = self._permutation_index(n, x.usm_type, rows=rows)
            idx = dpnp.moveaxis(idx.reshape(moved.shape), -1, axis)
            res = dpnp.take_along_axis(x, idx, axis=axis)

        if out is None:
            return res
        dpnp.get_usm_ndarray(out)[...] = dpnp.get_usm_ndarray(res)
        return out

    def choice(
        self,
        a,
        size=None,
        replace=True,
        p=None,
        axis=0,
        shuffle=True,
        *,
        usm_type=None,
    ):
        """
        Generate a random sample from a given array.

        For full documentation refer to :obj:`numpy.random.Generator.choice`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature. Without replacement, the
        sample is always in random order, so `shuffle` has no effect, and
        memory and time proportional to the population size are used, unless
        `p` is ``None`` and ``16 * size**2`` is at most the population size.
        `p` is checked only when it is on the host.

        """

        # pylint: disable=unused-argument
        return self._choice(a, size, replace, p, axis, usm_type, _CHOICE_MSGS)

    # pylint: disable=too-many-branches, too-many-statements
    def _choice(self, a, size, replace, p, axis, usm_type, msgs):
        """
        The implementation of :meth:`choice`, raising the messages of the
        table `msgs`, as those of NumPy's legacy ``RandomState.choice``
        differ.

        """

        self._check_queues(a, p)
        validate_usm_type(usm_type, allow_none=True)
        if usm_type is None:
            usm_type = _usm_type_of(a, p)
        queue = self.sycl_queue
        no_samples = size is not None and numpy.prod(size) == 0

        a_original = a
        a = (
            dpnp.asarray(a)
            if dpnp.is_supported_array_type(a)
            else numpy.asarray(a)
        )
        if a.ndim == 0:
            try:
                pop_size = operator.index(a.item())
            except TypeError as exc:
                raise ValueError(
                    msgs["a_type"].format(type(a_original))
                ) from exc
            if pop_size <= 0 and not no_samples:
                raise ValueError(msgs["a_int"])
        else:
            if msgs["a_1d"] is not None and a.ndim != 1:
                raise ValueError(msgs["a_1d"])
            axis = normalize_axis_index(axis, a.ndim)
            pop_size = a.shape[axis]
            if pop_size == 0 and not no_samples:
                raise ValueError(msgs["a_empty"])

        p_host = p_check = log_p = None
        if p is not None:
            ft = self._discrete_float_type()
            if dpnp.is_supported_array_type(p):
                p_dev = dpnp.asarray(p)
                # NumPy converts p to float64 before its other checks
                _check_not_complex(p_dev)
            else:
                atol = numpy.sqrt(numpy.finfo(numpy.float64).eps)
                if isinstance(p, numpy.ndarray) and numpy.issubdtype(
                    p.dtype, numpy.floating
                ):
                    atol = max(atol, numpy.sqrt(numpy.finfo(p.dtype).eps))
                _check_host_cast(p)
                p_host = numpy.asarray(p, dtype=numpy.float64)
                p_dev = p_host
            if p_dev.ndim != 1:
                raise ValueError(msgs["p_1d"])
            if p_dev.size != pop_size:
                raise ValueError(msgs["p_size"])
            if p_host is None and self._check_device:
                # NumPy sums in float64, where an integer sum would wrap
                p_check = _on_device(p_dev)
                atol = numpy.sqrt(numpy.finfo(numpy.float64).eps)
                if dpnp.issubdtype(p_dev.dtype, dpnp.floating):
                    atol = max(atol, numpy.sqrt(numpy.finfo(p_dev.dtype).eps))
            else:
                p_check = p_host
            if p_check is not None:
                p_sum = float(p_check.sum())
                if numpy.isnan(p_sum):
                    raise ValueError(msgs["p_nan"])
                if (p_check < 0).any():
                    raise ValueError(msgs["p_neg"])
                if abs(p_sum - 1.0) > atol:
                    raise ValueError(msgs["p_sum"])
            if p_host is None or replace:
                # float32 probabilities stay float32 for the CDF below
                p_dev = dpnp.asarray(
                    p_dev,
                    dtype=p_dev.dtype if p_dev.dtype == dpnp.float32 else ft,
                    usm_type=usm_type,
                    sycl_queue=queue,
                )
            else:
                # the keys take log(p), as a p below the range of ft is 0
                with numpy.errstate(divide="ignore"):
                    log_p = dpnp.asarray(
                        numpy.log(p_host),
                        dtype=ft,
                        usm_type=usm_type,
                        sycl_queue=queue,
                    )

        shape = () if size is None else _normalize_size(size)
        n = int(numpy.prod(shape, dtype=numpy.int64))
        if not replace:
            if n > pop_size:
                raise ValueError(msgs["too_large"])
            if p_check is not None and int((p_check > 0).sum()) < n:
                raise ValueError("Fewer non-zero entries in p than size")

        if n == 0:
            idx = dpnp.empty(
                shape, dtype=_int64, usm_type=usm_type, sycl_queue=queue
            )
        elif replace:
            if p is not None:
                # as in PyTorch, a CDF of float32 probabilities stays in
                # float32 until it has more categories than float32 integers
                if p_dev.dtype == dpnp.float32 and pop_size <= 2**24:
                    ft = numpy.dtype(numpy.float32)
                cdf = dpnp.cumsum(p_dev.astype(ft, copy=False))
                cdf /= cdf[-1]
                u = self.random(shape, dtype=ft, usm_type=usm_type)
                idx = dpnp.searchsorted(cdf, u, side="right")
            else:
                idx = self.integers(0, pop_size, size=shape, usm_type=usm_type)
        elif p is not None:
            # The Efraimidis-Spirakis keys E / p: taking the smallest ones
            # gives the successive weighted draws of NumPy, in the order
            # drawn. They are compared as logarithms, since E / p overflows
            # for a tiny p to the inf of a zero one.
            keys = self.standard_exponential(
                pop_size, dtype=ft, usm_type=usm_type
            )
            dpnp.log(keys, out=keys)
            if log_p is None:
                log_p = dpnp.log(p_dev.astype(ft, copy=False))
            keys -= log_p
            idx = dpnp.top_k(keys, n, mode="smallest").indices.reshape(shape)
        else:
            idx = None
            if 16 * n * n <= pop_size:
                # A small sample of a large population: independent draws
                # repeat with probability below 1/32, so draw until they
                # don't, which gives every ordered sample the same chance,
                # rather than permute the whole population
                for _ in range(_CHOICE_DRAWS):
                    draw = self.integers(0, pop_size, size=n, usm_type=usm_type)
                    if dpnp.unique(draw).size == n:
                        idx = draw.reshape(shape)
                        break
            if idx is None:
                idx = self._permutation_index(pop_size, usm_type)[:n]
                idx = idx.reshape(shape)

        if a.ndim == 0:
            return idx
        if not isinstance(a, dpnp.ndarray):
            a = dpnp.asarray(a, usm_type=usm_type, sycl_queue=queue)
        # the sample, not `a`, takes the requested USM type
        return dpnp.asarray(dpnp.take(a, idx, axis=axis), usm_type=usm_type)

    def integers(
        self,
        low,
        high=None,
        size=None,
        dtype=numpy.int64,
        endpoint=False,
        *,
        usm_type=None,
    ):
        """
        Return random integers from `low` (inclusive) to `high` (exclusive),
        or if ``endpoint=True``, `low` (inclusive) to `high` (inclusive).

        For full documentation refer to
        :obj:`numpy.random.Generator.integers`.

        Parameters
        ----------
        low : {int, array_like of ints, dpnp.ndarray, usm_ndarray}
            The smallest integer that can be drawn, or one above the
            largest when `high` is ``None``, in which case the smallest is 0.
        high : {None, int, array_like of ints, dpnp.ndarray, usm_ndarray}, \
        optional
            One above the largest integer that can be drawn, or the largest
            with ``endpoint=True``.

            Default: ``None``.
        size : {None, int, tuple of ints}, optional
            Output shape. With ``None``, the broadcast shape of `low` and
            `high`.

            Default: ``None``.
        dtype : dtype, optional
            The integer or boolean data type of the output.

            Default: ``numpy.int64``.
        endpoint : bool, optional
            Whether `high` can be drawn.

            Default: ``False``.
        usm_type : {None, "device", "shared", "host"}, optional
            The type of SYCL USM allocation for the output array.

            Default: ``None``, which means the USM type of the array
            parameters, or ``"device"`` when there are none.

        Returns
        -------
        out : dpnp.ndarray
            The samples, of data type `dtype`.

        Limitations
        -----------
        `usm_type` is not in NumPy's signature. The values drawn differ from
        NumPy's for the same range, as there is no buffering of 32-bit
        draws for the narrow types.

        Examples
        --------
        >>> import dpnp as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.integers(0, 10, size=10**5)
        >>> x.dtype, bool(((0 <= x) & (x < 10)).all())
        (dtype('int64'), True)
        >>> bool(abs(x.mean() - 4.5) < 0.06)
        True

        """

        return self._integers(
            low, high, size, dtype, endpoint, usm_type, "integers"
        )

    def _integers(self, low, high, size, dtype, endpoint, usm_type, name):
        """The implementation of :meth:`integers`, for the method `name`."""

        self._check_queues(low, high)
        validate_usm_type(usm_type, allow_none=True)

        if high is None:
            low, high = 0, low
        if usm_type is None:
            # resolved here, as the bounds on the host become temporaries
            usm_type = _usm_type_of(low, high)

        dtype = numpy.dtype(dtype)
        if dtype not in _integer_types:
            raise TypeError(f"Unsupported dtype {dtype!r} for {name}")

        # as NumPy, an empty `size` checks neither bound
        shape = _normalize_size(size)
        if shape is not None and math.prod(shape) == 0:
            return dpnp.empty(
                shape,
                dtype=dtype,
                usm_type=usm_type,
                sycl_queue=self.sycl_queue,
            )

        # The bounds are passed to the kernel as a closed interval
        if dtype == numpy.bool_:
            lo_lim, hi_lim = 0, 1
        else:
            info = numpy.iinfo(dtype)
            lo_lim, hi_lim = int(info.min), int(info.max)
        dt_name = "bool" if dtype == numpy.bool_ else str(dtype)

        def _check_limits(low, high):
            # the checks of NumPy, for host bounds only
            if low is not None and numpy.any(numpy.less(low, lo_lim)):
                raise ValueError(f"low is out of bounds for {dt_name}")
            if high is not None and numpy.any(
                numpy.greater(high, hi_lim if endpoint else hi_lim + 1)
            ):
                raise ValueError(f"high is out of bounds for {dt_name}")

        def _check_order(low, high):
            # on the truncated bounds, compared exactly. A bound on the
            # device, given as None, is taken as the limit of the dtype, so
            # that the other one is known to fit it.
            if low is None:
                low = lo_lim
            if high is None:
                high = hi_lim if endpoint else hi_lim + 1
            if numpy.any(
                numpy.greater(low, high)
                if endpoint
                else numpy.greater_equal(low, high)
            ):
                if not numpy.any(low):
                    # low is 0 when only one bound is given
                    raise ValueError("high < 0" if endpoint else "high <= 0")
                raise ValueError("low > high" if endpoint else "low >= high")

        if _is_array(low) or _is_array(high):
            # Widen to 64 bits with the sign of the result type, so that an
            # exclusive high of max + 1 survives the subtraction
            wide = (
                numpy.uint64
                if dtype.kind == "u" or dtype == numpy.bool_
                else numpy.int64
            )
            queue = self.sycl_queue
            params = (low, high)

            def _on_host(x):
                if not dpnp.is_supported_array_type(x):
                    return x
                # NumPy's checks of mixed integer types and Python integers
                # are exact, so bounds on the device are checked on the host
                return dpnp.asnumpy(x) if self._check_device else None

            host = [
                None if x is None else numpy.asarray(x)
                for x in map(_on_host, params)
            ]
            # NumPy checks the 64-bit types on the truncated bounds, the
            # narrower ones on the bounds as given
            if dtype.itemsize < 8:
                _check_limits(*host)
            # exact integers, truncated as in NumPy, since max + 1 fits the
            # wide type only after the shift
            host = [
                None if x is None else numpy.frompyfunc(int, 1, 1)(x)
                for x in host
            ]
            if dtype.itemsize == 8:
                _check_limits(*host)
            _check_order(*host)

            def _to_bound(x, exact, shift):
                if dpnp.is_supported_array_type(x):
                    # as a host bound, which int() rejects
                    _check_device_cast(x, dtype)
                    x = dpnp.asarray(x, dtype=wide, sycl_queue=queue)
                    return (x - shift if shift else x).astype(dtype, copy=False)
                if not _is_array(x):
                    return int(exact) - shift
                # cast on the host, so that the bound is copied once
                x = numpy.asarray(exact - shift).astype(dtype)
                return dpnp.asarray(x, usm_type=usm_type, sycl_queue=queue)

            low = _to_bound(low, host[0], 0)
            high = _to_bound(high, host[1], 0 if endpoint else 1)
            return self._sample(
                ri._integers,
                params,
                size,
                dtype,
                usm_type,
                kernel_params=(low, high),
            )

        low = int(low)
        high = int(high)
        _check_limits(low, high)
        _check_order(low, high)
        if not endpoint:
            high -= 1

        return self._sample(
            ri._integers, (), size, dtype, usm_type, kernel_params=(low, high)
        )

    def bytes(self, length):
        """
        Return random bytes.

        For full documentation refer to :obj:`numpy.random.Generator.bytes`.

        Limitations
        -----------
        The bytes are drawn on the device and copied to the host.

        """

        # as in NumPy, 32-bit values in little-endian order, as many as
        # (length - 1) / 4 + 1 in C division, so bytes(0) draws one
        length = operator.index(length)
        q = length - 1
        n_uint32 = (q // 4 if q >= 0 else -(-q // 4)) + 1
        values = dpnp.empty(
            n_uint32, dtype=dpnp.uint32, sycl_queue=self.sycl_queue
        )
        self._bit_generator._fill(ri._random_raw, (), values)
        return dpnp.asnumpy(values).astype("<u4").tobytes()[:length]


def default_rng(seed=None, *, device=None, sycl_queue=None):
    """
    Construct a new :class:`dpnp.random.Generator` with the default bit
    generator, :class:`dpnp.random.Philox4x3210`.

    For full documentation refer to :obj:`numpy.random.default_rng`.

    Parameters
    ----------
    seed : {None, int, array_like[ints], SeedSequence, BitGenerator, \
            Generator}, optional
        The entropy to seed the bit generator with. If ``None``, fresh,
        unpredictable entropy is pulled from the OS. An int, or the ints of
        an array_like, must be non-negative and are passed to
        :class:`dpnp.random.SeedSequence`. A
        :class:`dpnp.random.BitGenerator` is wrapped in a new generator, and
        a :class:`dpnp.random.Generator` is returned unaltered.

        Default: ``None``.
    device : {None, string, SyclDevice, SyclQueue, Device}, optional
        An array API concept of device where the output array is created.
        `device` can be ``None``, a oneAPI filter selector string, an instance
        of :class:`dpctl.SyclDevice` corresponding to a non-partitioned SYCL
        device, an instance of :class:`dpctl.SyclQueue`, or a
        :class:`dpnp.tensor.Device` object returned by
        :attr:`dpnp.ndarray.device`. Ignored when `seed` is a bit generator
        or a generator.

        Default: ``None``.
    sycl_queue : {None, SyclQueue}, optional
        A SYCL queue to use for output array allocation and copying. The
        `sycl_queue` can be passed as ``None`` (the default), which means
        to get the SYCL queue from `device` keyword if present or to use
        a default queue. Ignored when `seed` is a bit generator or a
        generator.

        Default: ``None``.

    Returns
    -------
    out : Generator
        The initialized generator.

    Limitations
    -----------
    NumPy's default bit generator is PCG64, so the same seed gives different
    values. A NumPy :class:`numpy.random.RandomState`,
    :class:`numpy.random.BitGenerator` or :class:`numpy.random.Generator` is
    not accepted as `seed` and raises :class:`TypeError`.

    Examples
    --------
    >>> import dpnp as np
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.random(3)
    >>> x.shape, x.device.sycl_device == rng.sycl_device
    ((3,), True)

    """

    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, BitGenerator):
        return Generator(seed)
    return Generator(Philox4x3210(seed, device=device, sycl_queue=sycl_queue))
