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

import numpy

import dpnp
import dpnp.libtensor._rng_impl as ri
import dpnp.libtensor._tensor_impl as ti
import dpnp.tensor as dpt
from dpnp.exceptions import ExecutionPlacementError
from dpnp.tensor import validate_usm_type

from ._bit_generator import BitGenerator, Philox4x3210, _normalize_size

__all__ = ["Generator", "default_rng"]

_float_types = (numpy.dtype(numpy.float32), numpy.dtype(numpy.float64))
# The parameter constraints of NumPy's distributions, see
# numpy/random/_common.pyx
_CONS_NONE = 0
_CONS_NON_NEGATIVE = 1
_CONS_POSITIVE = 2


# Python scalars, the most common parameters, skip the NumPy checks
_PY_SCALARS = (float, int, bool)

_FLOAT32_TINY = float(numpy.finfo(numpy.float32).tiny)


def _is_array(x):
    if type(x) in _PY_SCALARS:
        return False
    return dpnp.is_supported_array_type(x) or numpy.ndim(x) > 0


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

    """

    if not dpnp.can_cast(value.dtype, dtype, "same_kind"):
        raise TypeError(
            f"Cannot cast array data from {value.dtype!r} to {dtype!r} "
            "according to the rule 'same_kind'"
        )


def _as_host_float(value):
    if type(value) in _PY_SCALARS:
        return numpy.float64(value)
    _check_host_cast(value)
    return numpy.asarray(value, dtype=numpy.float64)


def _check_arrays(params, dtype=None):
    """
    `params` as arrays of `dtype` to check, with the module to check them
    by, which is ``None`` when some are on the device, as the check would
    wait for the device. The host parameters are returned then, and
    ``None`` for those on the device.

    """

    for p in params:
        if not dpnp.is_supported_array_type(p):
            _check_host_cast(p)
    host = [
        None if dpnp.is_supported_array_type(p) else numpy.asarray(p, dtype)
        for p in params
    ]
    if any(h is None for h in host):
        return None, host
    return numpy, host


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


def _uniform_range(low, high, dtype, overflow_msg):
    """
    ``high - low``, raising OverflowError with `overflow_msg` unless it is
    finite in float64, as NumPy does, and in `dtype`, the sampling type.

    Returns ``None`` when either param is on the device, after checking
    that the other one is finite.

    """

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


def _check_constraint(value, name, cons, scalar):
    """
    Raise ValueError, as NumPy does, when the parameter `value` violates the
    constraint `cons`.

    Parameters on the device are not checked, as the check waits for the
    device. `scalar` selects the messages of NumPy's scalar path.

    """

    if dpnp.is_supported_array_type(value):
        return
    val = _as_host_float(value)
    if scalar:
        _check_real(value)
    if cons == _CONS_NONE:
        return

    if cons == _CONS_NON_NEGATIVE:
        if numpy.any(~numpy.isnan(val) & numpy.signbit(val)):
            raise ValueError(f"{name} < 0")
    elif cons == _CONS_POSITIVE:
        if numpy.any(val <= 0):
            raise ValueError(f"{name} <= 0")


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
        The bit generator, such as :class:`dpnp.random.Philox4x3210`.

    Limitations
    -----------
    Every method returns a :class:`dpnp.ndarray`, zero-dimensional when
    `size` is ``None`` and the parameters are scalars, rather than a Python
    scalar. The methods take a `usm_type` keyword, and the floating-point
    ones a `dtype` keyword, as in CuPy, whose default is the default
    floating-point type of the device. With ``usm_type=None``, the output
    takes the USM type of the array parameters, or ``"device"`` when there
    are none.

    Pickling, deep copying, and the ``advance`` and ``jumped`` methods of
    NumPy's bit generators are not supported.

    Parameters on the host (scalars, lists and NumPy arrays) are checked as
    in NumPy. Parameters on the device are not, since that would wait for
    the device. Invalid ones give undefined values, such as NaN, but never
    make the kernels loop without end or access memory out of bounds.

    Parameters given as lists or NumPy arrays are copied to the device
    first, which waits for the work already submitted to the queue.
    Scalars and parameters on the device don't wait.

    In single precision, the parameters are rounded to ``float32``, so one
    above its range is inf, and one below its smallest normal value can be
    0. The samples can then be NaN, inf or 0 where NumPy's are finite. The
    positive host parameters of ``beta``, ``f`` and ``wald`` are raised to
    the smallest normal value instead, and the `df` of ``standard_t`` to
    twice it.

    """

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
    ):
        """
        Draw samples by `kernel` of the extension into a new array, or into
        `out`.

        `params` are the user's distribution parameters, which set the output
        shape along with `size`. `kernel_params` are the parameters passed to
        the kernel, `params` by default, of data type `dtype`. A kernel
        parameter that is an array is passed as it is when it broadcasts
        along the leading dimensions of the output only, which makes its
        size divide the size of the output, and broadcast to the output
        shape otherwise.

        With ``usm_type=None``, the output and the temporaries take the USM
        type of the array parameters and `out`, or ``"device"``.

        """

        self._check_queues(*params, *(kernel_params or ()), out)
        queue = self.sycl_queue
        if usm_type is None:
            usm_types = [
                x.usm_type
                for x in (*params, *(kernel_params or ()), out)
                if dpnp.is_supported_array_type(x)
            ]
            usm_type = (
                dpt.get_coerced_usm_type(usm_types) if usm_types else "device"
            )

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

        def _to_kernel_param(p):
            if _is_array(p):
                if dpnp.is_supported_array_type(p):
                    _check_device_cast(p, dtype)
                else:
                    _check_host_cast(p)
                    # NumPy converts None to NaN, dpnp.asarray does not
                    p = numpy.asarray(p, dtype=dtype)
                p = dpnp.asarray(
                    p, dtype=dtype, usm_type=usm_type, sycl_queue=queue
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
            # as in NumPy, None is NaN along with array parameters
            return float(_as_host_float(p))

        kernel_params = tuple(_to_kernel_param(p) for p in kernel_params)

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
        self._bit_generator._fill(kernel, kernel_params, target)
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
            _check_constraint(value, pname, cons, scalar)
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
        )
        if rng is not None:
            _check_constraint(
                rng,
                "high - low",
                _CONS_NON_NEGATIVE,
                scalar,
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
        xp, (fleft, fmode, fright) = _check_arrays(params, numpy.float64)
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
