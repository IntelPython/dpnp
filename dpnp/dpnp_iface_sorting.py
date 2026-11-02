# *****************************************************************************
# Copyright (c) 2016, Intel Corporation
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
Interface of the sorting function of the dpnp

Notes
-----
This module is a face or public interface file for the library
it contains:
 - Interface functions
 - documentation for the functions
 - The functions parameters check

"""

# pylint: disable=protected-access
# pylint: disable=no-name-in-module

import operator
from typing import NamedTuple

import dpctl.utils as dpu
import numpy

import dpnp
import dpnp.libtensor._tensor_impl as ti
import dpnp.libtensor._tensor_sorting_impl as sorting_ext
import dpnp.tensor as dpt

from .dpnp_array import dpnp_array
from .dpnp_utils import (
    map_dtype_to_device,
)
from .tensor._numpy_helper import normalize_axis_index


def _normalize_kth(kth, length, check_bounds=True):
    """
    Validate `kth` as NumPy does and return it as a list of non-negative
    integers.

    """

    kth = numpy.asarray(kth)
    if kth.ndim > 1:
        raise ValueError("object too deep for desired array")
    if kth.dtype == numpy.bool_:
        raise ValueError("Booleans unacceptable as partition index")
    if not numpy.issubdtype(kth.dtype, numpy.integer):
        raise TypeError("Partition index must be integer")

    kth = [int(k) for k in kth.ravel()]
    if not check_bounds:
        return kth
    for i, k in enumerate(kth):
        if k < 0:
            k += length
        if not 0 <= k < length:
            raise ValueError(f"kth(={k}) out of bounds ({length})")
        kth[i] = k
    return kth


def _partition_by_sort(dtype, n, sycl_device):
    """
    Whether rows of `n` elements of `dtype` are partitioned faster by a full
    sort than by the work-group kernel of radix select on `sycl_device`.

    """

    if not sycl_device.is_gpu:
        return False
    dtype = dpnp.dtype(dtype)
    # the sort gains for 4-byte keys only with few distinct values
    if dtype.kind not in "iu" or dtype.itemsize < 8:
        return False
    # shorter rows are ranked by a sub-group each
    sub_group_max_n = min(64, 8 * min(sycl_device.sub_group_sizes))
    return sub_group_max_n < n <= 128


def _wrap_partition_argpartition(a, kth, axis, kind, order, return_indices):
    """
    Partition `a` along `axis` about a single `kth` by radix select, falling
    back to a full sort for several `kth`, for complex data types and for the
    rows whose values `_partition_by_sort` finds a sort faster for.

    """

    dpnp.check_supported_arrays_type(a)

    if kind != "introselect":
        raise NotImplementedError(
            "`kind` keyword argument is only supported with its default value."
        )
    if order is not None:
        raise NotImplementedError(
            "`order` keyword argument is only supported with its default value."
        )

    if axis is None:
        a = dpnp.ravel(a)
        axis = -1

    nd = a.ndim
    axis = normalize_axis_index(axis, nd)
    # an empty array is partitioned whatever kth is
    kth = _normalize_kth(kth, a.shape[axis], check_bounds=a.size > 0)

    if len(kth) == 0:
        # nothing is to be put in its sorted position
        if not return_indices:
            return dpnp.copy(a)
        idx_shape = [1] * nd
        idx_shape[axis] = a.shape[axis]
        idx = dpnp.arange(
            a.shape[axis],
            dtype=dpnp.int64,
            usm_type=a.usm_type,
            sycl_queue=a.sycl_queue,
        ).reshape(idx_shape)
        return dpnp.broadcast_to(idx, a.shape).copy()
    if (
        a.size == 0
        or len(kth) != 1
        or dpnp.issubdtype(a.dtype, dpnp.complexfloating)
        or (
            not return_indices
            and _partition_by_sort(a.dtype, a.shape[axis], a.sycl_device)
        )
    ):
        sort_fn = dpnp.argsort if return_indices else dpnp.sort
        return sort_fn(a, axis=axis)

    usm_a = dpnp.get_usm_ndarray(a)
    if axis != nd - 1:
        perm = [i for i in range(nd) if i != axis] + [axis]
        usm_a = dpt.permute_dims(usm_a, perm)

    exec_q = usm_a.sycl_queue
    _manager = dpu.SequentialOrderManager[exec_q]
    dep_evs = _manager.submitted_events

    # the rows are partitioned along the last axis of C-contiguous arrays
    if not usm_a.flags.c_contiguous:
        usm_tmp = dpt.empty_like(usm_a, order="C")
        ht_ev, copy_ev = ti._copy_usm_ndarray_into_usm_ndarray(
            src=usm_a, dst=usm_tmp, sycl_queue=exec_q, depends=dep_evs
        )
        _manager.add_event_pair(ht_ev, copy_ev)
        usm_a = usm_tmp
        dep_evs = [copy_ev]

    if return_indices:
        partition_fn = sorting_ext._argpartition
        res_dt = dpt.int64
    else:
        partition_fn = sorting_ext._partition
        res_dt = usm_a.dtype

    usm_res = dpt.empty(
        usm_a.shape,
        dtype=res_dt,
        usm_type=usm_a.usm_type,
        order="C",
        sycl_queue=exec_q,
    )
    ht_ev, part_ev = partition_fn(
        usm_a, kth[0], usm_res, sycl_queue=exec_q, depends=dep_evs
    )
    _manager.add_event_pair(ht_ev, part_ev)

    if axis != nd - 1:
        inv_perm = sorted(range(nd), key=lambda d: perm[d])
        usm_res = dpt.permute_dims(usm_res, inv_perm)
    return dpnp_array._create_from_usm_ndarray(usm_res)


# pylint:disable=missing-class-docstring
class TopKResult(NamedTuple):
    values: dpnp.ndarray
    indices: dpnp.ndarray


def _wrap_sort_argsort(
    a,
    _sorting_fn,
    axis=-1,
    kind=None,
    order=None,
    descending=False,
    stable=True,
):
    """Wrap a sorting call from dpnp.tensor interface."""

    if order is not None:
        raise NotImplementedError(
            "`order` keyword argument is only supported with its default value."
        )
    if stable is not None:
        if stable not in [True, False]:
            raise ValueError(
                "`stable` parameter should be None, True, or False."
            )
        if kind is not None:
            raise ValueError(
                "`kind` and `stable` parameters can't be provided at"
                " the same time. Use only one of them."
            )

    usm_a = dpnp.get_usm_ndarray(a)
    if axis is None:
        usm_a = dpt.reshape(usm_a, -1)
        axis = -1

    axis = normalize_axis_index(axis, ndim=usm_a.ndim)
    usm_res = _sorting_fn(
        usm_a, axis=axis, descending=descending, stable=stable, kind=kind
    )
    return dpnp_array._create_from_usm_ndarray(usm_res)


def argpartition(a, kth, axis=-1, kind="introselect", order=None):
    """
    Perform an indirect partition along the given axis using the algorithm
    specified by the `kind` keyword. It returns an array of indices of the
    same shape as `a` that index data along the given axis in partitioned
    order.

    For full documentation refer to :obj:`numpy.argpartition`.

    Parameters
    ----------
    a : {dpnp.ndarray, usm_ndarray}
        Array to sort.
    kth : {int, sequence of ints}
        Element index to partition by. The k-th element will be in its final
        sorted position and all smaller elements will be moved before it and
        all larger elements behind it. The order of all elements in the
        partitions is undefined. If provided with a sequence of k-th it will
        partition all of them into their sorted position at once.
    axis : {None, int}, optional
        Axis along which to sort. If ``None``, the array is flattened before
        sorting. The default is ``-1``, which sorts along the last axis.

        Default: ``-1``.

    Returns
    -------
    index_array : dpnp.ndarray
        Array of indices that partition `a` along the specified axis. If `a`
        is one-dimensional, ``a[index_array]`` yields a partitioned `a`. More
        generally, ``dpnp.take_along_axis(a, index_array, axis=axis)`` always
        yields the partitioned `a`, irrespective of dimensionality.

    Limitations
    -----------
    Parameters `kind` and `order` are only supported with its default value.
    Otherwise ``NotImplementedError`` exception will be raised.

    See Also
    --------
    :obj:`dpnp.partition` : Describes partition algorithms used.
    :obj:`dpnp.ndarray.partition` : Inplace partition.
    :obj:`dpnp.argsort` : Full indirect sort.
    :obj:`dpnp.take_along_axis` : Apply ``index_array`` from argpartition to
                                  an array as if by calling partition.

    Examples
    --------
    One dimensional array:

    >>> import dpnp as np
    >>> x = np.array([3, 4, 2, 1])
    >>> x[np.argpartition(x, 3)]
    array([2, 1, 3, 4]) # may vary
    >>> x[np.argpartition(x, (1, 3))]
    array([1, 2, 3, 4]) # may vary

    Multi-dimensional array:

    >>> x = np.array([[3, 4, 2], [1, 3, 1]])
    >>> index_array = np.argpartition(x, kth=1, axis=-1)
    >>> # below is the same as np.partition(x, kth=1)
    >>> np.take_along_axis(x, index_array, axis=-1)
    array([[2, 3, 4],
           [1, 1, 3]])

    """

    return _wrap_partition_argpartition(
        a, kth, axis, kind, order, return_indices=True
    )


def argsort(
    a, axis=-1, kind=None, order=None, *, descending=False, stable=None
):
    """
    Returns the indices that would sort an array.

    For full documentation refer to :obj:`numpy.argsort`.

    Parameters
    ----------
    a : {dpnp.ndarray, usm_ndarray}
        Array to be sorted.
    axis : {None, int}, optional
        Axis along which to sort. If ``None``, the array is flattened before
        sorting. The default is ``-1``, which sorts along the last axis.

        Default: ``-1``.
    kind : {None, "stable", "mergesort", "radixsort", "bitonicsort"}, optional
        Sorting algorithm. The default is ``None``, which uses a parallel
        merge-sort, a parallel radix-sort, or a bitonic sorting network,
        whichever is expected to be the fastest for the array data type, the
        length of the sorted rows, and the device. ``"bitonicsort"`` always
        uses the bitonic sorting network, which tends to be faster when many
        short rows are sorted at once, and slower than the alternatives for
        rows too long to be held in the local memory of the device.

        Default: ``None``.
    descending : bool, optional
        Sort order. If ``True``, the array must be sorted in descending order
        (by value). If ``False``, the array must be sorted in ascending order
        (by value). NaN values (and complex values with a NaN component) are
        ordered to the end regardless of `descending`.

        Default: ``False``.
    stable : {None, bool}, optional
        Sort stability. If ``True``, the returned array will maintain the
        relative order of `a` values which compare as equal. The same behavior
        applies when set to ``False`` or ``None``.
        Internally, this option selects ``kind="stable"``.

        Default: ``None``.

    Returns
    -------
    out : dpnp.ndarray
        Array of indices that sort `a` along the specified `axis`.
        If `a` is one-dimensional, ``a[index_array]`` yields a sorted `a`.
        More generally, ``dpnp.take_along_axis(a, index_array, axis=axis)``
        always yields the sorted `a`, irrespective of dimensionality.
        The return array has default array index data type.

    Notes
    -----
    For zero-dimensional arrays, if ``axis=None``, output is a one-dimensional
    array with a single zero element. Otherwise, an ``AxisError`` is raised.

    Limitations
    -----------
    Parameter `order` is only supported with its default value.
    Otherwise ``NotImplementedError`` exception will be raised.
    Sorting algorithms ``"quicksort"`` and ``"heapsort"`` are not supported.

    See Also
    --------
    :obj:`dpnp.ndarray.argsort` : Equivalent method.
    :obj:`dpnp.sort` : Return a sorted copy of an array.
    :obj:`dpnp.lexsort` : Indirect stable sort with multiple keys.
    :obj:`dpnp.argpartition` : Indirect partial sort.
    :obj:`dpnp.take_along_axis` : Apply ``index_array`` from :obj:`dpnp.argsort`
                                  to an array as if by calling sort.

    Examples
    --------
    >>> import dpnp as np
    >>> x = np.array([3, 1, 2])
    >>> np.argsort(x)
    array([1, 2, 0])

    >>> x = np.array([[0, 3], [2, 2]])
    >>> x
    array([[0, 3],
           [2, 2]])

    >>> ind = np.argsort(x, axis=0)  # sorts along first axis
    >>> ind
    array([[0, 1],
           [1, 0]])
    >>> np.take_along_axis(x, ind, axis=0)  # same as np.sort(x, axis=0)
    array([[0, 2],
           [2, 3]])

    >>> ind = np.argsort(x, axis=1)  # sorts along last axis
    >>> ind
    array([[0, 1],
           [0, 1]])
    >>> np.take_along_axis(x, ind, axis=1)  # same as np.sort(x, axis=1)
    array([[0, 3],
           [2, 2]])

    """

    return _wrap_sort_argsort(
        a,
        dpt.argsort,
        axis=axis,
        kind=kind,
        order=order,
        descending=descending,
        stable=stable,
    )


def partition(a, kth, axis=-1, kind="introselect", order=None):
    """
    Return a partitioned copy of an array.

    For full documentation refer to :obj:`numpy.partition`.

    Parameters
    ----------
    a : {dpnp.ndarray, usm_ndarray}
        Array to be sorted.
    kth : {int, sequence of ints}
        Element index to partition by. The k-th value of the element will be in
        its final sorted position and all smaller elements will be moved before
        it and all equal or greater elements behind it. The order of all
        elements in the partitions is undefined. If provided with a sequence of
        k-th it will partition all elements indexed by k-th of them into their
        sorted position at once.
    axis : {None, int}, optional
        Axis along which to sort. If ``None``, the array is flattened before
        sorting. The default is ``-1``, which sorts along the last axis.

        Default: ``-1``.

    Returns
    -------
    out : dpnp.ndarray
        Array of the same type and shape as `a`.

    Limitations
    -----------
    Parameters `kind` and `order` are only supported with its default value.
    Otherwise ``NotImplementedError`` exception will be raised.

    See Also
    --------
    :obj:`dpnp.ndarray.partition` : Equivalent method.
    :obj:`dpnp.argpartition` : Indirect partition.
    :obj:`dpnp.sort` : Full sorting.

    Examples
    --------
    >>> import dpnp as np
    >>> a = np.array([7, 1, 7, 7, 1, 5, 7, 2, 3, 2, 6, 2, 3, 0])
    >>> p = np.partition(a, 4)
    >>> p
    array([0, 1, 1, 2, 2, 2, 3, 3, 5, 7, 7, 7, 7, 6]) # may vary

    ``p[4]`` is 2;  all elements in ``p[:4]`` are less than or equal to
    ``p[4]``, and all elements in ``p[5:]`` are greater than or equal to
    ``p[4]``. The partition is::

        [0, 1, 1, 2], [2], [2, 3, 3, 5, 7, 7, 7, 7, 6]

    The next example shows the use of multiple values passed to `kth`.

    >>> p2 = np.partition(a, (4, 8))
    >>> p2
    array([0, 1, 1, 2, 2, 2, 3, 3, 5, 6, 7, 7, 7, 7])

    ``p2[4]`` is 2  and ``p2[8]`` is 5. All elements in ``p2[:4]`` are less
    than or equal to ``p2[4]``, all elements in ``p2[5:8]`` are greater than or
    equal to ``p2[4]`` and less than or equal to ``p2[8]``, and all elements in
    ``p2[9:]`` are greater than or equal to ``p2[8]``. The partition is::

        [0, 1, 1, 2], [2], [2, 3, 3], [5], [6, 7, 7, 7, 7]

    """

    return _wrap_partition_argpartition(
        a, kth, axis, kind, order, return_indices=False
    )


def sort(a, axis=-1, kind=None, order=None, *, descending=False, stable=None):
    """
    Return a sorted copy of an array.

    For full documentation refer to :obj:`numpy.sort`.

    Parameters
    ----------
    a : {dpnp.ndarray, usm_ndarray}
        Array to be sorted.
    axis : {None, int}, optional
        Axis along which to sort. If ``None``, the array is flattened before
        sorting. The default is ``-1``, which sorts along the last axis.

        Default: ``-1``.
    kind : {None, "stable", "mergesort", "radixsort", "bitonicsort"}, optional
        Sorting algorithm. The default is ``None``, which uses a parallel
        merge-sort, a parallel radix-sort, or a bitonic sorting network,
        whichever is expected to be the fastest for the array data type, the
        length of the sorted rows, and the device. With ``kind="stable"`` or
        ``stable=True``, the bitonic network is only chosen this way for
        boolean and integer data types, since it does not maintain the
        relative order of floating-point and complex values which compare as
        equal, such as ``-0.0`` and ``0.0``. ``"bitonicsort"`` always uses the
        bitonic sorting network, which tends to be faster when many short rows
        are sorted at once, and slower than the alternatives for rows too long
        to be held in the local memory of the device.

        Default: ``None``.
    descending : bool, optional
        Sort order. If ``True``, the array must be sorted in descending order
        (by value). If ``False``, the array must be sorted in ascending order
        (by value). NaN values (and complex values with a NaN component) are
        ordered to the end regardless of `descending`.

        Default: ``False``.
    stable : {None, bool}, optional
        Sort stability. If ``True``, the returned array will maintain the
        relative order of `a` values which compare as equal. If ``False`` or
        ``None``, this is not guaranteed.
        Internally, this option selects ``kind="stable"``.

        Default: ``None``.

    Returns
    -------
    out : dpnp.ndarray
        Sorted array with the same type and shape as `a`.

    Notes
    -----
    For zero-dimensional arrays, if ``axis=None``, output is the input array
    returned as a one-dimensional array. Otherwise, an ``AxisError`` is raised.

    Limitations
    -----------
    Parameters `order` is only supported with its default value.
    Otherwise ``NotImplementedError`` exception will be raised.
    Sorting algorithms ``"quicksort"`` and ``"heapsort"`` are not supported.

    See Also
    --------
    :obj:`dpnp.ndarray.sort` : Sort an array in-place.
    :obj:`dpnp.argsort` : Return the indices that would sort an array.
    :obj:`dpnp.lexsort` : Indirect stable sort on multiple keys.
    :obj:`dpnp.searchsorted` : Find elements in a sorted array.
    :obj:`dpnp.partition` : Partial sort.

    Examples
    --------
    >>> import dpnp as np
    >>> a = np.array([[1, 4], [3, 1]])
    >>> np.sort(a)                # sort along the last axis
    array([[1, 4],
           [1, 3]])
    >>> np.sort(a, axis=None)     # sort the flattened array
    array([1, 1, 3, 4])
    >>> np.sort(a, axis=0)        # sort along the first axis
    array([[1, 1],
           [3, 4]])

    """

    return _wrap_sort_argsort(
        a,
        dpt.sort,
        axis=axis,
        kind=kind,
        order=order,
        descending=descending,
        stable=stable,
    )


def sort_complex(a):
    """
    Sort a complex array using the real part first, then the imaginary part.

    For full documentation refer to :obj:`numpy.sort_complex`.

    Parameters
    ----------
    a : {dpnp.ndarray, usm_ndarray}
        Input array.

    Returns
    -------
    out : dpnp.ndarray of complex dtype
        Always returns a sorted complex array.

    Examples
    --------
    >>> import dpnp as np
    >>> a = np.array([5, 3, 6, 2, 1])
    >>> np.sort_complex(a)
    array([1.+0.j, 2.+0.j, 3.+0.j, 5.+0.j, 6.+0.j])

    >>> a = np.array([1 + 2j, 2 - 1j, 3 - 2j, 3 - 3j, 3 + 5j])
    >>> np.sort_complex(a)
    array([1.+2.j, 2.-1.j, 3.-3.j, 3.-2.j, 3.+5.j])

    """

    b = dpnp.sort(a)
    if not dpnp.issubdtype(b.dtype, dpnp.complexfloating):
        if b.dtype.char in "bhBH":
            b_dt = dpnp.complex64
        else:
            b_dt = map_dtype_to_device(dpnp.complex128, b.sycl_device)
        return b.astype(b_dt)
    return b


def top_k(a, k, /, *, axis=-1, mode="largest", sorted=True):
    """
    Returns the `k` largest or smallest elements and their indices along an
    axis.

    For full documentation refer to :obj:`numpy.top_k`.

    Parameters
    ----------
    a : {dpnp.ndarray, usm_ndarray}
        Input array.
    k : int
        The number of largest or smallest elements to return. `k` must be
        a non-negative integer not greater than the size of `a` along `axis`.
    axis : {None, int}, optional
        Axis along which to find the largest or smallest elements. If
        ``None``, the flattened array is used.

        Default: ``-1``.
    mode : {"largest", "smallest"}, optional
        If ``"largest"``, the largest elements are returned. If
        ``"smallest"``, the smallest elements are returned. NaN values (and
        complex values with a NaN component) are ordered to the end regardless
        of `mode`, so they are only returned if they are among the top `k`
        values.

        Default: ``"largest"``.
    sorted : bool, optional
        If ``True``, the top `k` elements are returned in sorted order:
        largest-first for ``mode="largest"`` and smallest-first for
        ``mode="smallest"``. If ``False``, the order of the elements is
        unspecified.

        Default: ``True``.

    Returns
    -------
    values : dpnp.ndarray
        The top `k` values of `a`, with the same data type as `a`. The shape
        is that of `a` with the dimension along `axis` replaced by `k`.
    indices : dpnp.ndarray
        The indices of `values` along `axis`, with the same shape as `values`
        and the default array index data type.

    See Also
    --------
    :obj:`dpnp.tensor.top_k` : Array API version; returns the elements in an
        unspecified order.
    :obj:`dpnp.argpartition` : Indirect partition.
    :obj:`dpnp.sort` : Full sorting.

    Notes
    -----
    The returned indices are not guaranteed to be stable, i.e., the order of
    the indices of equal values is not guaranteed to match their order in
    `a`. This is the case regardless of the value of `sorted`.

    In contrast to :obj:`numpy.top_k`, which returns empty arrays when `axis`
    is empty, :obj:`dpnp.top_k` raises ``ValueError`` for an empty `axis` and
    ``k > 0``, as it does for any `k` greater than the size of `axis`.

    Examples
    --------
    >>> import dpnp as np
    >>> a = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
    >>> res = np.top_k(a, 2)
    >>> res.values
    array([[4, 3],
           [4, 3]])
    >>> res.indices
    array([[3, 2],
           [0, 1]])

    >>> values, indices = np.top_k(a, 2, axis=0)
    >>> values
    array([[4, 3, 3, 4],
           [1, 2, 2, 1]])
    >>> indices
    array([[1, 1, 0, 0],
           [0, 0, 1, 1]])

    >>> values, indices = np.top_k(a, 2, axis=1, mode="smallest")
    >>> values
    array([[1, 2],
           [1, 2]])
    >>> indices
    array([[0, 1],
           [3, 2]])

    >>> values, indices = np.top_k(np.array([1.0, 2.0, 3.0, np.nan]), 2)
    >>> values
    array([3., 2.])
    >>> indices
    array([2, 1])

    """

    if mode not in ("largest", "smallest"):
        raise ValueError(
            f'mode(="{mode}") must be either "largest" or "smallest".'
        )

    usm_a = dpnp.get_usm_ndarray(a)
    if axis is None:
        usm_a = dpt.reshape(usm_a, (-1,))
        axis = 0
    else:
        axis = normalize_axis_index(axis, ndim=usm_a.ndim)

    k = operator.index(k)
    n = usm_a.shape[axis]
    descending = mode == "largest"

    if sorted and 1 < k <= n < 2 * k:
        # for large k a full sort is cheaper than selecting and then sorting
        usm_inds = dpt.argsort(usm_a, axis=axis, descending=descending)
        usm_inds = usm_inds[(slice(None),) * axis + (slice(k),)]
        usm_vals = dpt.take_along_axis(usm_a, usm_inds, axis=axis)
    else:
        usm_vals, usm_inds = dpt.top_k(usm_a, k, axis=axis, mode=mode)

        # tensor.top_k returns the elements in an unspecified order
        if sorted and k > 1:
            sort_inds = dpt.argsort(usm_vals, axis=axis, descending=descending)
            usm_vals = dpt.take_along_axis(usm_vals, sort_inds, axis=axis)
            usm_inds = dpt.take_along_axis(usm_inds, sort_inds, axis=axis)

    return TopKResult(
        dpnp_array._create_from_usm_ndarray(usm_vals),
        dpnp_array._create_from_usm_ndarray(usm_inds),
    )
