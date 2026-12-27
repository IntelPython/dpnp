//*****************************************************************************
// Copyright (c) 2026, Intel Corporation
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// - Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// - Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// - Neither the name of the copyright holder nor the names of its contributors
//   may be used to endorse or promote products derived from this software
//   without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
// THE POSSIBILITY OF SUCH DAMAGE.
//*****************************************************************************

#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <oneapi/mkl.hpp>
#include <sycl/sycl.hpp>

#include "utils/sycl_alloc_utils.hpp"
#include "utils/type_utils.hpp"

// TODO: remove once oneMKL's GPU gemv and gemm are fast on tall matrices, see
// https://github.com/IntelPython/dpnp/issues/3149
//
// oneMKL's GPU gemv is many times slower than reading A when A has short
// contiguous rows, and throws once it has 2**24 of them. Its gemm is also slow
// when the output is tiny and the reduction long. These compute such products
// with a kernel of dpnp's own or with oneMKL calls of shapes it handles well.
namespace dpnp::extensions::blas::tall_matrix
{
namespace mkl_blas = oneapi::mkl::blas;
namespace type_utils = dpnp::tensor::type_utils;
namespace alloc_utils = dpnp::tensor::alloc_utils;
using oneapi::mkl::transpose;

namespace detail
{
// the oneMKL defects were seen on Intel GPUs only
inline bool is_intel_gpu(const sycl::queue &q)
{
    const sycl::device dev = q.get_device();
    return dev.is_gpu() &&
           dev.get_info<sycl::info::device::vendor_id>() == 0x8086;
}

// oneMKL's single precision gemm behaves differently on GPUs without XMX
inline bool has_xmx(const sycl::queue &q)
{
    return q.get_device().has(sycl::aspect::ext_intel_matrix);
}

// below this many rows gemv costs little more than its launch, and the
// alternatives only add to it
inline constexpr std::int64_t min_rows = 32768;

// gemv of contiguous rows throws from 2**24 rows, so it runs on blocks of this
// many
inline constexpr std::int64_t max_gemv_rows = std::int64_t(1) << 23;

// up to this many columns, one work-item per row reads A at close to the
// bandwidth limit
inline constexpr std::int64_t max_cols_per_item = 32;
inline constexpr std::size_t max_wg_size = 256;

// One work-item per row. Each load of a sub-group is strided by lda, but its
// rows are one contiguous block, so every cache line comes from memory once.
// Rows stay independent, so a NaN or an infinity stays in its own row.
template <typename T>
struct RowPerWorkItem
{
    const T *a;
    std::int64_t lda;
    const T *x;
    std::int64_t incx;
    T *y;
    std::int64_t incy;
    std::int64_t rows;
    std::int64_t cols;
    T alpha;
    T beta;

    void operator()(sycl::nd_item<1> it) const
    {
        const std::int64_t i = it.get_global_id(0);
        if (i >= rows) {
            return;
        }
        const T *row = a + i * lda;
        // A and x are not read when alpha is zero, nor y when beta is, as in
        // BLAS
        const std::int64_t n = (alpha == T(0)) ? 0 : cols;
        T acc(0);
        for (std::int64_t j = 0; j < n; ++j) {
            acc += row[j] * x[j * incx];
        }
        T *yi = y + i * incy;
        *yi = (beta == T(0)) ? alpha * acc : alpha * acc + beta * (*yi);
    }
};

template <typename T>
class gemv_row_per_work_item_krn;

template <typename T>
sycl::event gemv_row_per_work_item(sycl::queue &q,
                                   const std::int64_t rows,
                                   const std::int64_t cols,
                                   const T alpha,
                                   const T *a,
                                   const std::int64_t lda,
                                   const T *x,
                                   const std::int64_t incx,
                                   const T beta,
                                   T *y,
                                   const std::int64_t incy,
                                   const std::vector<sycl::event> &deps)
{
    // the logical first elements of x and y
    const T *x0 = (incx < 0) ? x + (cols - 1) * (-incx) : x;
    T *y0 = (incy < 0) ? y + (rows - 1) * (-incy) : y;
    const std::size_t wg_size = std::min(
        max_wg_size,
        q.get_device().get_info<sycl::info::device::max_work_group_size>());
    const std::size_t n_wg = (rows + wg_size - 1) / wg_size;
    return q.submit([&](sycl::handler &cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for<gemv_row_per_work_item_krn<T>>(
            sycl::nd_range<1>(n_wg * wg_size, wg_size),
            RowPerWorkItem<T>{a, lda, x0, incx, y0, incy, rows, cols, alpha,
                              beta});
    });
}

// gemm with one column beats gemv up to this many columns, but past it the
// reduction-heavy gemm kernels lose, earlier for wider elements
template <typename T>
constexpr std::int64_t max_cols_as_gemm()
{
    if constexpr (std::is_same_v<T, std::complex<double>>) {
        return 64;
    }
    else if constexpr (type_utils::is_complex_v<T>) {
        return 128;
    }
    else {
        return 256;
    }
}

// with a negative stride, which gemm doesn't take, the kernel replaces gemv up
// to this many columns: float rows wider than 128 are slower in it on some GPUs
template <typename T>
constexpr std::int64_t max_cols_negative_stride()
{
    if constexpr (std::is_same_v<T, float>) {
        return 128;
    }
    else {
        return max_cols_as_gemm<T>();
    }
}

template <typename T>
struct real_of
{
    using type = T;
};

template <typename T>
struct real_of<std::complex<T>>
{
    using type = T;
};

// split a long reduction into chunks of this length; longer ones are slower,
// up to 2x for float on Xe2
inline constexpr std::int64_t chunk = 512;
// only when the output is this small, so that the partials stay small
inline constexpr std::int64_t max_tiny_output = 4096;
inline constexpr std::int64_t min_long_reduction = 32768;
} // namespace detail

// y = alpha * A x + beta * y, A with `rows` contiguous rows of `cols`
// elements `lda` apart. x and y BLAS-style (lowest address for a negative
// stride). Returns nothing when gemv is the better call.
template <typename T>
std::optional<sycl::event> gemv_short_rows(sycl::queue &q,
                                           const std::int64_t rows,
                                           const std::int64_t cols,
                                           const T alpha,
                                           const T *a,
                                           const std::int64_t lda,
                                           const T *x,
                                           const std::int64_t incx,
                                           const T beta,
                                           T *y,
                                           const std::int64_t incy,
                                           const std::vector<sycl::event> &deps)
{
    if (rows < detail::min_rows || cols < 1 || !detail::is_intel_gpu(q)) {
        return std::nullopt;
    }

    const bool as_gemm = cols <= detail::max_cols_as_gemm<T>();
    const bool negative_stride = incx <= 0 || incy <= 0;
    // in complex64 the kernel beats gemm at any width on GPUs without XMX
    const bool slow_gemm =
        std::is_same_v<T, std::complex<float>> && !detail::has_xmx(q);
    // gemm takes neither negative strides nor, reading A, alpha zero
    if (cols <= detail::max_cols_per_item ||
        (as_gemm && (alpha == T(0) || slow_gemm)) ||
        (negative_stride && cols <= detail::max_cols_negative_stride<T>())) {
        return detail::gemv_row_per_work_item<T>(q, rows, cols, alpha, a, lda,
                                                 x, incx, beta, y, incy, deps);
    }
    if (as_gemm && !negative_stride) {
        // x and y as one-column matrices, their strides as leading dimensions
        return mkl_blas::row_major::gemm(q, transpose::N, transpose::N, rows, 1,
                                         cols, alpha, a, lda, x, incx, beta, y,
                                         incy, deps);
    }
    if (rows <= detail::max_gemv_rows) {
        return std::nullopt;
    }
    sycl::event ev;
    for (std::int64_t r0 = 0; r0 < rows; r0 += detail::max_gemv_rows) {
        const std::int64_t r = std::min(detail::max_gemv_rows, rows - r0);
        T *y_blk = (incy < 0) ? y + (rows - r0 - r) * (-incy) : y + r0 * incy;
        // in order, so that the last event covers them all
        ev = mkl_blas::row_major::gemv(
            q, transpose::N, r, cols, alpha, a + r0 * lda, lda, x, incx, beta,
            y_blk, incy, (r0 == 0) ? deps : std::vector<sycl::event>{ev});
    }
    return ev;
}

// C = op(A) op(B), row-major, for a tiny m x n output C and a long reduction
// k, with C contiguous: one gemm_batch over chunks of k and a gemm over the
// rest, then the sum of their outputs. Returns nothing when a single gemm is
// the better call.
template <typename T>
std::optional<sycl::event>
    gemm_long_reduction(sycl::queue &q,
                        const transpose trans_a,
                        const transpose trans_b,
                        const std::int64_t m,
                        const std::int64_t n,
                        const std::int64_t k,
                        const T *a,
                        const std::int64_t lda,
                        const T *b,
                        const std::int64_t ldb,
                        T *c,
                        const std::int64_t ldc,
                        const std::vector<sycl::event> &deps)
{
    const std::int64_t out_size = m * n;
    // oneMKL's float gemv, which sums the partials, writes past a y that isn't
    // 8-byte aligned
    if (out_size > detail::max_tiny_output || k < detail::min_long_reduction ||
        ldc != n || !detail::is_intel_gpu(q) ||
        reinterpret_cast<std::uintptr_t>(c) % 8 != 0) {
        return std::nullopt;
    }
    if constexpr (std::is_same_v<T, float>) {
        // without XMX a single gemm already runs close to the bandwidth limit
        // for narrow outputs
        if (!detail::has_xmx(q)) {
            return std::nullopt;
        }
    }
    // On Intel Data Center GPU Max, oneMKL's gemm and gemm_batch before 2026.3
    // give wrong results with over 16 MiB of contiguous elements along k in A
    // or B (internal MKLD-20362), as in X.T @ G for an F-contiguous X or G.
    // Only k strided in both comes here.
    if (trans_a == transpose::N || trans_b != transpose::N) {
        return std::nullopt;
    }
    constexpr std::int64_t chunk = detail::chunk;
    const std::int64_t n_chunks = k / chunk;
    const std::int64_t tail = k - n_chunks * chunk;
    const std::int64_t n_parts = n_chunks + (tail > 0 ? 1 : 0);

    // the partials are summed as real numbers, since a complex multiplication
    // by one would turn an infinite part into NaN
    using R = typename detail::real_of<T>::type;
    constexpr std::int64_t n_reals = type_utils::is_complex_v<T> ? 2 : 1;
    const std::int64_t part_len = n_reals * out_size;

    auto parts_owner =
        alloc_utils::smart_malloc_device<R>(n_parts * part_len + n_parts, q);
    R *parts = parts_owner.get();
    R *ones = parts + n_parts * part_len;
    T *parts_t = reinterpret_cast<T *>(parts);

    std::vector<sycl::event> submitted;
    submitted.reserve(4);
    try {
        submitted.push_back(q.fill<R>(ones, R(1), n_parts));
        submitted.push_back(mkl_blas::row_major::gemm_batch(
            q, trans_a, trans_b, m, n, chunk, T(1), a, lda, chunk * lda, b, ldb,
            chunk * ldb, T(0), parts_t, n, out_size, n_chunks, deps));
        if (tail > 0) {
            submitted.push_back(mkl_blas::row_major::gemm(
                q, trans_a, trans_b, m, n, tail, T(1),
                a + n_chunks * chunk * lda, lda, b + n_chunks * chunk * ldb,
                ldb, T(0), parts_t + n_chunks * out_size, n, deps));
        }
        const sycl::event sum_ev = mkl_blas::row_major::gemv(
            q, transpose::T, n_parts, part_len, R(1), parts, part_len, ones, 1,
            R(0), reinterpret_cast<R *>(c), 1, submitted);
        submitted.push_back(sum_ev);
        alloc_utils::async_smart_free(q, {sum_ev}, parts_owner);
        return sum_ev;
    } catch (...) {
        // work submitted before the throw may still use the partials
        sycl::event::wait(submitted);
        throw;
    }
}
} // namespace dpnp::extensions::blas::tall_matrix
