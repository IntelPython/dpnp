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
//
//===---------------------------------------------------------------------===//
///
/// \file
/// This file defines kernels for elementwise evaluation of SIGN(x) function.
//===---------------------------------------------------------------------===//

#pragma once
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include "vec_size_util.hpp"

#include "kernels/dpnp_tensor_types.hpp"
#include "kernels/elementwise_functions/common.hpp"

#include "utils/type_dispatch_building.hpp"
#include "utils/type_utils.hpp"

namespace dpnp::tensor::kernels::sign
{

using dpnp::tensor::ssize_t;
namespace td_ns = dpnp::tensor::type_dispatch;

using dpnp::tensor::type_utils::is_complex;
using dpnp::tensor::type_utils::vec_cast;

template <typename argT, typename resT>
struct SignFunctor
{
    static_assert(std::is_same_v<resT, argT>);
    using is_constant = typename std::false_type;
    // constexpr resT constant_value = resT{};
    using supports_vec = typename std::negation<
        std::disjunction<is_complex<resT>, is_complex<argT>>>;
    using supports_sg_loadstore = std::false_type;

    resT operator()(const argT &in) const
    {
        if constexpr (std::is_integral_v<argT>) {
            if constexpr (std::is_unsigned_v<argT>) {
                return resT(0 < in);
            }
            else {
                return sign_impl<argT>(in);
            }
        }
        else {
            if constexpr (is_complex<argT>::value) {
                using realT = typename argT::value_type;

                if (in == argT(0)) {
                    return resT(0);
                }
                const realT x = std::real(in);
                const realT y = std::imag(in);
                // inf for an infinite part, NaN for a NaN one, as cabs
                const realT abs_in = sycl::hypot(x, y);
                if (sycl::isfinite(abs_in)) [[likely]] {
                    return resT{x / abs_in, y / abs_in};
                }

                // a NaN or infinite part, or |z| above the largest value
                static constexpr realT q_nan =
                    std::numeric_limits<realT>::quiet_NaN();
                // NaN for a NaN part, as the Array API standard specifies,
                // where NumPy returns the unit for NaN and an infinity
                if (std::isnan(x) || std::isnan(y)) {
                    return resT{q_nan, q_nan};
                }
                // as NumPy: one infinite part gives the unit on its axis
                if (std::isinf(x) || std::isinf(y)) {
                    if (std::isinf(x) && std::isinf(y)) {
                        return resT{q_nan, q_nan};
                    }
                    return std::isinf(x)
                               ? resT{sycl::copysign(realT(1), x), realT(0)}
                               : resT{realT(0), sycl::copysign(realT(1), y)};
                }
                const realT scale = sycl::fmax(sycl::fabs(x), sycl::fabs(y));
                const realT xs = x / scale;
                const realT ys = y / scale;
                const realT r = sycl::hypot(xs, ys);
                return resT{xs / r, ys / r};
            }
            else {
                if (std::isnan(in)) {
                    return std::numeric_limits<resT>::quiet_NaN();
                }
                else {
                    return sign_impl<argT>(in);
                }
            }
        }
    }

private:
    template <typename T>
    T sign_impl(const T &v) const
    {
        return (T(0) < v) - (v < T(0));
    }
};

template <typename argT,
          typename resT = argT,
          std::uint8_t vec_sz = 4u,
          std::uint8_t n_vecs = 2u,
          bool enable_sg_loadstore = true>
using SignContigFunctor =
    elementwise_common::UnaryContigFunctor<argT,
                                           resT,
                                           SignFunctor<argT, resT>,
                                           vec_sz,
                                           n_vecs,
                                           enable_sg_loadstore>;

template <typename T>
struct SignOutputType
{
    using value_type = typename std::disjunction<
        td_ns::TypeMapResultEntry<T, std::uint8_t>,
        td_ns::TypeMapResultEntry<T, std::uint16_t>,
        td_ns::TypeMapResultEntry<T, std::uint32_t>,
        td_ns::TypeMapResultEntry<T, std::uint64_t>,
        td_ns::TypeMapResultEntry<T, std::int8_t>,
        td_ns::TypeMapResultEntry<T, std::int16_t>,
        td_ns::TypeMapResultEntry<T, std::int32_t>,
        td_ns::TypeMapResultEntry<T, std::int64_t>,
        td_ns::TypeMapResultEntry<T, sycl::half>,
        td_ns::TypeMapResultEntry<T, float>,
        td_ns::TypeMapResultEntry<T, double>,
        td_ns::TypeMapResultEntry<T, std::complex<float>>,
        td_ns::TypeMapResultEntry<T, std::complex<double>>,
        td_ns::DefaultResultEntry<void>>::result_type;

    static constexpr bool is_defined = !std::is_same_v<value_type, void>;
};

namespace hyperparam_detail
{

namespace vsu_ns = dpnp::tensor::kernels::vec_size_utils;

using vsu_ns::ContigHyperparameterSetDefault;
using vsu_ns::UnaryContigHyperparameterSetEntry;

template <typename argTy>
struct SignContigHyperparameterSet
{
    using value_type =
        typename std::disjunction<ContigHyperparameterSetDefault<4u, 2u>>;

    constexpr static auto vec_sz = value_type::vec_sz;
    constexpr static auto n_vecs = value_type::n_vecs;
};

} // end of namespace hyperparam_detail

template <typename T1, typename T2, std::uint8_t vec_sz, std::uint8_t n_vecs>
class sign_contig_kernel;

template <typename argTy>
sycl::event sign_contig_impl(sycl::queue &exec_q,
                             std::size_t nelems,
                             const char *arg_p,
                             char *res_p,
                             const std::vector<sycl::event> &depends = {})
{
    using SignHS = hyperparam_detail::SignContigHyperparameterSet<argTy>;
    static constexpr std::uint8_t vec_sz = SignHS::vec_sz;
    static constexpr std::uint8_t n_vecs = SignHS::n_vecs;

    return elementwise_common::unary_contig_impl<
        argTy, SignOutputType, SignContigFunctor, sign_contig_kernel, vec_sz,
        n_vecs>(exec_q, nelems, arg_p, res_p, depends);
}

template <typename fnT, typename T>
struct SignContigFactory
{
    fnT get()
    {
        if constexpr (!SignOutputType<T>::is_defined) {
            fnT fn = nullptr;
            return fn;
        }
        else {
            fnT fn = sign_contig_impl<T>;
            return fn;
        }
    }
};

template <typename fnT, typename T>
struct SignTypeMapFactory
{
    /*! @brief get typeid for output type of sign(T x) */
    std::enable_if_t<std::is_same<fnT, int>::value, int> get()
    {
        using rT = typename SignOutputType<T>::value_type;
        return td_ns::GetTypeid<rT>{}.get();
    }
};

template <typename argTy, typename resTy, typename IndexerT>
using SignStridedFunctor = elementwise_common::
    UnaryStridedFunctor<argTy, resTy, IndexerT, SignFunctor<argTy, resTy>>;

template <typename T1, typename T2, typename T3>
class sign_strided_kernel;

template <typename argTy>
sycl::event
    sign_strided_impl(sycl::queue &exec_q,
                      std::size_t nelems,
                      int nd,
                      const ssize_t *shape_and_strides,
                      const char *arg_p,
                      ssize_t arg_offset,
                      char *res_p,
                      ssize_t res_offset,
                      const std::vector<sycl::event> &depends,
                      const std::vector<sycl::event> &additional_depends)
{
    return elementwise_common::unary_strided_impl<
        argTy, SignOutputType, SignStridedFunctor, sign_strided_kernel>(
        exec_q, nelems, nd, shape_and_strides, arg_p, arg_offset, res_p,
        res_offset, depends, additional_depends);
}

template <typename fnT, typename T>
struct SignStridedFactory
{
    fnT get()
    {
        if constexpr (!SignOutputType<T>::is_defined) {
            fnT fn = nullptr;
            return fn;
        }
        else {
            fnT fn = sign_strided_impl<T>;
            return fn;
        }
    }
};

} // namespace dpnp::tensor::kernels::sign
