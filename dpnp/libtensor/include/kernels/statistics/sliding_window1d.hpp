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
#include <cmath>
#include <complex>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "ext/common.hpp"
#include "utils/type_utils.hpp"

namespace dpnp::tensor::kernels::sliding_window1d
{
using ext::common::CeilDiv;

namespace detail
{
template <typename SizeT>
SizeT get_global_linear_id(const std::uint32_t wpi,
                           const sycl::nd_item<1> &item)
{
    auto sbgroup = item.get_sub_group();
    const auto sg_loc_id = sbgroup.get_local_linear_id();

    const SizeT sg_base_id = wpi * (item.get_global_linear_id() - sg_loc_id);
    const SizeT id = sg_base_id + sg_loc_id;

    return id;
}

template <typename SizeT>
std::uint32_t get_results_num(const std::uint32_t wpi,
                              const SizeT size,
                              const SizeT global_id,
                              const sycl::nd_item<1> &item)
{
    auto sbgroup = item.get_sub_group();

    const auto sbg_size = sbgroup.get_max_local_range()[0];
    const auto size_ = sycl::sub_sat(size, global_id);
    return std::min(SizeT(wpi), CeilDiv(size_, sbg_size));
}

// whether any lane reads out of a: one value per sub-group, as shuffles need
template <typename SizeT>
bool sub_group_reads_padding(const sycl::sub_group &sbgroup,
                             const SizeT glid,
                             const std::uint32_t results_num,
                             const SizeT sg_size,
                             const SizeT pad,
                             const SizeT a_size,
                             const SizeT v_size)
{
    const bool lane_reads =
        (results_num > 0) &&
        (glid < pad ||
         glid + (results_num - 1) * sg_size + v_size > pad + a_size);
    return sycl::any_of_group(sbgroup, lane_reads);
}

// whether any lane's v is inf or nan, for which 0 * v isn't 0
template <typename T>
bool sub_group_any_non_finite(const sycl::sub_group &sbgroup, const T &v)
{
    if constexpr (dpnp::tensor::type_utils::is_complex_v<T>) {
        return sycl::any_of_group(sbgroup, !(std::isfinite(std::real(v)) &&
                                             std::isfinite(std::imag(v))));
    }
    else if constexpr (std::is_floating_point_v<T>) {
        return sycl::any_of_group(sbgroup, !std::isfinite(v));
    }
    else {
        return false;
    }
}

template <typename Results,
          typename AData,
          typename VData,
          typename Op,
          typename Red,
          typename InA>
void process_block(Results &results,
                   std::uint32_t r_size,
                   AData &a_data,
                   VData &v_data,
                   std::uint32_t block_size,
                   Op op,
                   Red red,
                   InA in_a)
{
    for (std::uint32_t i = 0; i < block_size; ++i) {
        auto v_val = v_data.broadcast(i);
        for (std::uint32_t r = 0; r < r_size; ++r) {
            if (in_a(r, i)) {
                results[r] = red(results[r], op(a_data[r], v_val));
            }
        }
        a_data.advance_left();
    }
}

// if check, skips the zero padding of "full"/"same", as v has an inf or nan
template <typename SizeT,
          typename Results,
          typename AData,
          typename VData,
          typename Op,
          typename Red>
void process_block(Results &results,
                   std::uint32_t r_size,
                   AData &a_data,
                   VData &v_data,
                   std::uint32_t block_size,
                   Op op,
                   Red red,
                   const bool check,
                   const SizeT a_pos,
                   const SizeT a_size)
{
    if (check) {
        const SizeT sg_size = a_data.size_x();
        process_block(
            results, r_size, a_data, v_data, block_size, op, red,
            [a_pos, a_size, sg_size](std::uint32_t r, std::uint32_t i) {
                return a_pos + r * sg_size + i < a_size;
            });
    }
    else {
        process_block(results, r_size, a_data, v_data, block_size, op, red,
                      [](std::uint32_t, std::uint32_t) { return true; });
    }
}
} // namespace detail

template <std::uint32_t WorkPI,
          typename SpanT,
          typename KernelT,
          typename OpT,
          typename RedT,
          typename ResultT,
          template <typename, std::uint32_t> class RegistryDataT,
          template <typename, std::uint32_t> class RegistryWindowT>
class SlidingWindow1dFunctor
{
private:
    const SpanT a;
    const KernelT v;
    const OpT op;
    const RedT red;
    ResultT out;

    static constexpr std::uint32_t default_reg_data_size = 1;
    using SizeT = typename SpanT::size_type;

public:
    SlidingWindow1dFunctor(const SpanT &a_,
                           const KernelT &v_,
                           const OpT &op_,
                           const RedT &red_,
                           ResultT &out_)
        : a(a_), v(v_), op(op_), red(red_), out(out_)
    {
    }

    void operator()(sycl::nd_item<1> item) const
    {
        auto glid = detail::get_global_linear_id<SizeT>(WorkPI, item);

        auto results =
            RegistryDataT<typename ResultT::value_type, WorkPI>(item);
        results.fill(0);

        auto results_num =
            detail::get_results_num<SizeT>(WorkPI, out.size(), glid, item);

        const auto *a_begin = a.begin();
        const auto *a_end = a.end();

        auto sbgroup = item.get_sub_group();

        const auto chunks_count =
            CeilDiv(v.size(), sbgroup.get_max_local_range()[0]);

        const auto *a_ptr = &a.padded_begin()[glid];

        auto _a_load_cond = [a_begin, a_end](auto &&ptr) {
            return ptr >= a_begin && ptr < a_end;
        };

        auto a_data =
            RegistryWindowT<typename SpanT::value_type, WorkPI + 1>(item);
        a_ptr = a_data.load(a_ptr, _a_load_cond, 0);

        const auto *v_ptr = &v.begin()[sbgroup.get_local_linear_id()];
        auto v_size = v.size();

        const SizeT sg_size = sbgroup.get_max_local_range()[0];
        const bool reads_padding = detail::sub_group_reads_padding(
            sbgroup, glid, results_num, sg_size, a.pad(), a.size(), v.size());

        for (std::uint32_t b = 0; b < chunks_count; ++b) {
            auto v_data = RegistryDataT<typename KernelT::value_type,
                                        default_reg_data_size>(item);
            v_ptr = v_data.load(v_ptr, v_data.x() < v_size, 0);

            std::uint32_t chunk_size_ =
                std::min(v_size, SizeT(v_data.total_size()));
            const SizeT a_pos = glid + b * SizeT(v_data.total_size()) - a.pad();
            const bool check =
                reads_padding &&
                detail::sub_group_any_non_finite(sbgroup, v_data.value());
            detail::process_block(results, results_num, a_data, v_data,
                                  chunk_size_, op, red, check, a_pos, a.size());

            if (b != chunks_count - 1) {
                a_ptr = a_data.load_lane(a_data.size_y() - 1, a_ptr,
                                         _a_load_cond, 0);
                v_size -= v_data.total_size();
            }
        }

        auto *const out_ptr = out.begin();
        // auto *const out_end = out.end();

        auto y_start = glid;
        auto y_stop = std::min(y_start + WorkPI * results.size_x(), out.size());
        std::uint32_t i = 0;
        for (std::uint32_t y = y_start; y < y_stop; y += results.size_x()) {
            out_ptr[y] = results[i++];
        }
        // while the code itself seems to be valid, inside correlate
        // kernel it results in memory corruption. Further investigation
        // is needed. SAT-7693
        // corruption results.store(&out_ptr[glid],
        //               [out_end](auto &&ptr) { return ptr < out_end; });
    }
};

template <std::uint32_t WorkPI,
          typename SpanT,
          typename KernelT,
          typename OpT,
          typename RedT,
          typename ResultT,
          template <typename, std::uint32_t> class RegistryDataT,
          template <typename, std::uint32_t> class RegistryWindowT>
class SlidingWindow1dSmallFunctor
{
private:
    const SpanT a;
    const KernelT v;
    const OpT op;
    const RedT red;
    ResultT out;

    static constexpr std::uint32_t default_reg_data_size = 1;
    using SizeT = typename SpanT::size_type;

public:
    SlidingWindow1dSmallFunctor(const SpanT &a_,
                                const KernelT &v_,
                                const OpT &op_,
                                const RedT &red_,
                                ResultT &out_)
        : a(a_), v(v_), op(op_), red(red_), out(out_)
    {
    }

    void operator()(sycl::nd_item<1> item) const
    {
        auto glid = detail::get_global_linear_id<SizeT>(WorkPI, item);

        auto results =
            RegistryDataT<typename ResultT::value_type, WorkPI>(item);
        results.fill(0);

        auto sbgroup = item.get_sub_group();
        auto sg_size = sbgroup.get_max_local_range()[0];

        const std::uint32_t to_read = WorkPI * sg_size + v.size();
        const auto *a_begin = a.begin();

        const auto *a_ptr = &a.padded_begin()[glid];
        const auto *a_end = std::min(a_ptr + to_read, a.end());

        auto _a_load_cond = [a_begin, a_end](auto &&ptr) {
            return ptr >= a_begin && ptr < a_end;
        };

        auto a_data =
            RegistryWindowT<typename SpanT::value_type, WorkPI + 1>(item);
        a_data.load(a_ptr, _a_load_cond, 0);

        const auto *v_ptr = &v.begin()[sbgroup.get_local_linear_id()];
        auto v_size = v.size();

        auto v_data =
            RegistryDataT<typename KernelT::value_type, default_reg_data_size>(
                item);
        v_ptr = v_data.load(v_ptr, v_data.x() < v_size, 0);

        auto results_num =
            detail::get_results_num<SizeT>(WorkPI, out.size(), glid, item);

        const bool reads_padding = detail::sub_group_reads_padding(
            sbgroup, glid, results_num, SizeT(sg_size), a.pad(), a.size(),
            v.size());

        const bool check = reads_padding && detail::sub_group_any_non_finite(
                                                sbgroup, v_data.value());
        detail::process_block(results, results_num, a_data, v_data, v_size, op,
                              red, check, glid - a.pad(), a.size());

        auto *const out_ptr = out.begin();
        // auto *const out_end = out.end();

        auto y_start = glid;
        auto y_stop = std::min(y_start + WorkPI * results.size_x(), out.size());
        std::uint32_t i = 0;
        for (std::uint32_t y = y_start; y < y_stop; y += results.size_x()) {
            out_ptr[y] = results[i++];
        }
        // while the code itself seems to be valid, inside correlate
        // kernel it results in memory corruption. Further investigation
        // is needed. SAT-7693
        // corruption results.store(&out_ptr[glid],
        //               [out_end](auto &&ptr) { return ptr < out_end; });
    }
};
} // namespace dpnp::tensor::kernels::sliding_window1d
