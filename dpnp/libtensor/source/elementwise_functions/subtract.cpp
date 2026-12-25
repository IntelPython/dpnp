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
/// This file defines functions of dpnp.libtensor._tensor_elementwise_impl
/// extension, specifically functions for elementwise operations.
//===---------------------------------------------------------------------===//

#include <vector>

#include <sycl/sycl.hpp>

#include "dpnp4pybind11.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "elementwise_functions.hpp"
#include "subtract.hpp"
#include "utils/type_dispatch.hpp"
#include "utils/type_dispatch_building.hpp"

#include "kernels/elementwise_functions/common.hpp"
#include "kernels/elementwise_functions/common_inplace.hpp"
#include "kernels/elementwise_functions/subtract.hpp"

namespace dpnp::tensor::py_internal
{

namespace py = pybind11;
namespace td_ns = dpnp::tensor::type_dispatch;

namespace ew_cmn_ns = dpnp::tensor::kernels::elementwise_common;
using ew_cmn_ns::binary_contig_impl_fn_ptr_t;
using ew_cmn_ns::binary_contig_matrix_contig_row_broadcast_impl_fn_ptr_t;
using ew_cmn_ns::binary_contig_row_contig_matrix_broadcast_impl_fn_ptr_t;
using ew_cmn_ns::binary_strided_impl_fn_ptr_t;

using ew_cmn_ns::binary_inplace_col_matrix_broadcast_impl_fn_ptr_t;
using ew_cmn_ns::binary_inplace_contig_impl_fn_ptr_t;
using ew_cmn_ns::binary_inplace_row_matrix_broadcast_impl_fn_ptr_t;
using ew_cmn_ns::binary_inplace_strided_impl_fn_ptr_t;

// B23: ===== SUBTRACT (x1, x2)
namespace impl
{
namespace subtract_fn_ns = dpnp::tensor::kernels::subtract;

static binary_contig_impl_fn_ptr_t
    subtract_contig_dispatch_table[td_ns::num_types][td_ns::num_types];

static int subtract_output_id_table[td_ns::num_types][td_ns::num_types];
static int subtract_inplace_output_id_table[td_ns::num_types][td_ns::num_types];

static binary_strided_impl_fn_ptr_t
    subtract_strided_dispatch_table[td_ns::num_types][td_ns::num_types];

// sub(matrix, row)
static binary_contig_matrix_contig_row_broadcast_impl_fn_ptr_t
    subtract_contig_matrix_contig_row_broadcast_dispatch_table
        [td_ns::num_types][td_ns::num_types];

// sub(row, matrix)
static binary_contig_row_contig_matrix_broadcast_impl_fn_ptr_t
    subtract_contig_row_contig_matrix_broadcast_dispatch_table
        [td_ns::num_types][td_ns::num_types];

static binary_inplace_contig_impl_fn_ptr_t
    subtract_inplace_contig_dispatch_table[td_ns::num_types][td_ns::num_types];
static binary_inplace_strided_impl_fn_ptr_t
    subtract_inplace_strided_dispatch_table[td_ns::num_types][td_ns::num_types];
static binary_inplace_row_matrix_broadcast_impl_fn_ptr_t
    subtract_inplace_row_matrix_dispatch_table[td_ns::num_types]
                                              [td_ns::num_types];
static binary_inplace_col_matrix_broadcast_impl_fn_ptr_t
    subtract_inplace_col_matrix_dispatch_table[td_ns::num_types]
                                              [td_ns::num_types];

void populate_subtract_dispatch_tables(void)
{
    using namespace td_ns;
    namespace fn_ns = subtract_fn_ns;

    // which input types are supported, and what is the type of the result
    using fn_ns::SubtractTypeMapFactory;
    DispatchTableBuilder<int, SubtractTypeMapFactory, num_types> dtb1;
    dtb1.populate_dispatch_table(subtract_output_id_table);

    // function pointers for operation on general strided arrays
    using fn_ns::SubtractStridedFactory;
    DispatchTableBuilder<binary_strided_impl_fn_ptr_t, SubtractStridedFactory,
                         num_types>
        dtb2;
    dtb2.populate_dispatch_table(subtract_strided_dispatch_table);

    // function pointers for operation on contiguous inputs and output
    using fn_ns::SubtractContigFactory;
    DispatchTableBuilder<binary_contig_impl_fn_ptr_t, SubtractContigFactory,
                         num_types>
        dtb3;
    dtb3.populate_dispatch_table(subtract_contig_dispatch_table);

    // function pointers for operation on contiguous matrix, contiguous row
    // with contiguous matrix output
    using fn_ns::SubtractContigMatrixContigRowBroadcastFactory;
    DispatchTableBuilder<
        binary_contig_matrix_contig_row_broadcast_impl_fn_ptr_t,
        SubtractContigMatrixContigRowBroadcastFactory, num_types>
        dtb4;
    dtb4.populate_dispatch_table(
        subtract_contig_matrix_contig_row_broadcast_dispatch_table);

    // function pointers for operation on contiguous row, contiguous matrix
    // with contiguous matrix output
    using fn_ns::SubtractContigRowContigMatrixBroadcastFactory;
    DispatchTableBuilder<
        binary_contig_row_contig_matrix_broadcast_impl_fn_ptr_t,
        SubtractContigRowContigMatrixBroadcastFactory, num_types>
        dtb5;
    dtb5.populate_dispatch_table(
        subtract_contig_row_contig_matrix_broadcast_dispatch_table);

    // function pointers for inplace operation on general strided arrays
    using fn_ns::SubtractInplaceStridedFactory;
    DispatchTableBuilder<binary_inplace_strided_impl_fn_ptr_t,
                         SubtractInplaceStridedFactory, num_types>
        dtb6;
    dtb6.populate_dispatch_table(subtract_inplace_strided_dispatch_table);

    // function pointers for inplace operation on contiguous inputs and output
    using fn_ns::SubtractInplaceContigFactory;
    DispatchTableBuilder<binary_inplace_contig_impl_fn_ptr_t,
                         SubtractInplaceContigFactory, num_types>
        dtb7;
    dtb7.populate_dispatch_table(subtract_inplace_contig_dispatch_table);

    // function pointers for inplace operation on contiguous matrix
    // and contiguous row
    using fn_ns::SubtractInplaceRowMatrixBroadcastFactory;
    DispatchTableBuilder<binary_inplace_row_matrix_broadcast_impl_fn_ptr_t,
                         SubtractInplaceRowMatrixBroadcastFactory, num_types>
        dtb8;
    dtb8.populate_dispatch_table(subtract_inplace_row_matrix_dispatch_table);

    // function pointers for the in-place c-contig matrix and column
    // broadcast operation
    using fn_ns::SubtractInplaceColMatrixBroadcastFactory;
    DispatchTableBuilder<binary_inplace_col_matrix_broadcast_impl_fn_ptr_t,
                         SubtractInplaceColMatrixBroadcastFactory, num_types>
        dtb10;
    dtb10.populate_dispatch_table(subtract_inplace_col_matrix_dispatch_table);

    // which types are supported by the in-place kernels
    using fn_ns::SubtractInplaceTypeMapFactory;
    DispatchTableBuilder<int, SubtractInplaceTypeMapFactory, num_types> dtb9;
    dtb9.populate_dispatch_table(subtract_inplace_output_id_table);
};

} // namespace impl

void init_subtract(py::module_ m)
{
    using arrayT = dpnp::tensor::usm_ndarray;
    using event_vecT = std::vector<sycl::event>;
    {
        impl::populate_subtract_dispatch_tables();
        using impl::subtract_contig_dispatch_table;
        using impl::subtract_contig_matrix_contig_row_broadcast_dispatch_table;
        using impl::subtract_contig_row_contig_matrix_broadcast_dispatch_table;
        using impl::subtract_output_id_table;
        using impl::subtract_strided_dispatch_table;

        auto subtract_pyapi = [&](const arrayT &src1, const arrayT &src2,
                                  const arrayT &dst, sycl::queue &exec_q,
                                  const event_vecT &depends = {}) {
            return py_binary_ufunc(
                src1, src2, dst, exec_q, depends, subtract_output_id_table,
                // function pointers to handle operation on contiguous
                // arrays (pointers may be nullptr)
                subtract_contig_dispatch_table,
                // function pointers to handle operation on strided arrays
                // (most general case)
                subtract_strided_dispatch_table,
                // function pointers to handle operation of c-contig matrix
                // and c-contig row with broadcasting (may be nullptr)
                subtract_contig_matrix_contig_row_broadcast_dispatch_table,
                // function pointers to handle operation of c-contig matrix
                // and c-contig row with broadcasting (may be nullptr)
                subtract_contig_row_contig_matrix_broadcast_dispatch_table);
        };
        auto subtract_result_type_pyapi = [&](const py::dtype &dtype1,
                                              const py::dtype &dtype2) {
            return py_binary_ufunc_result_type(dtype1, dtype2,
                                               subtract_output_id_table);
        };
        m.def("_subtract", subtract_pyapi, "", py::arg("src1"), py::arg("src2"),
              py::arg("dst"), py::arg("sycl_queue"),
              py::arg("depends") = py::list());
        m.def("_subtract_result_type", subtract_result_type_pyapi, "");

        using impl::subtract_inplace_col_matrix_dispatch_table;
        using impl::subtract_inplace_contig_dispatch_table;
        using impl::subtract_inplace_output_id_table;
        using impl::subtract_inplace_row_matrix_dispatch_table;
        using impl::subtract_inplace_strided_dispatch_table;

        auto subtract_inplace_pyapi = [&](const arrayT &src, const arrayT &dst,
                                          sycl::queue &exec_q,
                                          const event_vecT &depends = {}) {
            return py_binary_inplace_ufunc(
                src, dst, exec_q, depends, subtract_inplace_output_id_table,
                // function pointers to handle inplace operation on
                // contiguous arrays (pointers may be nullptr)
                subtract_inplace_contig_dispatch_table,
                // function pointers to handle inplace operation on strided
                // arrays (most general case)
                subtract_inplace_strided_dispatch_table,
                // function pointers to handle inplace operation on
                // c-contig matrix with c-contig row with broadcasting
                // (may be nullptr)
                subtract_inplace_row_matrix_dispatch_table,
                // function pointers to handle inplace operation on
                // c-contig matrix with c-contig column with broadcasting
                // (may be nullptr)
                subtract_inplace_col_matrix_dispatch_table);
        };
        m.def("_subtract_inplace", subtract_inplace_pyapi, "", py::arg("lhs"),
              py::arg("rhs"), py::arg("sycl_queue"),
              py::arg("depends") = py::list());
    }
}

} // namespace dpnp::tensor::py_internal
