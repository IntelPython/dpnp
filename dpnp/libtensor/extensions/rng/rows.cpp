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

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "dpnp4pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "common.hpp"
#include "distributions.hpp"
#include "kernels/rows.hpp"

// dpnp tensor headers
#include "utils/memory_overlap.hpp"
#include "utils/output_validation.hpp"
#include "utils/type_dispatch.hpp"

namespace dpnp::extensions::rng
{
namespace py = pybind11;
namespace td_ns = dpnp::tensor::type_dispatch;

namespace
{
static sample_dispatch_table_t permutation_keys_dispatch_table;

int type_id_of(const dpnp::tensor::usm_ndarray &arr)
{
    auto array_types = td_ns::usm_ndarray_types();
    return array_types.typenum_to_lookup_id(arr.get_typenum());
}

void check_engine_id(const int engine)
{
    if (engine < 0 || engine >= rng_ns::num_engines) {
        throw py::value_error("Unknown engine " + std::to_string(engine) + ".");
    }
}

rng_ns::EngineState make_state(const std::vector<std::uint64_t> &seed,
                               const std::uint64_t counter_lo,
                               const std::uint64_t counter_hi)
{
    if (seed.size() > rng_ns::max_seed_words) {
        throw py::value_error("The seed has too many words.");
    }
    rng_ns::EngineState state{};
    for (std::size_t i = 0; i < seed.size(); ++i) {
        state.seed[i] = seed[i];
    }
    state.counter_lo = counter_lo;
    state.counter_hi = counter_hi;
    return state;
}

// Checks an input array: C-contiguous, on a queue compatible with exec_q,
// and not overlapping the result
void check_input(sycl::queue &exec_q,
                 const dpnp::tensor::usm_ndarray &arr,
                 const dpnp::tensor::usm_ndarray &result,
                 const std::string &name)
{
    if (!arr.is_c_contiguous()) {
        throw py::value_error(name + " is not c-contiguous.");
    }
    if (!dpnp::utils::queues_are_compatible(exec_q, {arr.get_queue()})) {
        throw py::value_error(
            "Execution queue is not compatible with allocation queue.");
    }
    auto const &overlap = dpnp::tensor::overlap::MemoryOverlap();
    if (overlap(arr, result)) {
        throw py::value_error(name + " and the result overlap in memory.");
    }
}

void check_result(sycl::queue &exec_q, const dpnp::tensor::usm_ndarray &result)
{
    dpnp::tensor::validation::CheckWritable::throw_if_not_writable(result);
    if (!dpnp::utils::queues_are_compatible(exec_q, {result.get_queue()})) {
        throw py::value_error(
            "Execution queue is not compatible with allocation queue.");
    }
    if (!result.is_c_contiguous()) {
        throw py::value_error("The result array is not c-contiguous.");
    }
    if (type_id_of(result) != td_ns::GetTypeid<std::int64_t>{}.get()) {
        throw py::value_error("The result array must be of int64 type.");
    }
}

template <typename EngineTraitsT, typename T>
sycl::event submit_permutation(sycl::queue &exec_q,
                               const rng_ns::EngineState &state,
                               const char *keys,
                               const unsigned idx_bits,
                               const std::size_t row_len,
                               char *out,
                               const std::size_t n,
                               const std::vector<sycl::event> &depends)
{
    const std::size_t n_wi =
        rng_ns::num_work_items<EngineTraitsT>(n, rng_ns::Layout::strided);
    return exec_q.submit([&](sycl::handler &cgh) {
        cgh.depends_on(depends);
        using Kernel = rng_ns::PermutationFromKeysFunctor<EngineTraitsT, T>;
        cgh.parallel_for<Kernel>(
            sycl::range<1>(n_wi),
            Kernel(state, reinterpret_cast<const T *>(keys), idx_bits, row_len,
                   reinterpret_cast<std::int64_t *>(out), n, n_wi));
    });
}

template <typename T>
sycl::event dispatch_permutation(const int engine,
                                 sycl::queue &exec_q,
                                 const rng_ns::EngineState &state,
                                 const char *keys,
                                 const unsigned idx_bits,
                                 const std::size_t row_len,
                                 char *out,
                                 const std::size_t n,
                                 const std::vector<sycl::event> &depends)
{
    switch (static_cast<rng_ns::engine_id>(engine)) {
    case rng_ns::engine_id::philox4x32x10:
        return submit_permutation<rng_ns::Philox4x32x10, T>(
            exec_q, state, keys, idx_bits, row_len, out, n, depends);
    case rng_ns::engine_id::pcg64dxsm:
        return submit_permutation<rng_ns::PCG64DXSM, T>(
            exec_q, state, keys, idx_bits, row_len, out, n, depends);
    default:
        return submit_permutation<rng_ns::MRG32k3a, T>(
            exec_q, state, keys, idx_bits, row_len, out, n, depends);
    }
}

// params: the sorted keys (uint32 or uint64, of the size of the result),
// the number of index bits and the row length
std::pair<sycl::event, sycl::event>
    py_permutation_from_keys(sycl::queue &exec_q,
                             const int engine,
                             const std::vector<std::uint64_t> &seed,
                             const std::uint64_t counter_lo,
                             const std::uint64_t counter_hi,
                             const py::sequence &params,
                             const dpnp::tensor::usm_ndarray &result,
                             const std::vector<sycl::event> &depends)
{
    check_engine_id(engine);
    check_result(exec_q, result);
    const py::tuple params_tuple(params);
    if (params_tuple.size() != 3) {
        throw py::value_error("Expected 3 parameters.");
    }
    auto keys = py::cast<dpnp::tensor::usm_ndarray>(params_tuple[0]);
    const unsigned idx_bits = py::cast<unsigned>(params_tuple[1]);
    const std::size_t row_len = py::cast<std::size_t>(params_tuple[2]);
    check_input(exec_q, keys, result, "The keys");

    const std::size_t n = result.get_size();
    if (keys.get_size() != n) {
        throw py::value_error("The keys must have the size of the result.");
    }
    if (n != 0 && (row_len == 0 || n % row_len != 0)) {
        throw py::value_error("The row length must divide the result size.");
    }

    const int key_type = type_id_of(keys);
    const bool is32 = key_type == td_ns::GetTypeid<std::uint32_t>{}.get();
    const bool is64 = key_type == td_ns::GetTypeid<std::uint64_t>{}.get();
    if (!is32 && !is64) {
        throw py::value_error("The keys must be of uint32 or uint64 type.");
    }
    if (idx_bits >= (is32 ? 32u : 64u)) {
        throw py::value_error("Too many index bits for the key type.");
    }
    if (n == 0) {
        return std::make_pair(sycl::event{}, sycl::event{});
    }

    const rng_ns::EngineState state = make_state(seed, counter_lo, counter_hi);
    const sycl::event ev =
        is32 ? dispatch_permutation<std::uint32_t>(
                   engine, exec_q, state, keys.get_data(), idx_bits, row_len,
                   result.get_data(), n, depends)
             : dispatch_permutation<std::uint64_t>(
                   engine, exec_q, state, keys.get_data(), idx_bits, row_len,
                   result.get_data(), n, depends);
    // only the arrays, as any other object takes a host task holding the GIL
    const sycl::event args_ev =
        dpnp::utils::keep_args_alive(exec_q, {result, keys}, {ev});
    return std::make_pair(args_ev, ev);
}
} // namespace

void init_rows(py::module_ m)
{
    def_sampler<rng_ns::PermutationKeySampler, RawTypes>(
        m, "_permutation_keys",
        "Fill the result with the sort keys of random permutations of rows "
        "of row_len elements, the raw output with the bits under mask "
        "replaced by the index in the row",
        permutation_keys_dispatch_table);

    m.def("_permutation_from_keys", &py_permutation_from_keys,
          "Fill the int64 result with the permutations of rows given by "
          "their sorted keys, putting runs of equal random bits in random "
          "order",
          py::arg("sycl_queue"), py::arg("engine"), py::arg("seed"),
          py::arg("counter_lo"), py::arg("counter_hi"), py::arg("params"),
          py::arg("result"), py::arg("depends") = py::list());
}
} // namespace dpnp::extensions::rng
