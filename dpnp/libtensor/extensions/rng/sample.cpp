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

#include "common.hpp"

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
void check_engine(const int engine)
{
    if (engine < 0 || engine >= rng_ns::num_engines) {
        throw py::value_error("Unknown engine " + std::to_string(engine) + ".");
    }
}

ParamArg to_param_arg(const std::size_t pos,
                      sycl::queue &exec_q,
                      const py::handle &param,
                      const dpnp::tensor::usm_ndarray &result)
{
    if (!py::isinstance<dpnp::tensor::usm_ndarray>(param)) {
        return {nullptr, -1, py::reinterpret_borrow<py::object>(param), 0};
    }

    auto arr = py::reinterpret_borrow<dpnp::tensor::usm_ndarray>(param);
    const std::string name = "Parameter array " + std::to_string(pos);

    const std::size_t size = arr.get_size();
    const std::size_t result_size = result.get_size();
    if (size == 0 ? result_size != 0 : result_size % size != 0) {
        throw py::value_error(
            name + " must have a size dividing the size of the result.");
    }
    if (!arr.is_c_contiguous()) {
        throw py::value_error(name + " is not c-contiguous.");
    }
    if (!dpnp::utils::queues_are_compatible(exec_q, {arr.get_queue()})) {
        throw py::value_error(
            "Execution queue is not compatible with allocation queue.");
    }

    // a work-item reads element i % period of a parameter and writes element
    // i of the result, so only an exact alias is safe
    auto const &overlap = dpnp::tensor::overlap::MemoryOverlap();
    auto const &same_logical_tensors =
        dpnp::tensor::overlap::SameLogicalTensors();
    if (overlap(arr, result) && !same_logical_tensors(arr, result)) {
        throw py::value_error(name + " and the result overlap in memory.");
    }

    auto array_types = td_ns::usm_ndarray_types();
    const int type_id = array_types.typenum_to_lookup_id(arr.get_typenum());
    const std::size_t period = (size == result_size) ? 0 : size;
    return {arr.get_data(), type_id, py::none(), period};
}
} // namespace

sample_fn_ptr_t lookup_sampler(const sample_dispatch_table_t &table,
                               const int engine,
                               const dpnp::tensor::usm_ndarray &result)
{
    check_engine(engine);

    auto array_types = td_ns::usm_ndarray_types();
    const int result_type_id =
        array_types.typenum_to_lookup_id(result.get_typenum());
    const sample_fn_ptr_t fn = table[engine][result_type_id];

    if (fn == nullptr) {
        throw std::runtime_error("Type of given array is not supported");
    }
    return fn;
}

std::pair<sycl::event, sycl::event>
    py_sample(sycl::queue &exec_q,
              const std::vector<std::uint64_t> &seed,
              const std::uint64_t counter_lo,
              const std::uint64_t counter_hi,
              const py::sequence &params,
              const dpnp::tensor::usm_ndarray &result,
              const std::vector<sycl::event> &depends,
              const sample_fn_ptr_t fn)
{
    dpnp::tensor::validation::CheckWritable::throw_if_not_writable(result);

    if (!dpnp::utils::queues_are_compatible(exec_q, {result.get_queue()})) {
        throw py::value_error(
            "Execution queue is not compatible with allocation queue.");
    }

    if (!result.is_c_contiguous()) {
        throw py::value_error("The result array is not c-contiguous.");
    }

    if (seed.size() > rng_ns::max_seed_words) {
        throw py::value_error("The seed has too many words.");
    }

    const py::tuple params_tuple(params);
    std::vector<ParamArg> param_args;
    param_args.reserve(params_tuple.size());
    // the array parameters, the only ones the kernel reads after the call
    std::vector<py::object> arrays;
    for (std::size_t i = 0; i < params_tuple.size(); ++i) {
        param_args.push_back(to_param_arg(i, exec_q, params_tuple[i], result));
        if (param_args.back().data != nullptr) {
            arrays.emplace_back(params_tuple[i]);
        }
    }
    // the most any sampler takes, checked before anything is submitted
    constexpr std::size_t max_array_params = 3;
    if (arrays.size() > max_array_params) {
        throw py::value_error("Too many parameter arrays.");
    }

    rng_ns::EngineState state{};
    for (std::size_t i = 0; i < seed.size(); ++i) {
        state.seed[i] = seed[i];
    }
    state.counter_lo = counter_lo;
    state.counter_hi = counter_hi;

    auto array_types = td_ns::usm_ndarray_types();
    const int result_type_id =
        array_types.typenum_to_lookup_id(result.get_typenum());
    const std::size_t nelems = result.get_size();

    // checks the parameters, and submits nothing when there is nothing to
    // sample
    sycl::event sample_ev = fn(exec_q, state, nelems, result_type_id,
                               result.get_data(), param_args, depends);
    if (nelems == 0) {
        return std::make_pair(sycl::event{}, sycl::event{});
    }

    // Keep only the arrays alive: the kernel has copies of the scalars, and
    // any object other than an array takes a second host task, which holds
    // the GIL. keep_args_alive takes a list of a size fixed at compile time.
    using dpnp::utils::keep_args_alive;
    sycl::event args_ev;
    switch (arrays.size()) {
    case 0:
        args_ev = keep_args_alive(exec_q, {result}, {sample_ev});
        break;
    case 1:
        args_ev = keep_args_alive(exec_q, {result, arrays[0]}, {sample_ev});
        break;
    case 2:
        args_ev = keep_args_alive(exec_q, {result, arrays[0], arrays[1]},
                                  {sample_ev});
        break;
    default:
        args_ev = keep_args_alive(
            exec_q, {result, arrays[0], arrays[1], arrays[2]}, {sample_ev});
        break;
    }

    return std::make_pair(args_ev, sample_ev);
}
} // namespace dpnp::extensions::rng
