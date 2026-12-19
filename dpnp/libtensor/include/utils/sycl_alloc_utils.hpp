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
///
/// \file
/// This file defines CIndexer_array, and CIndexer_vector classes, as well
/// iteration space simplifiers.
//===----------------------------------------------------------------------===//

#pragma once

#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "dpctl4pybind11.hpp"

namespace dpnp::tensor::alloc_utils
{
template <typename T>
class usm_host_allocator : public sycl::usm_allocator<T, sycl::usm::alloc::host>
{
public:
    using baseT = sycl::usm_allocator<T, sycl::usm::alloc::host>;
    using baseT::baseT;

    template <typename U>
    struct rebind
    {
        typedef usm_host_allocator<U> other;
    };

    void deallocate(T *ptr, std::size_t n)
    {
        try {
            baseT::deallocate(ptr, n);
        } catch (const std::exception &e) {
            std::cerr
                << "Exception caught in `usm_host_allocator::deallocate`: "
                << e.what() << std::endl;
        }
    }
};

template <typename T>
void sycl_free_noexcept(T *ptr, const sycl::context &ctx) noexcept
{
    try {
        sycl::free(ptr, ctx);
    } catch (const std::exception &e) {
        std::cerr << "Call to sycl::free caught exception: " << e.what()
                  << std::endl;
    }
}

template <typename T>
void sycl_free_noexcept(T *ptr, const sycl::queue &q) noexcept
{
    sycl_free_noexcept(ptr, q.get_context());
}

class USMDeleter
{
private:
    sycl::context ctx_;

public:
    USMDeleter(const sycl::queue &q) : ctx_(q.get_context()) {}
    USMDeleter(const sycl::context &ctx) : ctx_(ctx) {}

    template <typename T>
    void operator()(T *ptr) const
    {
        sycl_free_noexcept(ptr, ctx_);
    }
};

template <typename T>
std::unique_ptr<T, USMDeleter>
    smart_malloc(std::size_t count,
                 const sycl::queue &q,
                 sycl::usm::alloc kind,
                 const sycl::property_list &propList = {})
{
    T *ptr = sycl::malloc<T>(count, q, kind, propList);
    if (nullptr == ptr) {
        throw std::runtime_error("Unable to allocate device_memory");
    }

    auto usm_deleter = USMDeleter(q);
    return std::unique_ptr<T, USMDeleter>(ptr, usm_deleter);
}

template <typename T>
std::unique_ptr<T, USMDeleter>
    smart_malloc_device(std::size_t count,
                        const sycl::queue &q,
                        const sycl::property_list &propList = {})
{
    return smart_malloc<T>(count, q, sycl::usm::alloc::device, propList);
}

template <typename T>
std::unique_ptr<T, USMDeleter>
    smart_malloc_shared(std::size_t count,
                        const sycl::queue &q,
                        const sycl::property_list &propList = {})
{
    return smart_malloc<T>(count, q, sycl::usm::alloc::shared, propList);
}

template <typename T>
std::unique_ptr<T, USMDeleter>
    smart_malloc_host(std::size_t count,
                      const sycl::queue &q,
                      const sycl::property_list &propList = {})
{
    return smart_malloc<T>(count, q, sycl::usm::alloc::host, propList);
}

namespace detail
{
template <typename T>
struct valid_smart_ptr : public std::false_type
{
};

template <typename ValT, typename DeleterT>
struct valid_smart_ptr<std::unique_ptr<ValT, DeleterT> &>
    : public std::is_same<DeleterT, USMDeleter>
{
};

template <typename ValT, typename DeleterT>
struct valid_smart_ptr<std::unique_ptr<ValT, DeleterT>>
    : public std::is_same<DeleterT, USMDeleter>
{
};

// base case
template <typename... Rest>
struct all_valid_smart_ptrs
{
    static constexpr bool value = true;
};

template <typename Arg, typename... RestArgs>
struct all_valid_smart_ptrs<Arg, RestArgs...>
{
    static constexpr bool value = valid_smart_ptr<Arg>::value &&
                                  (all_valid_smart_ptrs<RestArgs...>::value);
};
} // end of namespace detail

/*!
 * @brief Keep `objs` alive until the work covered by `depends` completes.
 *
 * `objs` are moved into a release deferred with `dpctl::utils::defer_release`,
 * which destroys them with the GIL held once that work is done. Unlike a
 * `host_task`, the release may free USM. Returns the event of the empty kernel
 * the release waits for.
 */
template <typename... Ts>
sycl::event async_release(sycl::queue &exec_q,
                          const std::vector<sycl::event> &depends,
                          Ts &&...objs)
{
    static_assert(sizeof...(Ts) > 0,
                  "async_release requires at least one object to release");

    using held_t = std::tuple<std::decay_t<Ts>...>;
    std::unique_ptr<held_t> held;

    sycl::event marker_ev;
    try {
        held = std::make_unique<held_t>(std::forward<Ts>(objs)...);
        marker_ev = ::dpctl::utils::defer_release(
            exec_q, depends, [](void *p) { delete static_cast<held_t *>(p); },
            held.get());
    } catch (...) {
        // what is held, or the caller's objects if they could not be held, is
        // destroyed on unwinding, so the work using it must be done first
        sycl::event::wait(depends);
        throw;
    }

    // the deferred release owns what is held now
    held.release();

    return marker_ev;
}

/*!
 * @brief Free the USM allocations owned by `unique_pointers` once the work
 * covered by `depends` completes, taking ownership from them.
 *
 * Returns the event of the empty kernel the free waits for, see
 * `async_release`.
 */
template <typename... UniquePtrTs>
sycl::event async_smart_free(sycl::queue &exec_q,
                             const std::vector<sycl::event> &depends,
                             UniquePtrTs &&...unique_pointers)
{
    static constexpr std::size_t n = sizeof...(UniquePtrTs);
    static_assert(
        n > 0, "async_smart_free requires at least one smart pointer argument");

    static_assert(
        detail::all_valid_smart_ptrs<UniquePtrTs...>::value,
        "async_smart_free requires unique_ptr created with smart_malloc");

    return async_release(exec_q, depends, std::move(unique_pointers)...);
}

/*!
 * @brief When destroyed by a thrown exception, waits for the event `ev` refers
 * to, so that the work it covers is done before the memory it uses is freed.
 *
 * `ev` is the last of a chain of kernels, each depending on the one before,
 * and is updated by the caller as it submits them. Temporaries declared before
 * the guard are freed after the wait. A function submitting such a chain thus
 * leaves no work queued when it throws, which keeps the guards of its callers
 * correct.
 */
class wait_on_throw
{
public:
    explicit wait_on_throw(sycl::event &ev)
        : ev_(ev), n_uncaught_(std::uncaught_exceptions())
    {
    }
    wait_on_throw(const wait_on_throw &) = delete;
    wait_on_throw &operator=(const wait_on_throw &) = delete;

    ~wait_on_throw()
    {
        if (std::uncaught_exceptions() > n_uncaught_) {
            try {
                ev_.wait();
            } catch (...) {
            }
        }
    }

private:
    sycl::event &ev_;
    int n_uncaught_;
};
} // namespace dpnp::tensor::alloc_utils
