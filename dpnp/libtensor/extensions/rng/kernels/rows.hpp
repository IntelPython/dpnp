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

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "distributions.hpp"
#include "engines.hpp"
#include "sample.hpp"

namespace dpnp::kernels::rng
{
// The permutations of rows of `row_len` elements from their sorted keys
// (see PermutationKeySampler): the index of each element is the low
// `idx_bits` bits of its key, and the elements of a row whose random bits
// above are equal are put in a uniformly random order, so that every
// permutation of a row is equally likely. The rows are drawn in the strided
// layout of the engine, over all their elements, and the work-item owning
// the first element of a run of equal random bits shuffles the run.
template <typename EngineTraitsT, typename T>
class PermutationFromKeysFunctor
{
private:
    EngineState state_;
    const T *keys_ = nullptr;
    unsigned idx_bits_ = 0;
    std::size_t row_len_ = 0;
    std::int64_t *out_ = nullptr;
    std::size_t n_ = 0;
    std::size_t n_wi_ = 0;

public:
    PermutationFromKeysFunctor(const EngineState &state,
                               const T *keys,
                               const unsigned idx_bits,
                               const std::size_t row_len,
                               std::int64_t *out,
                               const std::size_t n,
                               const std::size_t n_wi)
        : state_(state), keys_(keys), idx_bits_(idx_bits), row_len_(row_len),
          out_(out), n_(n), n_wi_(n_wi)
    {
    }

    void operator()(sycl::id<1> id) const
    {
        const std::size_t w = id[0];
        if (w >= n_wi_) {
            return;
        }
        const T mask = (T(1) << idx_bits_) - 1;
        auto bg = EngineTraitsT::make(state_, w);

        for (std::size_t i = w; i < n_; i += n_wi_) {
            const T hi = keys_[i] >> idx_bits_;
            const std::size_t row_start = i - i % row_len_;
            if ((i > row_start) && ((keys_[i - 1] >> idx_bits_) == hi)) {
                // written by the work-item owning the start of the run
                continue;
            }
            const std::size_t row_end = row_start + row_len_;
            std::size_t e = i + 1;
            while ((e < row_end) && ((keys_[e] >> idx_bits_) == hi)) {
                ++e;
            }
            for (std::size_t t = i; t < e; ++t) {
                out_[t] = static_cast<std::int64_t>(keys_[t] & mask);
            }
            // Fisher-Yates over the run
            for (std::size_t t = e - i - 1; t > 0; --t) {
                const std::size_t j = bounded_uint64(bg, t);
                const std::int64_t tmp = out_[i + t];
                out_[i + t] = out_[i + j];
                out_[i + j] = tmp;
            }
        }
    }
};

// Multinomial samples, one row of `d` counts for each of the `rows` rows,
// by NumPy's conditional binomials: category j takes a binomial of the
// trials left with probability p[j] over the probability left. Row r takes
// its trials from n[r] and its probabilities from row r % p_rows of
// `pvals`. With `qvals`, `pvals` holds the conditional probabilities and
// `qvals` their complements, both taken by the host in double precision.
// The rows are drawn in the strided layout of the engine.
template <typename EngineTraitsT, typename T>
class MultinomialFunctor
{
private:
    EngineState state_;
    Param<std::int64_t> n_;
    const T *pvals_ = nullptr;
    const T *qvals_ = nullptr;
    std::size_t p_rows_ = 0;
    std::size_t d_ = 0;
    std::int64_t *out_ = nullptr;
    std::size_t rows_ = 0;
    std::size_t n_wi_ = 0;

    // NaN is kept
    static T clip_to_unit(const T x)
    {
        return (x < T(0)) ? T(0) : ((x > T(1)) ? T(1) : x);
    }

public:
    MultinomialFunctor(const EngineState &state,
                       const Param<std::int64_t> &n,
                       const T *pvals,
                       const T *qvals,
                       const std::size_t p_rows,
                       const std::size_t d,
                       std::int64_t *out,
                       const std::size_t rows,
                       const std::size_t n_wi)
        : state_(state), n_(n), pvals_(pvals), qvals_(qvals), p_rows_(p_rows),
          d_(d), out_(out), rows_(rows), n_wi_(n_wi)
    {
    }

    void operator()(sycl::id<1> id) const
    {
        const std::size_t w = id[0];
        if (w >= n_wi_) {
            return;
        }
        auto bg = EngineTraitsT::make(state_, w);

        for (std::size_t r = w; r < rows_; r += n_wi_) {
            // modulo 2**64, as an invalid n on the device gives the smallest
            // int64 from binomial()
            std::uint64_t left =
                static_cast<std::uint64_t>(n_[ElementIndex<true>{r}]);
            const std::size_t p_off = (r % p_rows_) * d_;
            const T *pv = pvals_ + p_off;
            std::int64_t *o = out_ + r * d_;
            T remaining = T(1);
            for (std::size_t j = 0; j + 1 < d_; ++j) {
                const T pj = pv[j];
                T prob = pj;
                T q;
                if (qvals_) {
                    q = qvals_[p_off + j];
                }
                else {
                    prob = T(0);
                    q = T(1);
                    if (remaining > T(0)) {
                        // 1 - prob would lose a complement next to 0 to the
                        // rounding of prob
                        prob = clip_to_unit(pj / remaining);
                        q = clip_to_unit((remaining - pj) / remaining);
                    }
                    remaining -= pj;
                }
                const std::int64_t x =
                    binomial<T>(bg, static_cast<std::int64_t>(left), prob, q);
                o[j] = x;
                left -= static_cast<std::uint64_t>(x);
            }
            o[d_ - 1] = static_cast<std::int64_t>(left);
        }
    }
};
} // namespace dpnp::kernels::rng
