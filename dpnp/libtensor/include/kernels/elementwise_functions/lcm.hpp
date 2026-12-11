//*****************************************************************************
// Copyright (c) 2024, Intel Corporation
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

#include <type_traits>

#include <sycl/sycl.hpp>

#include "utils/math_utils.hpp"

namespace dpnp::tensor::kernels::lcm
{
template <typename argT1, typename argT2, typename resT>
struct LcmFunctor
{
    using supports_sg_loadstore = typename std::true_type;
    using supports_vec = typename std::false_type;

    resT operator()(const argT1 &in1, const argT2 &in2) const
    {
        static_assert(std::is_same_v<argT1, argT2>,
                      "Input types are expected to be the same");

        if (in1 == 0 || in2 == 0)
            return 0;

        // Unsigned, at least unsigned int wide: the product wraps as in NumPy.
        // IGC miscompiles the signed forms on Intel GPUs at -O2+:
        // https://jira.devtools.intel.com/browse/GSD-14629
        using uT =
            std::common_type_t<std::make_unsigned_t<argT1>, unsigned int>;
        const uT q =
            static_cast<uT>(in1 / dpnp::tensor::math_utils::gcd(in1, in2));
        uT res = q * static_cast<uT>(in2);
        if constexpr (std::is_signed_v<argT1>) {
            if ((in1 < 0) != (in2 < 0)) {
                res = uT(0) - res;
            }
        }
        return static_cast<resT>(res);
    }
};
} // namespace dpnp::tensor::kernels::lcm
