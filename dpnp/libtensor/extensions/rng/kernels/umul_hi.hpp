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

#include <cstdint>

#include <sycl/sycl.hpp>

namespace dpnp::kernels::rng
{
// The full 64-bit product of two 32-bit values
inline std::uint64_t umul_wide(const std::uint32_t a, const std::uint32_t b)
{
    return (static_cast<std::uint64_t>(sycl::mul_hi(a, b)) << 32) |
           static_cast<std::uint64_t>(a * b);
}

// The high 64 bits of the 128-bit product a * b, from 32-bit halves.
// sycl::mul_hi of 64-bit values is not used: IGC 2.41 and 2.42 get it wrong
// when one operand is a compile-time constant (fixed in IGC 2.43.1). Remove
// once the oldest supported driver has the fix:
// https://github.com/intel/intel-graphics-compiler/issues/479
// The halves are not multiplied in 64 bits either: LLVM folds that back into
// a 64-bit mul_hi, which the SPIR-V translator emits as OpUMulExtended until
// this fix, and the OpenCL CPU runtime 2026.22 can't compile that:
// https://github.com/KhronosGroup/SPIRV-LLVM-Translator/pull/4269
inline std::uint64_t umul_hi(const std::uint64_t a, const std::uint64_t b)
{
    const std::uint32_t a_lo = static_cast<std::uint32_t>(a);
    const std::uint32_t a_hi = static_cast<std::uint32_t>(a >> 32);
    const std::uint32_t b_lo = static_cast<std::uint32_t>(b);
    const std::uint32_t b_hi = static_cast<std::uint32_t>(b >> 32);

    const std::uint64_t lo_lo = umul_wide(a_lo, b_lo);
    const std::uint64_t hi_lo = umul_wide(a_hi, b_lo);
    const std::uint64_t lo_hi = umul_wide(a_lo, b_hi);

    // the carry out of the low 64 bits
    const std::uint64_t mid =
        (lo_lo >> 32) + (hi_lo & 0xffffffffULL) + (lo_hi & 0xffffffffULL);
    return umul_wide(a_hi, b_hi) + (hi_lo >> 32) + (lo_hi >> 32) + (mid >> 32);
}
} // namespace dpnp::kernels::rng
