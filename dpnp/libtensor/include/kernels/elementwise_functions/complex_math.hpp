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
/// This file defines complex math functions.
//===----------------------------------------------------------------------===//

#pragma once

#include <cmath>
#include <complex>
#include <limits>

#include <sycl/sycl.hpp>

#include "sycl_complex.hpp" // for exprm_ns

namespace dpnp::tensor::kernels::complex_math
{
template <typename realT>
static constexpr realT ln2 = 0.6931471805599453094172321214581765L;

template <typename realT>
static constexpr realT pi = 3.1415926535897932384626433832795029L;

template <typename realT>
static constexpr realT inv_eps =
    realT(1) / std::numeric_limits<realT>::epsilon();

template <typename realT>
static constexpr realT q_nan = std::numeric_limits<realT>::quiet_NaN();

// log(z) without the overflow of log(abs(z)) in exprm_ns::log for |z|
// above the largest finite value, and accurate for |z| just above 1
template <typename T>
T clog(const T &in)
{
    using realT = typename T::value_type;

    const realT x = std::real(in);
    const realT y = std::imag(in);
    const realT angle = sycl::atan2(y, x);

    if (std::isinf(x) || std::isinf(y)) {
        return T{std::numeric_limits<realT>::infinity(), angle};
    }
    if (std::isnan(x) || std::isnan(y)) {
        return T{q_nan<realT>, q_nan<realT>};
    }

    const realT hi = sycl::fmax(sycl::fabs(x), sycl::fabs(y));
    const realT lo = sycl::fmin(sycl::fabs(x), sycl::fabs(y));
    if (hi == realT(0)) {
        return T{-std::numeric_limits<realT>::infinity(), angle};
    }
    if (hi < realT(1)) {
        return T{sycl::log(sycl::hypot(hi, lo)), angle};
    }
    const realT r = lo / hi;
    return T{sycl::log(hi) + sycl::log1p(r * r) / realT(2), angle};
}

// cosh(z) of a finite z. cosh(x) overflows before cosh(x) * cos(y) does, so
// exp(|x|) is taken as the product of its halves there, and y == 0 avoids
// the inf * 0 that makes NaN of the imaginary part in exprm_ns::cosh
template <typename T>
T ccosh_finite(const T &in)
{
    using realT = typename T::value_type;

    const realT x = std::real(in);
    const realT y = std::imag(in);
    if (y == realT(0)) {
        return T{sycl::cosh(x), x * y};
    }

    const realT ch = sycl::cosh(x);
    if (sycl::isfinite(ch)) {
        return T{ch * sycl::cos(y), sycl::sinh(x) * sycl::sin(y)};
    }
    // cosh(x) == sinh(|x|) == exp(|x|) / 2 in the working precision
    const realT h = sycl::exp(sycl::fabs(x) / realT(2));
    const realT re = (h * (sycl::cos(y) / realT(2))) * h;
    const realT im = (h * (sycl::sin(y) / realT(2))) * h;
    return T{re, sycl::copysign(realT(1), x) * im};
}

// sinh(z) of a finite z, computed as ccosh_finite
template <typename T>
T csinh_finite(const T &in)
{
    using realT = typename T::value_type;

    const realT x = std::real(in);
    const realT y = std::imag(in);
    if (y == realT(0)) {
        return T{sycl::sinh(x), y};
    }

    const realT ch = sycl::cosh(x);
    if (sycl::isfinite(ch)) {
        return T{sycl::sinh(x) * sycl::cos(y), ch * sycl::sin(y)};
    }
    const realT h = sycl::exp(sycl::fabs(x) / realT(2));
    const realT re = (h * (sycl::cos(y) / realT(2))) * h;
    const realT im = (h * (sycl::sin(y) / realT(2))) * h;
    return T{sycl::copysign(realT(1), x) * re, im};
}

// cos(z) == cosh(I * z) of a finite z
template <typename T>
T ccos_finite(const T &in)
{
    return ccosh_finite(T{-std::imag(in), std::real(in)});
}

// sin(z) == -I * sinh(I * z) of a finite z
template <typename T>
T csin_finite(const T &in)
{
    const T w = csinh_finite(T{-std::imag(in), std::real(in)});
    return T{std::imag(w), -std::real(w)};
}

template <typename T>
T cacos(const T &in)
{
    using realT = typename T::value_type;
    using sycl_complexT = exprm_ns::complex<realT>;

    const realT x = std::real(in);
    const realT y = std::imag(in);

    if (std::isnan(x)) {
        // acos(NaN + I*+-Inf) = NaN + I*-+Inf
        if (std::isinf(y)) {
            return T{q_nan<realT>, -y};
        }

        // all other cases involving NaN return NaN + I*NaN
        return T{q_nan<realT>, q_nan<realT>};
    }

    if (std::isnan(y)) {
        // acos(+-Inf + I*NaN) = NaN + I*opt(-)Inf
        if (std::isinf(x)) {
            return T{q_nan<realT>, -std::numeric_limits<realT>::infinity()};
        }

        // acos(0 + I*NaN) = PI/2 + I*NaN with inexact
        if (x == realT(0)) {
            static constexpr realT pio2 = pi<realT> / realT(2); // PI/2
            return T{pio2, q_nan<realT>};
        }

        // all other cases involving NaN return NaN + I*NaN
        return T{q_nan<realT>, q_nan<realT>};
    }

    /*
     * For large x or y including acos(+-Inf + I*+-Inf).
     * exprm_ns::acos(x) is based on calculating log(x + sqrt(x^2 - 1)),
     * so r_eps = sqrt(1/eps)/2 is appropriate precision loss point.
     */
    const realT r_eps = sycl::sqrt(inv_eps<realT>) / 2;
    if (sycl::fabs(x) > r_eps || sycl::fabs(y) > r_eps) {
        const T log_in = clog(in);

        const realT wx = std::real(log_in);
        const realT wy = std::imag(log_in);
        const realT rx = sycl::fabs(wy);

        realT ry = wx + ln2<realT>;
        return T{rx, (sycl::signbit(y)) ? ry : -ry};
    }

    // ordinary cases
    return exprm_ns::acos(sycl_complexT(in)); // sycl::acos(in);
}

template <typename T>
T casinh(const T &in)
{
    using realT = typename T::value_type;
    using sycl_complexT = exprm_ns::complex<realT>;

    const realT x = std::real(in);
    const realT y = std::imag(in);

    if (std::isnan(x)) {
        // asinh(NaN + I*+-Inf) = opt(+-)Inf + I*NaN
        if (std::isinf(y)) {
            return T{y, q_nan<realT>};
        }
        // asinh(NaN + I*0) = NaN + I*0
        if (y == realT(0)) {
            return T{q_nan<realT>, y};
        }
        // all other cases involving NaN return NaN + I*NaN
        return T{q_nan<realT>, q_nan<realT>};
    }

    if (std::isnan(y)) {
        // asinh(+-Inf + I*NaN) = +-Inf + I*NaN
        if (std::isinf(x)) {
            return T{x, q_nan<realT>};
        }
        // all other cases involving NaN return NaN + I*NaN
        return T{q_nan<realT>, q_nan<realT>};
    }

    /*
     * For large x or y including asinh(+-Inf + I*+-Inf)
     * asinh(in) = sign(x)*log(sign(x)*in) + O(1/in^2)   as in -> infinity
     * The above formula works for the imaginary part as well, because
     * Im(asinh(in)) = sign(x)*atan2(sign(x)*y, fabs(x)) + O(y/in^3)
     * as in -> infinity, uniformly in y.
     *
     * exprm_ns::asinh(x) is based on calculating log(x + sqrt(x^2 + 1)),
     * so r_eps = sqrt(1/eps)/2 is appropriate precision loss point.
     */
    const realT r_eps = sycl::sqrt(inv_eps<realT>) / 2;
    if (sycl::fabs(x) > r_eps || sycl::fabs(y) > r_eps) {
        const T log_in = (sycl::signbit(x)) ? clog(T(-in)) : clog(in);
        realT wx = std::real(log_in) + ln2<realT>;
        realT wy = std::imag(log_in);

        const realT res_re = sycl::copysign(wx, x);
        const realT res_im = sycl::copysign(wy, y);
        return T{res_re, res_im};
    }

    // ordinary cases
    return exprm_ns::asinh(sycl_complexT(in));
}

template <typename T>
T casin(const T &in)
{
    /*
     * casin(z) = reverse(casinh(reverse(z))),
     * where reverse(x + I*y) = y + I*x = I*conj(z)
     */

    // reverse(z): swap real and imaginary parts
    T reversed{std::imag(in), std::real(in)};

    // compute asinh of reversed input
    T w = casinh(reversed);

    // reverse result back: swap real and imaginary parts
    return T{std::imag(w), std::real(w)};
}

template <typename T>
T catanh(const T &in)
{
    using realT = typename T::value_type;

    static constexpr realT pio2 = pi<realT> / realT(2); // PI/2

    const realT x = std::real(in);
    const realT y = std::imag(in);

    if (std::isnan(x)) {
        // atanh(NaN + I*+-Inf) = sign(NaN)*0 + I*+-PI/2
        if (std::isinf(y)) {
            const realT res_re = sycl::copysign(realT(0), x);
            const realT res_im = sycl::copysign(pio2, y);
            return T{res_re, res_im};
        }

        // all other cases involving NaN return NaN + I*NaN
        return T{q_nan<realT>, q_nan<realT>};
    }

    if (std::isnan(y)) {
        // atanh(+-Inf + I*NaN) = +-0 + I*NaN
        if (std::isinf(x)) {
            const realT res_re = sycl::copysign(realT(0), x);
            return T{res_re, q_nan<realT>};
        }

        // atanh(+-0 + I*NaN) = +-0 + I*NaN
        if (x == realT(0)) {
            return T{x, q_nan<realT>};
        }

        // all other cases involving NaN return NaN + I*NaN
        return T{q_nan<realT>, q_nan<realT>};
    }

    /*
     * For large x or y including atanh(+-Inf + I*+-Inf) = 0 + I*+-PI/2
     * The sign of PI/2 depends on the sign of imaginary part of the input.
     *
     * exprm_ns::atanh(x) is based on calculating log((1 + x) / (1 - x)) / 2,
     * so r_eps = 1/eps is appropriate precision loss point.
     */
    static constexpr realT r_eps = inv_eps<realT>;
    if (sycl::fabs(x) > r_eps || sycl::fabs(y) > r_eps) {
        const realT res_re = realT(0);
        const realT res_im = sycl::copysign(pio2, y);
        return T{res_re, res_im};
    }

    // ordinary cases
    return exprm_ns::atanh(exprm_ns::complex<realT>(in));
}

template <typename T>
T catan(const T &in)
{
    /*
     * catan(z) = reverse(catanh(reverse(z))),
     * where reverse(x + I*y) = y + I*x = I*conj(z)
     */

    // reverse(z): swap real and imaginary parts
    T reversed{std::imag(in), std::real(in)};

    // compute atanh of reversed input
    T w = catanh(reversed);

    // reverse result back: swap real and imaginary parts
    return T{std::imag(w), std::real(w)};
}
} // namespace dpnp::tensor::kernels::complex_math
