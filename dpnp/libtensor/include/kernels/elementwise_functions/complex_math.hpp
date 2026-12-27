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
constexpr realT pow2(int n)
{
    realT r = realT(1);
    for (; n > 0; --n) {
        r *= realT(2);
    }
    return r;
}

// log(|x + I*y|), without branches, which cost a vectorized CPU kernel more
// than the arithmetic
template <typename realT>
realT log_abs(const realT x, const realT y)
{
#pragma clang fp contract(off)
    using limits = std::numeric_limits<realT>;

    static constexpr int e = limits::max_exponent / 4 * 3;
    static constexpr realT big = pow2<realT>(e);
    static constexpr realT small = realT(1) / big;

    const realT ax = sycl::fabs(x);
    const realT ay = sycl::fabs(y);
    const realT m = sycl::fmax(ax, ay);
    const realT n = sycl::fmin(ax, ay);

    // scale where a square overflows or loses digits
    const realT r2 = x * x + y * y;
    const bool in_range =
        r2 > limits::min() / limits::epsilon() && r2 <= limits::max();
    const bool is_big = m > realT(1);
    const realT k = in_range ? realT(1) : (is_big ? small : big);
    const realT log_k2 =
        in_range ? realT(0) : realT(is_big ? -2 * e : 2 * e) * ln2<realT>;

    const realT mk = m * k;
    const realT nk = n * k;
    const realT m2 = mk * mk;
    const realT n2 = nk * nk;
    const realT u = m2 + n2;

    // u has lost the digits of u - 1, which its rounding error gives back:
    // log(u + err) = log(u) + err to the precision for u around 1
    const realT err =
        ((m2 - u) + n2) + (sycl::fma(mk, mk, -m2) + sycl::fma(nk, nk, -n2));
    const bool near_one = u > realT(0.25) && u < realT(4);
    const realT c = near_one ? err - log_k2 : -log_k2;

    // fmax and fmin drop a NaN, which must stay unless the other part is
    // infinite
    return (std::isnan(r2) && !std::isinf(m)) ? r2 : (sycl::log(u) + c) / 2;
}

// the imaginary part of log(x + I*y); atan2(-0.0, x) can lose the sign on a
// device
template <typename realT>
realT arg(const realT x, const realT y)
{
    return sycl::copysign(sycl::atan2(y, x), y);
}

// sqrt(z) with both parts accurate
template <typename T>
T csqrt(const T &in)
{
    using realT = typename T::value_type;
    using limits = std::numeric_limits<realT>;

    realT x = std::real(in);
    realT y = std::imag(in);

    if (std::isinf(y)) {
        // sqrt(x + I*+-Inf) = Inf + I*+-Inf, for x = NaN too
        return T{limits::infinity(), y};
    }
    if (std::isinf(x)) {
        if (x > realT(0)) {
            // sqrt(+Inf + I*y) = Inf + I*0, sqrt(+Inf + I*NaN) = Inf + I*NaN
            return T{x, std::isnan(y) ? y : sycl::copysign(realT(0), y)};
        }
        // sqrt(-Inf + I*y) = 0 + I*Inf, sqrt(-Inf + I*NaN) = NaN + I*+-Inf
        return T{std::isnan(y) ? y : realT(0), sycl::copysign(x, y)};
    }
    if (x == realT(0) && y == realT(0)) {
        return T{realT(0), y};
    }

    // sqrt(z) = sqrt(z * k^2) / k keeps |z| away from overflow and underflow
    realT inv_k = realT(1);
    const realT m = sycl::fmax(sycl::fabs(x), sycl::fabs(y));
    if (m > limits::max() / 4) [[unlikely]] {
        inv_k = realT(2);
        x /= 4;
        y /= 4;
    }
    else if (m < limits::min() * 4) [[unlikely]] {
        static constexpr realT k = inv_eps<realT>;
        inv_k = realT(1) / k;
        x = (x * k) * k;
        y = (y * k) * k;
    }

    const realT t = sycl::sqrt((sycl::fabs(x) + sycl::hypot(x, y)) / 2);
    const realT u = sycl::fabs(y) / (2 * t);
    if (x >= realT(0)) {
        return T{t * inv_k, sycl::copysign(u * inv_k, y)};
    }
    return T{u * inv_k, sycl::copysign(t * inv_k, y)};
}

// sqrt(2 * (x + I*y)), where x is 1 +- Re(z), so x^2 doesn't underflow unless
// x is 0, and z is not large
template <typename T, typename realT>
T csqrt_2z(const realT x, const realT y)
{
    const realT ay = sycl::fabs(y);
    const realT r = (x == realT(0)) ? ay : sycl::sqrt(x * x + y * y);
    const realT t = sycl::sqrt(sycl::fabs(x) + r);
    const realT u = (t == realT(0)) ? t : ay / t;
    return (x >= realT(0)) ? T{t, sycl::copysign(u, y)}
                           : T{u, sycl::copysign(t, y)};
}

/*
 * W. Kahan, "Branch cuts for complex elementary functions": for finite z
 *   asin(z) = atan2(x, Re(a * b)) + I*asinh(Im(conj(a) * b))
 *   acos(z) = 2*atan2(Re(a), Re(b)) + I*asinh(Im(conj(b) * a))
 * with a = sqrt(1 - z), b = sqrt(1 + z). No sum below cancels.
 */
template <typename T>
T casin_kahan(const T &in)
{
    using realT = typename T::value_type;

    const realT x = std::real(in);
    const realT y = std::imag(in);
    const T a = csqrt_2z<T>(realT(1) - x, -y);
    const T b = csqrt_2z<T>(realT(1) + x, y);

    const realT re = sycl::atan2(2 * x, std::real(a) * std::real(b) -
                                            std::imag(a) * std::imag(b));
    const realT im = sycl::asinh(
        (std::real(a) * std::imag(b) - std::imag(a) * std::real(b)) / 2);
    return T{sycl::copysign(re, x), sycl::copysign(im, y)};
}

template <typename T>
T cacos_kahan(const T &in)
{
    using realT = typename T::value_type;

    const realT x = std::real(in);
    const realT y = std::imag(in);
    const T a = csqrt_2z<T>(realT(1) - x, -y);
    const T b = csqrt_2z<T>(realT(1) + x, y);

    const realT re = 2 * sycl::atan2(std::real(a), std::real(b));
    const realT im = sycl::asinh(
        (std::real(b) * std::imag(a) - std::imag(b) * std::real(a)) / 2);
    return T{re, sycl::copysign(im, -y)};
}

// tanh(z) of a finite z
template <typename T>
T ctanh_finite(const T &in)
{
    using realT = typename T::value_type;

    const realT x = std::real(in);
    const realT y = std::imag(in);
    const realT sin_y = sycl::sin(y);
    const realT cos_y = sycl::cos(y);

    // tanh(x) rounds to 1 above it
    static constexpr realT x_one =
        realT(std::numeric_limits<realT>::digits) / 2;
    realT re, im;
    if (sycl::fabs(x) > x_one) {
        const realT e = sycl::exp(-sycl::fabs(x));
        re = realT(1);
        im = (4 * sin_y * cos_y * e) * e;
    }
    else {
        // |cosh(z)|^2 = sinh(x)^2 + cos(y)^2 doesn't cancel
        const realT sinh_x = sycl::sinh(x);
        const realT sinh2_x = sinh_x * sinh_x;
        const realT d = sinh2_x + cos_y * cos_y;
        re = sinh_x * sycl::sqrt(realT(1) + sinh2_x) / d;
        im = sin_y * cos_y / d;
    }
    return T{sycl::copysign(re, x), (y == realT(0)) ? y : im};
}

template <typename realT>
static constexpr realT q_nan = std::numeric_limits<realT>::quiet_NaN();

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
     * acos(in) = -I*log(2*in) + O(1/in^2), so r_eps = sqrt(1/eps)/2 is where
     * the remainder falls below the precision.
     */
    const realT r_eps = sycl::sqrt(inv_eps<realT>) / 2;
    if (sycl::fabs(x) > r_eps || sycl::fabs(y) > r_eps) {
        sycl_complexT log_in = exprm_ns::log(sycl_complexT(in));

        const realT wx = log_in.real();
        const realT wy = log_in.imag();
        const realT rx = sycl::fabs(wy);

        realT ry = wx + ln2<realT>;
        return T{rx, (sycl::signbit(y)) ? ry : -ry};
    }

    // ordinary cases
    return cacos_kahan(in);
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
     * r_eps = sqrt(1/eps)/2 is where the remainder falls below the precision.
     */
    const realT r_eps = sycl::sqrt(inv_eps<realT>) / 2;
    if (sycl::fabs(x) > r_eps || sycl::fabs(y) > r_eps) {
        sycl_complexT log_in = (sycl::signbit(x))
                                   ? exprm_ns::log(sycl_complexT(-in))
                                   : exprm_ns::log(sycl_complexT(in));
        realT wx = log_in.real() + ln2<realT>;
        realT wy = log_in.imag();

        const realT res_re = sycl::copysign(wx, x);
        const realT res_im = sycl::copysign(wy, y);
        return T{res_re, res_im};
    }

    // ordinary cases
    // asinh(z) = reverse(asin(reverse(z)))
    const T w = casin_kahan(T{y, x});
    return T{std::imag(w), std::real(w)};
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

    const realT ax = sycl::fabs(x);
    const realT ay = sycl::fabs(y);

    /*
     * For large x or y including atanh(+-Inf + I*+-Inf) = 0 + I*+-PI/2
     * The sign of PI/2 depends on the sign of imaginary part of the input.
     *
     * atanh(in) = 1/in + I*+-PI/2 + O(1/in^3), so r_eps = 1/eps is where the
     * imaginary part of 1/in falls below the precision.
     */
    static constexpr realT r_eps = inv_eps<realT>;
    if (ax > r_eps || ay > r_eps) {
        const realT m = sycl::fmax(ax, ay);
        realT res_re = realT(0);
        if (std::isfinite(m)) {
            // Re(1/in) = x / (x^2 + y^2) without overflow
            const realT r = sycl::fmin(ax, ay) / m;
            res_re = ((ax / m) / (realT(1) + r * r)) / m;
        }
        return T{sycl::copysign(res_re, x), sycl::copysign(pio2, y)};
    }

    /*
     * ordinary cases
     *   Re(atanh(in)) = log1p(4*x / ((1 - x)^2 + y^2)) / 4
     *   Im(atanh(in)) = atan2(2*y, (1 - x)*(1 + x) - y^2) / 2
     */
    const realT d = realT(1) - ax;
    realT res_re;
    if (d == realT(0) && ay < std::numeric_limits<realT>::epsilon()) {
        // y^2 can underflow
        res_re = (ln2<realT> - sycl::log(ay)) / 2;
    }
    else {
        res_re = sycl::log1p(4 * ax / (d * d + ay * ay)) / 4;
    }
    const realT res_im = sycl::atan2(2 * ay, d * (realT(1) + ax) - ay * ay) / 2;
    return T{sycl::copysign(res_re, x), sycl::copysign(res_im, y)};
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
