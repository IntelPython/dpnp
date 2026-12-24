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
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

namespace dpnp::kernels::rng
{
// The index of an output element, at which a sampler reads its
// parameters. Only a launch with a repeating parameter array is Cyclic, so
// that the others read their arrays without the period test.
template <bool Cyclic>
struct ElementIndex
{
    std::size_t value;
};

// A distribution parameter: one value for every sample, a C-contiguous
// array holding one value per sample, or, with a nonzero `period`, a
// C-contiguous array of `period` values repeating along the samples, as a
// parameter broadcast along the leading dimensions of the result does.
template <typename T>
struct Param
{
    const T *ptr = nullptr;
    T value{};
    std::size_t period = 0;

    template <bool Cyclic>
    T operator[](const ElementIndex<Cyclic> i) const
    {
        if (!ptr) {
            return value;
        }
        if constexpr (Cyclic) {
            // the modulo only for a repeating array, as the vectorizer
            // otherwise computes it for every element
            return period ? ptr[i.value % period] : ptr[i.value];
        }
        else {
            return ptr[i.value];
        }
    }
};

// Standard normal variates by the Box-Muller transform. The second value
// of each pair is cached, so one instance must live for the whole run of a
// work-item.
template <typename T>
class StandardNormal
{
private:
    T cached_{};
    bool has_cached_ = false;

public:
    // always_inline: built with oneMKL 2026.3, standard_cauchy otherwise calls
    // it out of line, 4-6x slower on the OpenCL CPU (internal MKLD-20590)
    template <typename BitGenT>
    __attribute__((always_inline)) T operator()(BitGenT &bg)
    {
        if (has_cached_) {
            has_cached_ = false;
            return cached_;
        }

        // u1 is on (0, 1], so the logarithm is always finite. In float, it
        // takes a whole 32-bit word, at the midpoints of 2**-32 steps, so
        // that |z| reaches 6.76 rather than the 5.77 of 24 random bits. The
        // cast rounds the top 128 words to 2**32, so u1 is kept below 1,
        // where both values of the pair would be 0. A select rather than
        // fmin, which makes the CPU compiler emit the engine rounds twice.
        T u1;
        if constexpr (std::is_same_v<T, float>) {
            const float w = static_cast<float>(bg.next_uint32());
            u1 = (w < 0x1p32f) ? (w + 0.5f) * 0x1p-32f : 0x1.fffffep-1f;
        }
        else {
            u1 = T(1) - bg.template next_uniform<T>();
        }
        const T u2 = bg.template next_uniform<T>();

        const T r = sycl::sqrt(T(-2) * sycl::log(u1));
        const T phi = T(2) * u2;

        cached_ = r * sycl::cospi(phi);
        has_cached_ = true;
        return r * sycl::sinpi(phi);
    }
};

// NumPy's "inv" method; 1 - u is on (0, 1], so the result is finite
template <typename T, typename BitGenT>
T standard_exponential(BitGenT &bg)
{
    return -sycl::log1p(-bg.template next_uniform<T>());
}

// Marsaglia and Tsang for shape > 1, and a rejection method built on the
// exponential distribution for shape < 1, as in NumPy's
// random_standard_gamma()
template <typename T, typename BitGenT>
T standard_gamma(BitGenT &bg, StandardNormal<T> &normal, const T shape)
{
    if (shape == T(1)) {
        return standard_exponential<T>(bg);
    }
    else if (shape == T(0)) {
        return T(0);
    }
    else if (!(shape > T(0))) {
        // invalid, and for a shape just below zero every draw would be
        // rejected
        return std::numeric_limits<T>::quiet_NaN();
    }
    else if (shape < T(1)) {
        for (;;) {
            const T U = bg.template next_uniform<T>();
            const T V = standard_exponential<T>(bg);
            if (U <= T(1) - shape) {
                const T X = sycl::pow(U, T(1) / shape);
                if (X <= V) {
                    return X;
                }
            }
            else {
                const T Y = -sycl::log((T(1) - U) / shape);
                const T X = sycl::pow(T(1) - shape + shape * Y, T(1) / shape);
                if (X <= (V + Y)) {
                    return X;
                }
            }
        }
    }

    const T b = shape - T(1) / T(3);
    const T c = T(1) / sycl::sqrt(T(9) * b);
    for (;;) {
        T X, V;
        do {
            X = normal(bg);
            V = T(1) + c * X;
        } while (V <= T(0));

        V = V * V * V;
        const T U = bg.template next_uniform<T>();
        if (U < T(1) - T(0.0331) * (X * X) * (X * X)) {
            return b * V;
        }
        // log(0) is fine here
        if (sycl::log(U) < T(0.5) * X * X + b * (T(1) - V + sycl::log(V))) {
            return b * V;
        }
    }
}

// Johnk's algorithm when both parameters are at most one, and a ratio of
// gamma variates otherwise, as in NumPy's random_beta()
template <typename T, typename BitGenT>
T beta(BitGenT &bg, StandardNormal<T> &normal, const T a, const T b)
{
    if (!(a > T(0)) || !(b > T(0))) {
        // invalid input, which Johnk's algorithm would reject forever
        return std::numeric_limits<T>::quiet_NaN();
    }
    if ((a <= T(1)) && (b <= T(1))) {
        // Below this threshold the result is 0 or 1 with overwhelming
        // probability, so a single uniform draw decides which. NumPy's
        // threshold is zero in float, where log(U) / a overflows below
        // about 5e-38 and the logarithms below would give NaN.
        constexpr T tiny_threshold =
            std::is_same_v<T, float> ? T(1e-37) : static_cast<T>(3e-103);
        if (a < tiny_threshold && b < tiny_threshold) {
            const T U = bg.template next_uniform<T>();
            // (a + b) * U would be subnormal, which some devices flush
            return static_cast<T>(U < a / (a + b));
        }

        for (;;) {
            const T U = bg.template next_uniform<T>();
            const T V = bg.template next_uniform<T>();
            const T X = sycl::pow(U, T(1) / a);
            const T Y = sycl::pow(V, T(1) / b);
            const T XpY = X + Y;
            // reject if both U and V are 0
            if ((XpY <= T(1)) && (U + V > T(0))) {
                T res;

                // NumPy tests X > 0 and Y > 0 here. Devices that flush
                // subnormals to zero can see a subnormal X as positive
                // while X + Y flushes to zero, so require normal values.
                constexpr T min_normal = std::numeric_limits<T>::min();
                if ((X >= min_normal) && (Y >= min_normal)) {
                    res = X / XpY;
                }
                // log(U) / a can be -inf for a tiny a in float, and the
                // difference of the logarithms below NaN
                else if (V == T(0)) {
                    res = T(1);
                }
                else if (U == T(0)) {
                    res = T(0);
                }
                else {
                    // X or Y underflowed, so work with logarithms
                    const T logX = sycl::log(U) / a;
                    const T logY = sycl::log(V) / b;
                    const T delta = logX - logY;
                    if (delta > T(0)) {
                        res = sycl::exp(-sycl::log1p(sycl::exp(-delta)));
                    }
                    else {
                        res = sycl::exp(delta - sycl::log1p(sycl::exp(delta)));
                    }
                }

                // Division and exp need not be correctly rounded on the
                // device, and can land an ulp above 1; NaN is kept
                return (res > T(1)) ? T(1) : res;
            }
        }
    }

    const T Ga = standard_gamma<T>(bg, normal, a);
    const T Gb = standard_gamma<T>(bg, normal, b);
    // as above; this is Ga / Ga when Gb underflows
    T res = Ga / (Ga + Gb);
    if (sycl::isinf(Ga + Gb)) {
        // the sum of two large finite draws overflows; halving is exact
        res = (Ga * T(0.5)) / (Ga * T(0.5) + Gb * T(0.5));
    }
    return (res > T(1)) ? T(1) : res;
}

template <typename T, typename BitGenT>
T chisquare(BitGenT &bg, StandardNormal<T> &normal, const T df)
{
    return T(2) * standard_gamma<T>(bg, normal, df / T(2));
}

template <typename T, typename BitGenT>
T standard_cauchy(BitGenT &bg, StandardNormal<T> &normal)
{
    const T num = normal(bg);
    return num / normal(bg);
}

template <typename T, typename BitGenT>
T standard_t(BitGenT &bg, StandardNormal<T> &normal, const T df)
{
    const T num = normal(bg);
    const T denom = standard_gamma<T>(bg, normal, df / T(2));
    return sycl::sqrt(df / T(2)) * num / sycl::sqrt(denom);
}

template <typename T, typename BitGenT>
T f(BitGenT &bg, StandardNormal<T> &normal, const T dfnum, const T dfden)
{
    // dividing each by its own degrees of freedom first keeps large ones
    // from overflowing
    const T num = chisquare<T>(bg, normal, dfnum) / dfnum;
    return num / (chisquare<T>(bg, normal, dfden) / dfden);
}

template <typename T, typename BitGenT>
T laplace(BitGenT &bg, const T loc, const T scale)
{
    for (;;) {
        const T U = bg.template next_uniform<T>();
        if (U >= T(0.5)) {
            return loc - scale * sycl::log(T(2) - U - U);
        }
        else if (U > T(0)) {
            return loc + scale * sycl::log(U + U);
        }
        // reject U == 0
    }
}

template <typename T, typename BitGenT>
T gumbel(BitGenT &bg, const T loc, const T scale)
{
    for (;;) {
        const T U = T(1) - bg.template next_uniform<T>();
        if (U < T(1)) {
            return loc - scale * sycl::log(-sycl::log(U));
        }
        // reject U == 1
    }
}

template <typename T, typename BitGenT>
T logistic(BitGenT &bg, const T loc, const T scale)
{
    for (;;) {
        const T U = bg.template next_uniform<T>();
        if (U > T(0)) {
            return loc + scale * sycl::log(U / (T(1) - U));
        }
        // reject U == 0
    }
}

// NumPy's random_wald() takes X = mean*(1 - 2/(1 + sqrt(1 + 4*scale/Y))),
// which cancels to 0 for large Y. This is the same value as
// mean/(sqrt(t) + sqrt(t + 1))**2 with t = Y/(4*scale), which doesn't
// overflow for a large scale and gives mean for an infinite one, as NumPy.
// Y = mean * n**2 isn't formed, since it overflows for a large mean, and
// neither is mean / r**2 where the square overflows.
template <typename T, typename BitGenT>
T wald(BitGenT &bg, StandardNormal<T> &normal, const T mean, const T scale)
{
    const T n = normal(bg);
    const T nn = n * n;
    const T ratio = mean / scale;
    // n == 0 gives X = mean, also when the ratio overflows
    const T t =
        (nn > T(0) || sycl::isnan(ratio)) ? ratio * (nn * T(0.25)) : T(0);
    const T r = sycl::sqrt(t) + sycl::sqrt(t + T(1));
    const T rr = r * r;
    // X / mean, which is at most 1
    T x_mean;
    T X;
    if (rr >= T(1) / std::numeric_limits<T>::min()) {
        // mean / r**2 = (scale / n**2) * q**2 with q = 2 / (1 + sqrt(1 + 1/t))
        // rounding to 1, and X / mean is too small to change the acceptance
        x_mean = T(0);
        X = scale / nn;
    }
    else {
        // a NaN parameter takes this branch
        x_mean = T(1) / rr;
        X = mean * x_mean;
    }
    if (sycl::isinf(mean)) {
        // as NumPy, rather than the limit scale / n**2
        X = std::numeric_limits<T>::quiet_NaN();
    }
    const T U = bg.template next_uniform<T>();
    // U <= mean / (mean + X), where mean + X can overflow
    if (U + U * x_mean <= T(1)) {
        return X;
    }
    return mean * (mean / X);
}

template <typename T, typename BitGenT>
T triangular(BitGenT &bg, const T left, const T mode, const T right)
{
    const T base = right - left;
    const T leftbase = mode - left;

    // NumPy's leftbase * base and rightbase * base overflow or underflow
    // for large or small finite parameters, so scale by base last; NumPy's
    // U <= leftbase / base is compared without a division, so that only
    // the chosen side takes one
    const T U = bg.template next_uniform<T>();
    const bool on_left = (U * base <= leftbase);
    const T side = on_left ? leftbase : right - mode;
    const T W = on_left ? U : T(1) - U;
    const T dist = base * sycl::sqrt(W * (side / base));
    const T result = on_left ? left + dist : right - dist;
    // an infinite base gives NaN here, as NumPy's products do, except for
    // an infinite left with a finite right above mode, where they give
    // -inf and the ratio here is inf / inf
    constexpr T inf = std::numeric_limits<T>::infinity();
    return (left == -inf && mode < right && right < inf) ? left : result;
}

// Best and Fisher's algorithm, with the fallbacks of NumPy's
// random_vonmises() for very small and very large kappa
template <typename T, typename BitGenT>
T vonmises(BitGenT &bg, StandardNormal<T> &normal, const T mu, const T kappa)
{
    constexpr T pi = T(3.141592653589793238462643383279502884L);

    if (sycl::isnan(kappa)) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    if (kappa < T(1e-8)) {
        // the distribution is uniform on the circle
        return pi * (T(2) * bg.template next_uniform<T>() - T(1));
    }

    // adding pi to wrap would round the angle to a multiple of ulp(pi),
    // which in float takes small angles to 0
    auto wrap = [](const T angle) {
        if (sycl::fabs(angle) <= pi) {
            return angle;
        }
        const T mod = sycl::fmod(sycl::fabs(angle) + pi, T(2) * pi) - pi;
        return (angle < T(0)) ? -mod : mod;
    };

    // s and s - 1, which for large kappa is close to 0: W is then close to
    // 1, so 1 - W, s - W and the angle are computed without cancellation
    T s, sm1;
    if (kappa < T(1e-5)) {
        // as in NumPy, whose form of rho is zero in double precision until
        // 1.4e-8
        s = T(1) / kappa + kappa;
        sm1 = s - T(1);
    }
    else if (kappa <= T(1e6)) {
        // rho = (r - sqrt(2 r)) / (2 kappa), without the cancellation which
        // makes it zero in single precision for kappa below about 4e-4,
        // where every draw would be rejected
        const T q = sycl::sqrt(T(1) + T(4) * kappa * kappa);
        const T r = T(1) + q;
        const T sqrt_2r = sycl::sqrt(T(2) * r);
        const T rho = T(2) * kappa / (r + sqrt_2r);
        // 1 - rho, with 2 kappa - q = -1 / (2 kappa + q) for large kappa
        const T one_m_rho =
            (rho < T(0.5))
                ? T(1) - rho
                : (sqrt_2r - T(1) - T(1) / (T(2) * kappa + q)) / (T(2) * kappa);
        s = (T(1) + rho * rho) / (T(2) * rho);
        sm1 = one_m_rho * one_m_rho / (T(2) * rho);
    }
    else {
        // a wrapped normal approximates the distribution for large kappa;
        // NumPy's one turn is exact up to 3 pi and keeps an infinite mu's
        // inf, and the fmod wrap takes what is still outside [-pi, pi]
        T result = mu + sycl::sqrt(T(1) / kappa) * normal(bg);
        if (result < -pi) {
            result += T(2) * pi;
        }
        if (result > pi) {
            result -= T(2) * pi;
        }
        return sycl::isinf(result) ? result : wrap(result);
    }

    // W = (1 + s Z) / (s + Z) for Z = cos(pi U), through 1 - W =
    // (s - 1)(1 - Z) / (s + Z) and s - W = (s - 1)(s + 1) / (s + Z), with
    // 1 - Z = 2 sin(pi U / 2)**2 and s + Z = s - 1 + 2 cos(pi U / 2)**2
    T one_m_W;
    for (;;) {
        const T U = bg.template next_uniform<T>();
        const T sin_half = sycl::sinpi(U / T(2));
        const T cos_half = sycl::cospi(U / T(2));
        const T s_p_Z = sm1 + T(2) * cos_half * cos_half;
        one_m_W = sm1 * T(2) * sin_half * sin_half / s_p_Z;
        const T Y = kappa * sm1 * (s + T(1)) / s_p_Z;
        const T V = bg.template next_uniform<T>();
        // V == 0 is fine: Y >= 0 always accepts and Y < 0 always rejects
        if ((Y * (T(2) - Y) - V >= T(0)) ||
            (sycl::log(Y / V) + T(1) - Y >= T(0))) {
            break;
        }
    }

    // acos(W) = 2 asin(sqrt((1 - W) / 2)), accurate for W close to 1
    const T U = bg.template next_uniform<T>();
    T result = T(2) * sycl::asin(sycl::sqrt(sycl::fmin(one_m_W / T(2), T(1))));
    if (U < T(0.5)) {
        result = -result;
    }
    return wrap(result + mu);
}
} // namespace dpnp::kernels::rng
