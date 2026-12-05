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
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "umul_hi.hpp"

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
    template <typename BitGenT>
    T operator()(BitGenT &bg)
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

// Cheng's algorithm BB, for 1 < min(a, b) and max(a, b) < 2**24
template <typename T, typename BitGenT>
T beta_cheng_bb(BitGenT &bg, const T aa, const T bb)
{
    constexpr T ln4 = T(1.38629436111989061883);
    constexpr T one_p_ln5 = T(2.60943791243410037460);

    const T a = sycl::fmin(aa, bb);
    const T b = sycl::fmax(aa, bb);
    const T alpha = a + b;
    // (alpha - 2) / (2ab - alpha), without its cancellation for a and b
    // close to 1
    const T am1 = a - T(1);
    const T bm1 = b - T(1);
    const T beta = sycl::sqrt((am1 + bm1) / (T(2) * am1 * bm1 + am1 + bm1));
    const T gamma = a + T(1) / beta;

    // |v| <= 37 as beta <= 1, so that w = a*exp(v) is finite
    T w;
    for (;;) {
        const T u1 = bg.template next_open_uniform<T>();
        const T u2 = bg.template next_open_uniform<T>();
        const T v = beta * sycl::log(u1 / (T(1) - u1));
        // a - w, which for large a is a small difference of large terms
        const T amw = -a * sycl::expm1(v);
        w = a - amw;
        const T z = u1 * u1 * u2;
        const T r = gamma * v - ln4;
        const T s = amw + r;
        if (s + one_p_ln5 >= T(5) * z) {
            break;
        }
        const T t = sycl::log(z);
        if (s > t) {
            break;
        }
        // alpha*log(alpha/(b + w)), with alpha - (b + w) = a - w; its log
        // of a ratio close to 1 would lose all precision for large alpha
        if (r + alpha * sycl::log1p(amw / (b + w)) >= t) {
            break;
        }
    }
    return (aa == a) ? w / (b + w) : b / (b + w);
}

// Cheng's algorithm BC, for min(a, b) <= 1 < max(a, b) < 2**24.
//
// With v = log(u1/(1 - u1))/a and w = b*exp(v), the test and the result
// are written in e = exp(-v) as alpha*log(alpha/(a*e + b)) and
// a*e/(a*e + b), which for v > 0 neither overflow nor, for large b,
// cancel.
template <typename T, typename BitGenT>
T beta_cheng_bc(BitGenT &bg, const T aa, const T bb)
{
    constexpr T ln4 = T(1.38629436111989061883);

    const T a = sycl::fmin(aa, bb);
    const T b = sycl::fmax(aa, bb);
    const T alpha = a + b;
    const T beta = T(1) / a;
    const T delta = T(1) + b - a;
    const T k1 =
        delta * (T(0.0138889) + T(0.0416667) * a) / (b * beta - T(0.777778));
    const T k2 = T(0.25) + (T(0.5) + T(0.25) / delta) * a;

    T e, X;
    for (;;) {
        const T u1 = bg.template next_open_uniform<T>();
        const T u2 = bg.template next_open_uniform<T>();
        T z;
        bool accept = false;
        if (u1 < T(0.5)) {
            const T y = u1 * u2;
            z = u1 * y;
            if (T(0.25) * u2 + z - y >= k1) {
                continue;
            }
        }
        else {
            z = u1 * u1 * u2;
            accept = (z <= T(0.25));
            if (!accept && (z >= k2)) {
                continue;
            }
        }
        const T v = beta * sycl::log(u1 / (T(1) - u1));
        e = sycl::exp(-v);
        X = a * e + b;
        if (accept) {
            break;
        }
        // X overflows only for v < -88 in float, -709 in double, where
        // the test cannot pass
        if (!(X <= std::numeric_limits<T>::max())) {
            continue;
        }
        // alpha - (a*e + b) = -a*expm1(-v)
        if (alpha * sycl::log1p(-a * sycl::expm1(-v) / X) - ln4 >=
            sycl::log(z)) {
            break;
        }
    }
    // a/(a + w) or w/(a + w)
    return (aa == a) ? a * e / X : b / X;
}

// Johnk's algorithm when both parameters are at most one, as in NumPy's
// random_beta(), and otherwise Cheng's algorithms rather than NumPy's ratio
// of gamma variates, up to 2**24, above which the ratio is kept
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

    if (sycl::fmax(a, b) < T(16777216)) {
        T res = (sycl::fmin(a, b) > T(1)) ? beta_cheng_bb<T>(bg, a, b)
                                          : beta_cheng_bc<T>(bg, a, b);
        return (res > T(1)) ? T(1) : res;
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

// Lemire's method for a uniform integer on [0, rng], rng < 2**32 - 1
template <typename BitGenT>
std::uint32_t bounded_lemire_uint32(BitGenT &bg, const std::uint32_t rng)
{
    const std::uint32_t rng_excl = rng + 1;

    std::uint64_t m = static_cast<std::uint64_t>(bg.next_uint32()) * rng_excl;
    std::uint32_t leftover = static_cast<std::uint32_t>(m);

    if (leftover < rng_excl) {
        const std::uint32_t threshold =
            (std::numeric_limits<std::uint32_t>::max() - rng) % rng_excl;

        while (leftover < threshold) {
            m = static_cast<std::uint64_t>(bg.next_uint32()) * rng_excl;
            leftover = static_cast<std::uint32_t>(m);
        }
    }
    return static_cast<std::uint32_t>(m >> 32);
}

// Lemire's method for a uniform integer on [0, rng], rng < 2**64 - 1
template <typename BitGenT>
std::uint64_t bounded_lemire_uint64(BitGenT &bg, const std::uint64_t rng)
{
    const std::uint64_t rng_excl = rng + 1;

    std::uint64_t x = bg.next_uint64();
    std::uint64_t leftover = x * rng_excl;

    if (leftover < rng_excl) {
        const std::uint64_t threshold =
            (std::numeric_limits<std::uint64_t>::max() - rng) % rng_excl;

        while (leftover < threshold) {
            x = bg.next_uint64();
            leftover = x * rng_excl;
        }
    }
    return umul_hi(x, rng_excl);
}

// A uniform integer on [0, rng], as in NumPy's random_bounded_uint64()
template <typename BitGenT>
std::uint64_t bounded_uint64(BitGenT &bg, const std::uint64_t rng)
{
    if (rng == 0) {
        return 0;
    }
    else if (rng <= std::numeric_limits<std::uint32_t>::max()) {
        if (rng == std::numeric_limits<std::uint32_t>::max()) {
            return bg.next_uint32();
        }
        return bounded_lemire_uint32(bg, static_cast<std::uint32_t>(rng));
    }
    else if (rng == std::numeric_limits<std::uint64_t>::max()) {
        return bg.next_uint64();
    }
    return bounded_lemire_uint64(bg, rng);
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

// log(sqrt(2*pi))
template <typename T>
inline constexpr T ln_sqrt_2pi = T(0.918938533204672741780329736406);

// log(n!) for n = 0, ..., 15
template <typename T>
inline constexpr T log_factorial_table[16] = {
    T(0.0),
    T(0.0),
    T(0.693147180559945309417232121458),
    T(1.79175946922805500081247735838),
    T(3.17805383034794561964694160130),
    T(4.78749174278204599424770093452),
    T(6.57925121201010099506017829290),
    T(8.52516136106541430016553103635),
    T(10.6046029027452502284172274007),
    T(12.8018274800814696112077178746),
    T(15.1044125730755152952257093292),
    T(17.5023078458738858392876529072),
    T(19.9872144956618861495173623871),
    T(22.5521638531234228855708498286),
    T(25.1912211827386815000934346935),
    T(27.8992713838408915660894392637),
};

// stirlerr(n) for n = 0, ..., 15, with 0 for the unused n = 0
template <typename T>
inline constexpr T stirlerr_table[16] = {
    T(0.0),
    T(0.0810614667953272582196702636),
    T(0.0413406959554092940938221),
    T(0.0276779256849983391487892927),
    T(0.0207906721037650931115227724),
    T(0.0166446911898211921631948653),
    T(0.0138761288230707479987457270),
    T(0.0118967099458917700950557241),
    T(0.0104112652619720964974785675),
    T(0.00925546218271273291772863664),
    T(0.00833056343336287125646931865),
    T(0.00757367548795184079497202422),
    T(0.00694284010720952986566415267),
    T(0.00640899418800420706843963108),
    T(0.00595137011275884773562441596),
    T(0.00555473355196280137103868998),
};

// The error of Stirling's approximation, log(n!) - log(sqrt(2*pi*n)*(n/e)**n),
// for n >= 1
template <typename T>
T stirlerr(const std::int64_t n)
{
    constexpr T S0 = T(1) / T(12);
    constexpr T S1 = T(1) / T(360);
    constexpr T S2 = T(1) / T(1260);
    constexpr T S3 = T(1) / T(1680);
    constexpr T S4 = T(1) / T(1188);

    if (n <= 15) {
        return stirlerr_table<T>[n];
    }
    const T r = T(1) / static_cast<T>(n);
    const T r2 = r * r;
    return (S0 - (S1 - (S2 - (S3 - S4 * r2) * r2) * r2) * r2) * r;
}

// log(n!) for n >= 0
template <typename T>
T log_factorial(const std::int64_t n)
{
    if (n <= 15) {
        return log_factorial_table<T>[n];
    }
    const T nf = static_cast<T>(n);
    return stirlerr<T>(n) + (nf + T(0.5)) * sycl::log(nf) - nf + ln_sqrt_2pi<T>;
}

// Loader's deviance term x*log(x/np) + np - x, given d = x - np, which does
// not cancel for x close to np. With v = d/(x + np) it is
// d*v + 2*x*v*(v**2/3 + v**4/5 + ...), whose terms for |v| < 0.1 fall by
// 100 each, so a fixed number of them reaches the precision of T.
template <typename T>
T bd0(const T x, const T np, const T d)
{
    if (sycl::fabs(d) < T(0.1) * (x + np)) {
        const T v = d / (x + np);
        const T t = v * v;
        T P;
        if constexpr (std::is_same_v<T, double>) {
            P = T(1) / T(17);
            P = P * t + T(1) / T(15);
            P = P * t + T(1) / T(13);
            P = P * t + T(1) / T(11);
            P = P * t + T(1) / T(9);
        }
        else {
            P = T(1) / T(9);
        }
        P = P * t + T(1) / T(7);
        P = P * t + T(1) / T(5);
        P = P * t + T(1) / T(3);
        return d * v + T(2) * x * v * t * P;
    }
    return x * sycl::log(x / np) - d;
}

// log(a!) - log(b!) - (a - b)*log(a), for a and b of at least 16, with
// log(n!) = stirlerr(n) + (n + 1/2)*log(n) - n + log(sqrt(2*pi)). Its terms
// are small for b close to a, so a sum of such differences can gather the
// large (a - b)*log(a) terms into one which does not cancel.
template <typename T>
T logfactorial_diff_rest(const std::int64_t a, const std::int64_t b)
{
    const T af = static_cast<T>(a);
    const T bf = static_cast<T>(b);
    const T d = static_cast<T>(a - b);
    return stirlerr<T>(a) - stirlerr<T>(b) - bd0(bf, af, -d) +
           T(0.5) * sycl::log1p(d / bf);
}

// log(a!) - log(b!). The terms of the difference are of the order of
// (a - b) * log(a), not of a * log(a), so the result keeps its precision
// for large a and b, where log(a!) - log(b!) loses all of it.
template <typename T>
T logfactorial_diff(const std::int64_t a, const std::int64_t b)
{
    if (a == b) {
        return T(0);
    }
    if (sycl::min(a, b) < 16) {
        return log_factorial<T>(a) - log_factorial<T>(b);
    }
    return logfactorial_diff_rest<T>(a, b) +
           static_cast<T>(a - b) * sycl::log(static_cast<T>(a));
}

// Poisson variates by multiplication of uniforms, for lam < 10
template <typename T, typename BitGenT>
std::int64_t poisson_mult(BitGenT &bg, const T lam)
{
    const T enlam = sycl::exp(-lam);
    std::int64_t X = 0;
    T prod = T(1);
    for (;;) {
        prod *= bg.template next_uniform<T>();
        if (prod > enlam) {
            X += 1;
        }
        else {
            return X;
        }
    }
}

// the largest T below 2**63, which a Poisson rate may round up to in float
template <typename T>
constexpr T lam_cap =
    T(0x1p63) - T(0x1p63) * std::numeric_limits<T>::epsilon() / T(2);

// Hormann's transformed rejection with squeeze (PTRS), for lam >= 10.
//
// Unlike NumPy's random_poisson_ptrs(), this keeps k as the integer part of
// lam plus an offset, and evaluates the log-pmf in Loader's form, as with
// floats both lam + offset and -lam + k*log(lam) - log(k!) lose too much.
template <typename T, typename BitGenT>
std::int64_t poisson_ptrs(BitGenT &bg, const T lam)
{
    constexpr T ln_2pi = T(1.83787706640934548356065947281);

    const T slam = sycl::sqrt(lam);
    const T b = T(0.931) + T(2.53) * slam;
    const T a = T(-0.059) + T(0.02483) * b;
    const T invalpha = T(1.1239) + T(1.1328) / (b - T(3.4));
    const T vr = T(0.9277) - T(3.6224) / (b - T(2));

    const T lam_fl = sycl::fmin(sycl::floor(lam), lam_cap<T>);
    const std::int64_t lam_i = static_cast<std::int64_t>(lam_fl);
    const T lam_f = lam - lam_fl;

    for (;;) {
        const T U = bg.template next_uniform<T>() - T(0.5);
        const T V = bg.template next_uniform<T>();
        const T us = T(0.5) - sycl::fabs(U);
        const T dk = sycl::floor((T(2) * a / us + b) * U + lam_f + T(0.43));

        // k = lam_i + dk must be a non-negative int64; NumPy casts first,
        // which is undefined out of range. This also rejects us == 0.
        if (!(sycl::fabs(dk) < T(0x1p62))) {
            continue;
        }
        const std::int64_t dk_i = static_cast<std::int64_t>(dk);
        if ((dk_i < -lam_i) ||
            (dk_i > std::numeric_limits<std::int64_t>::max() - lam_i)) {
            continue;
        }
        const std::int64_t k = lam_i + dk_i;

        if ((us >= T(0.07)) && (V <= vr)) {
            return k;
        }
        if ((us < T(0.013)) && (V > us)) {
            continue;
        }

        // log(lam**k * exp(-lam) / k!)
        T log_pmf;
        if (k == 0) {
            log_pmf = -lam;
        }
        else {
            const T kf = static_cast<T>(k);
            log_pmf = -stirlerr<T>(k) -
                      bd0(kf, lam, static_cast<T>(dk) - lam_f) -
                      T(0.5) * (ln_2pi + sycl::log(kf));
        }

        // log(V) == log(0.0) is fine here
        if ((sycl::log(V) + sycl::log(invalpha) -
             sycl::log(a / (us * us) + b)) <= log_pmf) {
            return k;
        }
    }
}

template <typename T, typename BitGenT>
std::int64_t poisson(BitGenT &bg, const T lam)
{
    if (lam >= T(0x1p63)) {
        // invalid input, which PTRS would reject forever; this is the value
        // of the out of range cast in NumPy's legacy code. NaN gives 0 below,
        // as there.
        return std::numeric_limits<std::int64_t>::min();
    }
    if (lam >= T(10)) {
        return poisson_ptrs<T>(bg, lam);
    }
    else if (lam == T(0)) {
        return 0;
    }
    return poisson_mult<T>(bg, lam);
}

// (z + sqrt(nonc))**2, expanded because z + sqrt(nonc) rounds z to the ulp of
// sqrt(nonc), which leaves out every other sample in float for a large nonc
template <typename T>
T noncentral_square(const T z, const T nonc)
{
    const T res = nonc + z * (T(2) * sycl::sqrt(nonc) + z);
    // the cancellation can round below 0; unlike fmax, this keeps a NaN
    return (res < T(0)) ? T(0) : res;
}

template <typename T, typename BitGenT>
T noncentral_chisquare(BitGenT &bg,
                       StandardNormal<T> &normal,
                       const T df,
                       const T nonc)
{
    // the shortcut for a large nonc below would hide a NaN df
    if (sycl::isnan(nonc) || sycl::isnan(df)) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    if (nonc == T(0)) {
        return chisquare<T>(bg, normal, df);
    }
    if (nonc == std::numeric_limits<T>::infinity()) {
        // noncentral_square() would give inf - inf
        return nonc;
    }
    if (T(1) < df) {
        const T Chi2 = chisquare<T>(bg, normal, df - T(1));
        return Chi2 + noncentral_square<T>(normal(bg), nonc);
    }
    // twice NumPy's largest Poisson lam, whose draws stay 10 standard
    // deviations below INT64_MAX, where poisson_ptrs() rejects
    constexpr T nonc_max = T(0x1p64) - T(20) * T(3037000499.97605077);
    if (nonc >= nonc_max) {
        // past the int64 Poisson draws of the mixture, which NumPy
        // overflows; one degree of freedom moves the mean by under 1 out of
        // nonc, far below the standard deviation of about 2 * sqrt(nonc)
        return noncentral_square<T>(normal(bg), nonc);
    }
    const std::int64_t i = poisson<T>(bg, nonc / T(2));
    return chisquare<T>(bg, normal, df + T(2) * static_cast<T>(i));
}

template <typename T, typename BitGenT>
T noncentral_f(BitGenT &bg,
               StandardNormal<T> &normal,
               const T dfnum,
               const T dfden,
               const T nonc)
{
    // dividing each by its own degrees of freedom first keeps large ones
    // from overflowing
    const T t = noncentral_chisquare<T>(bg, normal, dfnum, nonc) / dfnum;
    return t / (chisquare<T>(bg, normal, dfden) / dfden);
}

// The samplers below take a uniform on the open interval (0, 1), where
// NumPy draws again for an endpoint, so that every element takes one draw.

template <typename T, typename BitGenT>
T laplace(BitGenT &bg, const T loc, const T scale)
{
    const T U = bg.template next_open_uniform<T>();
    if (U >= T(0.5)) {
        return loc - scale * sycl::log(T(2) - U - U);
    }
    return loc + scale * sycl::log(U + U);
}

template <typename T, typename BitGenT>
T gumbel(BitGenT &bg, const T loc, const T scale)
{
    const T U = bg.template next_open_uniform<T>();
    return loc - scale * sycl::log(-sycl::log(U));
}

template <typename T, typename BitGenT>
T logistic(BitGenT &bg, const T loc, const T scale)
{
    const T U = bg.template next_open_uniform<T>();
    return loc + scale * sycl::log(U / (T(1) - U));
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

template <typename T, typename BitGenT>
std::int64_t binomial_inversion(BitGenT &bg, const std::int64_t n, const T p)
{
    const T q = T(1) - p;
    // log(q) of the rounded q is wrong for small p in float, where q can
    // even round to 1
    const T qn = sycl::exp(static_cast<T>(n) * sycl::log1p(-p));
    const T np = static_cast<T>(n) * p;
    const T bound_f =
        sycl::fmin(static_cast<T>(n), np + T(10) * sycl::sqrt(np * q + T(1)));
    const std::int64_t bound = static_cast<std::int64_t>(bound_f);

    std::int64_t X = 0;
    T px = qn;
    T U = bg.template next_uniform<T>();
    while (U > px) {
        X++;
        if (X > bound) {
            X = 0;
            px = qn;
            U = bg.template next_uniform<T>();
        }
        else {
            U -= px;
            px = (static_cast<T>(n - X + 1) * p * px) / (static_cast<T>(X) * q);
        }
    }
    return X;
}

// floor((n + 1) * r) for 0 < r < 1, with its fractional part in `frac`,
// exactly: r = M * 2**-k, and the 128-bit product (n + 1) * M is shifted
template <typename T>
std::int64_t binomial_mode(const std::int64_t n, const T r, T &frac)
{
    using UIntT = std::conditional_t<std::is_same_v<T, double>, std::uint64_t,
                                     std::uint32_t>;
    constexpr int mant_bits = std::numeric_limits<T>::digits - 1;
    constexpr int bias = std::numeric_limits<T>::max_exponent - 1;

    const UIntT bits = sycl::bit_cast<UIntT>(r);
    const int e = static_cast<int>(bits >> mant_bits);
    std::uint64_t M =
        static_cast<std::uint64_t>(bits & ((UIntT(1) << mant_bits) - 1));
    if (e != 0) {
        M |= std::uint64_t(1) << mant_bits;
    }
    // k >= mant_bits + 1, as r < 1
    const int k = bias + mant_bits - ((e != 0) ? e : 1);

    const std::uint64_t n1 = static_cast<std::uint64_t>(n) + 1;
    const std::uint64_t lo = n1 * M;
    const std::uint64_t hi = umul_hi(n1, M);

    std::uint64_t m;
    std::uint64_t rem_hi = 0;
    std::uint64_t rem_lo = lo;
    if (k < 64) {
        m = (hi << (64 - k)) | (lo >> k);
        rem_lo = lo & ((std::uint64_t(1) << k) - 1);
    }
    else if (k < 128) {
        m = hi >> (k - 64);
        rem_hi = hi & ((std::uint64_t(1) << (k - 64)) - 1);
    }
    else {
        m = 0;
        rem_hi = hi;
    }
    frac = sycl::ldexp(static_cast<T>(rem_hi), 64 - k) +
           sycl::ldexp(static_cast<T>(rem_lo), -k);
    return static_cast<std::int64_t>(m);
}

// Kachitvichyanukul and Schmeiser's BTPE algorithm, for p <= 0.5. The steps
// are numbered as in NumPy's random_binomial_btpe().
//
// Unlike NumPy's, the mode m is computed exactly in integers, every draw as
// m plus an offset computed in floats, and the final acceptance test from
// log-factorials whose large terms are gathered into one. Otherwise, above
// 2**24 in single precision, or 2**53 in double, the draws would only take
// the values of floats, and the test would cancel to noise.
template <typename T, typename BitGenT>
std::int64_t binomial_btpe(BitGenT &bg, const std::int64_t n, const T p)
{
    const T nf = static_cast<T>(n);
    const T r = sycl::fmin(p, T(1) - p);
    const T q = T(1) - r;
    // fm = (n + 1) * r = m + g
    T g;
    const std::int64_t m = binomial_mode<T>(n, r, g);
    const T mf = static_cast<T>(m);
    const T nmf = static_cast<T>(n - m);
    const T p1 =
        sycl::floor(T(2.195) * sycl::sqrt(nf * r * q) - T(4.6) * q) + T(0.5);
    // xm = m + 1/2, xl = xm - p1 and xr = xm + p1, all relative to m
    const T xm = T(0.5);
    const T xl = xm - p1;
    const T xr = xm + p1;
    const T c = T(0.134) + T(20.5) / (T(15.3) + mf);
    // fm - xl = p1 + dm, xr - fm = p1 - dm and fm - xl * r = (n + 1 - xl) * r
    // in absolute terms
    const T dm = g - xm;
    T a = (p1 + dm) / ((nmf + T(1) - xl) * r);
    const T laml = a * (T(1) + a / T(2));
    a = (p1 - dm) / ((mf + xr) * q);
    const T lamr = a * (T(1) + a / T(2));
    const T p2 = p1 * (T(1) + T(2) * c);
    const T p3 = p2 + c / laml;
    const T p4 = p3 + c / lamr;
    const T nrq = nf * r * q;

    for (;;) {
        // Step 10
        const T u = bg.template next_uniform<T>() * p4;
        T v = bg.template next_uniform<T>();
        std::int64_t y;
        if (u <= p1) {
            return m + static_cast<std::int64_t>(sycl::floor(xm - p1 * v + u));
        }
        else if (u <= p2) {
            // Step 20
            const T x = xl + (u - p1) / c;
            v = v * c + T(1) - sycl::fabs(xm - x) / p1;
            if (v > T(1)) {
                continue;
            }
            y = m + static_cast<std::int64_t>(sycl::floor(x));
        }
        else if (u <= p3) {
            // Step 30; reject v == 0 before the undefined cast
            if (v == T(0)) {
                continue;
            }
            const T dy = sycl::floor(xl + sycl::log(v) / laml);
            if (!(dy >= -mf - T(1))) {
                continue;
            }
            y = m + static_cast<std::int64_t>(dy);
            if (y < 0) {
                continue;
            }
            v = v * (u - p2) * laml;
        }
        else {
            // Step 40; as above
            if (v == T(0)) {
                continue;
            }
            const T dy = sycl::floor(xr - sycl::log(v) / lamr);
            if (!(dy <= nmf + T(1))) {
                continue;
            }
            y = m + static_cast<std::int64_t>(dy);
            if (y > n) {
                continue;
            }
            v = v * (u - p3) * lamr;
        }

        // Step 50
        const std::int64_t k = (y > m) ? y - m : m - y;
        const T kf = static_cast<T>(k);
        if (!((k > 20) && (kf < nrq / T(2) - T(1)))) {
            const T s = r / q;
            const T aa = s * (nf + T(1));
            T F = T(1);
            if (m < y) {
                for (std::int64_t i = m + 1; i <= y; ++i) {
                    F *= (aa / static_cast<T>(i) - s);
                }
            }
            else if (m > y) {
                for (std::int64_t i = y + 1; i <= m; ++i) {
                    F /= (aa / static_cast<T>(i) - s);
                }
            }
            if (v > F) {
                continue;
            }
            return y;
        }

        // Step 52
        const T rho =
            (kf / nrq) *
            ((kf * (kf / T(3) + T(0.625)) + T(0.16666666666666666)) / nrq +
             T(0.5));
        const T t = -kf * kf / (T(2) * nrq);
        // log(0.0) is fine here
        const T A = sycl::log(v);
        if (A < (t - rho)) {
            return y;
        }
        if (A > (t + rho)) {
            continue;
        }

        // log(f(y) / f(m)) = log(m! (n - m)! / (y! (n - y)!)) + d*log(r / q)
        // with d = y - m, whose large terms make d*log((n - m)*r / (m*q)),
        // where (n - m)*r - m*q = g - r. All four are above 16, as needed by
        // logfactorial_diff_rest(), since n*r > 30 and k < n*r*q/2 - 1 here.
        const T d = static_cast<T>(y - m);
        const T log_ratio = logfactorial_diff_rest<T>(m, y) +
                            logfactorial_diff_rest<T>(n - m, n - y) +
                            d * sycl::log1p((g - r) / (mf * q));
        if (A > log_ratio) {
            continue;
        }
        return y;
    }
}

// q is 1 - p, given by the host in double precision for a p close to 1,
// which rounds to 1 in float, or NaN to compute it from p
template <typename T, typename BitGenT>
std::int64_t
    binomial(BitGenT &bg, const std::int64_t n, const T p, const T q_host)
{
    // Invalid params are only possible on the device, where they are not
    // checked. BTPE rejects forever for a NaN p.
    if (!(n >= 0) || !(p >= T(0) && p <= T(1))) {
        return std::numeric_limits<std::int64_t>::min();
    }
    if ((n == 0) || (p == T(0))) {
        return 0;
    }

    const T nf = static_cast<T>(n);
    if (p <= T(0.5)) {
        if (p * nf <= T(30)) {
            return binomial_inversion<T>(bg, n, p);
        }
        return binomial_btpe<T>(bg, n, p);
    }

    const T q = sycl::isnan(q_host) ? T(1) - p : q_host;
    if (q * nf <= T(30)) {
        return n - binomial_inversion<T>(bg, n, q);
    }
    return n - binomial_btpe<T>(bg, n, q);
}

template <typename T, typename BitGenT>
std::int64_t binomial(BitGenT &bg, const std::int64_t n, const T p)
{
    return binomial<T>(bg, n, p, std::numeric_limits<T>::quiet_NaN());
}

template <typename T, typename BitGenT>
std::int64_t negative_binomial(BitGenT &bg,
                               StandardNormal<T> &normal,
                               const T n,
                               const T p,
                               const T q_host)
{
    // q_host as in binomial()
    const T q = sycl::isnan(q_host) ? T(1) - p : q_host;
    T Y = standard_gamma<T>(bg, normal, n) * (q / p);
    // rounding can take the rate of valid params a few ulp past 2**63, as
    // NumPy's host check leaves under a float32 ulp to spare at n = 2**60
    constexpr T eps = std::numeric_limits<T>::epsilon();
    if ((Y > lam_cap<T>) && (Y <= T(0x1p63) * (T(1) + T(8) * eps))) {
        Y = lam_cap<T>;
    }
    return poisson<T>(bg, Y);
}

// 64 bits mixed from the words of the uniforms u and v, the top ones the best
template <typename T>
std::uint64_t mix_bits(const T u, const T v)
{
    using UIntT = std::conditional_t<std::is_same_v<T, double>, std::uint64_t,
                                     std::uint32_t>;

    // Fibonacci hashing: the multiples of these odd constants are spread
    // evenly over the range of the top bits
    return sycl::bit_cast<UIntT>(u) * 0x9E3779B97F4A7C15ULL +
           sycl::bit_cast<UIntT>(v) * 0xD1B54A32D192ED03ULL;
}

// The sample x, on [1, 2**63), as an integer. In T, x takes only the
// integers T holds, all even above 2**24 in float, or 2**53 in double, while
// the distribution of a sample this large is flat over the integers sharing
// its leading bits, so its other bits are replaced. They are mixed from the
// uniforms u and v that gave x, as a draw for them in a branch rarely taken
// made the samplers up to 1.6 times slower on CPU devices.
template <typename T>
std::int64_t fill_low_bits(const T x, const T u, const T v)
{
    constexpr int kept_bits = std::numeric_limits<T>::digits - 4;

    const std::uint64_t k = static_cast<std::uint64_t>(x);
    const int low = 64 - static_cast<int>(sycl::clz(k)) - kept_bits;
    if (low <= 0) {
        return static_cast<std::int64_t>(k);
    }
    return static_cast<std::int64_t>(((k >> low) << low) |
                                     (mix_bits<T>(u, v) >> (64 - low)));
}

template <typename T, typename BitGenT>
std::int64_t geometric(BitGenT &bg, const T p)
{
    if (!(p > T(0))) {
        // invalid, and the inversion would convert NaN or -inf to int64
        return std::numeric_limits<std::int64_t>::min();
    }
    if (p >= T(0.333333333333333333333333)) {
        // search
        std::int64_t X = 1;
        T sum = p;
        T prod = p;
        const T q = T(1) - p;
        const T U = bg.template next_uniform<T>();
        while (U > sum) {
            prod *= q;
            const T next = sum + prod;
            X++;
            // rounding can stall the sum below U, while prod * q rounds
            // back to the smallest subnormal for q above 1/2
            if (next == sum) {
                break;
            }
            sum = next;
        }
        return X;
    }

    // inversion, by a standard exponential -log1p(-U); a U of exactly 0,
    // once in 2**24 draws in float, gives z = 0
    const T U = bg.template next_uniform<T>();
    const T z = sycl::fmax(sycl::ceil(sycl::log1p(-U) / sycl::log1p(-p)), T(1));
    // the smallest value above INT64_MAX in both float and double
    if (z >= T(9.223372036854775808e18)) {
        return std::numeric_limits<std::int64_t>::max();
    }
    return fill_low_bits<T>(z, U, T(0));
}

// r is log1p(-p), given by the host in double precision for a p close to
// 1, which rounds to the largest float below 1, or NaN to compute it from p
template <typename T, typename BitGenT>
std::int64_t logseries(BitGenT &bg, const T p, const T r_host)
{
    if (!(p < T(1))) {
        // invalid input; for p == 1 every draw would be rejected
        return std::numeric_limits<std::int64_t>::min();
    }
    const T r = sycl::isnan(r_host) ? sycl::log1p(-p) : r_host;
    for (;;) {
        const T V = bg.template next_uniform<T>();
        if (V >= p) {
            return 1;
        }
        const T U = bg.template next_uniform<T>();
        const T q = -sycl::expm1(r * U);
        if (V <= (q * q)) {
            if (V == T(0)) {
                continue;
            }
            // q rounds to 1 where 1 - q is below the ulp of 1, which makes
            // log(q) coarse for p close to 1
            const T log_q =
                (q > T(0.5)) ? sycl::log1p(-sycl::exp(r * U)) : sycl::log(q);
            const T result = sycl::floor(T(1) + sycl::log(V) / log_q);
            if (!(result >= T(1) && result < T(9.223372036854775808e18))) {
                continue;
            }
            return fill_low_bits<T>(result, U, V);
        }
        if (V >= q) {
            return 1;
        }
        return 2;
    }
}

template <typename T, typename BitGenT>
std::int64_t zipf(BitGenT &bg, const T a)
{
    if (!(a > T(1))) {
        // invalid, and every draw would be rejected
        return std::numeric_limits<std::int64_t>::min();
    }
    if (a >= T(std::numeric_limits<T>::max_exponent + 1)) {
        // every draw is 1, and 2**(a - 1) would overflow, so that every
        // draw would be rejected
        return 1;
    }

    // the smallest value above INT64_MAX in both float and double
    constexpr T int64_bound = T(9.223372036854775808e18);

    const T am1 = a - T(1);
    // b - 1 = 2**(a - 1) - 1, which rounds to 1.44 times too much for a
    // within an ulp of 1 when taken from b, so that every draw is accepted
    const T bm1 = sycl::expm1(am1 * T(0.693147180559945309));
    const T b = T(1) + bm1;
    // reject values that do not fit an int64, so this models a Zipf
    // distribution truncated to INT64_MAX
    // U is on (Umin, 1], where Umin = int64_bound**-am1 may be zero; log(U)
    // is taken from 1 - U, which keeps every random bit when Umin is near 1
    const T width = -sycl::expm1(-am1 * sycl::log(int64_bound));
    for (;;) {
        const T U01 = bg.template next_uniform<T>();
        const T log_U = sycl::log1p(-U01 * width);
        const T V = bg.template next_uniform<T>();
        const T X = sycl::floor(sycl::exp(-log_U / am1));
        if (!(X >= T(1) && X < int64_bound)) {
            continue;
        }
        // t = (1 + 1/X)**(a - 1), whose t - 1 would round to 0 for large X
        const T tm1 = sycl::expm1(am1 * sycl::log1p(T(1) / X));
        const T t = T(1) + tm1;
        if (V * X * tm1 / bm1 <= t / b) {
            return fill_low_bits<T>(X, U01, V);
        }
    }
}

// Draw `sample` items without replacement one by one, for small samples
template <typename T, typename BitGenT>
std::int64_t hypergeometric_sample(BitGenT &bg,
                                   const std::int64_t good,
                                   const std::int64_t bad,
                                   const std::int64_t sample)
{
    const std::int64_t total = good + bad;
    std::int64_t computed_sample =
        (sample > total / 2) ? total - sample : sample;

    std::int64_t remaining_total = total;
    std::int64_t remaining_good = good;
    while ((computed_sample > 0) && (remaining_good > 0) &&
           (remaining_total > remaining_good)) {
        --remaining_total;
        if (static_cast<std::int64_t>(bounded_uint64(
                bg, static_cast<std::uint64_t>(remaining_total))) <
            remaining_good) {
            --remaining_good;
        }
        --computed_sample;
    }

    if (remaining_total == remaining_good) {
        // only good items are left
        remaining_good -= computed_sample;
    }

    return (sample > total / 2) ? remaining_good : good - remaining_good;
}

// Stadlober's ratio-of-uniforms method (HRUA).
//
// Unlike NumPy's hypergeometric_hrua(), the mode m and the candidate K are
// computed in integers, as the integer part of the mean plus an offset, and
// g - gp as a sum of stable differences of log-factorials, so that neither
// loses its precision with floats and large populations. NumPy limits good
// and bad to below 10**9, so the integer products cannot overflow.
template <typename T, typename BitGenT>
std::int64_t hypergeometric_hrua(BitGenT &bg,
                                 const std::int64_t good,
                                 const std::int64_t bad,
                                 const std::int64_t sample)
{
    // D1 = 2*sqrt(2/e), D2 = 3 - 2*sqrt(3/e)
    constexpr T D1 = T(1.7155277699214135);
    constexpr T D2 = T(0.8989161620588988);

    const std::int64_t popsize = good + bad;
    const std::int64_t computed_sample = sycl::min(sample, popsize - sample);
    const std::int64_t mingoodbad = sycl::min(good, bad);
    const std::int64_t maxgoodbad = sycl::max(good, bad);

    const T p = static_cast<T>(mingoodbad) / static_cast<T>(popsize);
    const T q = static_cast<T>(maxgoodbad) / static_cast<T>(popsize);

    // the mean mu = computed_sample * p, and a = mu + 1/2 = a_i + a_f
    const std::int64_t mu_num = computed_sample * mingoodbad;
    const std::int64_t a_i = mu_num / popsize;
    const T a_f =
        static_cast<T>(mu_num % popsize) / static_cast<T>(popsize) + T(0.5);

    const T var = static_cast<T>(popsize - computed_sample) *
                  static_cast<T>(computed_sample) * p * q /
                  static_cast<T>(popsize - 1);
    const T c = sycl::sqrt(var + T(0.5));
    const T h = D1 * c + D2;

    const std::int64_t m =
        (computed_sample + 1) * (mingoodbad + 1) / (popsize + 2);
    const std::int64_t b = sycl::min(
        sycl::min(computed_sample, mingoodbad) + 1,
        a_i + static_cast<std::int64_t>(sycl::floor(a_f + T(16) * c)));

    std::int64_t K;
    for (;;) {
        const T U = bg.template next_uniform<T>();
        const T V = bg.template next_uniform<T>();
        // X = a + h*(V - 1/2)/U = a_i + dX
        const T dX = a_f + h * (V - T(0.5)) / U;

        // fast rejection of X < 0 or X >= b; this also rejects U == 0
        if (!(dX >= -static_cast<T>(a_i) - T(1) &&
              dX < static_cast<T>(b - a_i) + T(1))) {
            continue;
        }
        K = a_i + static_cast<std::int64_t>(sycl::floor(dX));
        if ((K < 0) || (K >= b)) {
            continue;
        }

        // g - gp, where g and gp are sums of four log-factorials at m and K
        const std::int64_t a1 = m;
        const std::int64_t a2 = mingoodbad - m;
        const std::int64_t a3 = computed_sample - m;
        const std::int64_t a4 = maxgoodbad - computed_sample + m;
        const std::int64_t b1 = K;
        const std::int64_t b2 = mingoodbad - K;
        const std::int64_t b3 = computed_sample - K;
        const std::int64_t b4 = maxgoodbad - computed_sample + K;
        T t;
        if (sycl::min(sycl::min(sycl::min(a1, a2), sycl::min(a3, a4)),
                      sycl::min(sycl::min(b1, b2), sycl::min(b3, b4))) >= 16) {
            // The terms (m - K)*log(a1 * a4 / (a2 * a3)) of the differences
            // are each about |m - K|*log(popsize), while their sum is small,
            // as m is the mode; gather them with the exact difference of the
            // integer products, below 2 * 10**18 for good and bad below 10**9
            const std::int64_t num = a1 * a4;
            const std::int64_t den = a2 * a3;
            t = logfactorial_diff_rest<T>(a1, b1) +
                logfactorial_diff_rest<T>(a2, b2) +
                logfactorial_diff_rest<T>(a3, b3) +
                logfactorial_diff_rest<T>(a4, b4) +
                static_cast<T>(m - K) * sycl::log1p(static_cast<T>(num - den) /
                                                    static_cast<T>(den));
        }
        else {
            t = logfactorial_diff<T>(a1, b1) + logfactorial_diff<T>(a2, b2) +
                logfactorial_diff<T>(a3, b3) + logfactorial_diff<T>(a4, b4);
        }

        // fast acceptance
        if ((U * (T(4) - U) - T(3)) <= t) {
            break;
        }
        // fast rejection
        if (U * (U - t) >= T(1)) {
            continue;
        }
        if (T(2) * sycl::log(U) <= t) {
            break;
        }
    }

    if (good > bad) {
        K = computed_sample - K;
    }
    if (computed_sample < sample) {
        K = good - K;
    }
    return K;
}

template <typename T, typename BitGenT>
std::int64_t hypergeometric(BitGenT &bg,
                            const std::int64_t good,
                            const std::int64_t bad,
                            const std::int64_t sample)
{
    // Invalid params are only possible on the device, where they are not
    // checked. HRUA's integer products overflow for good or bad of 10**9 or
    // more, after which it may reject forever.
    constexpr std::int64_t max_good_bad = 1000000000;
    if (!((good >= 0) && (good < max_good_bad) && (bad >= 0) &&
          (bad < max_good_bad) && (sample >= 0) && (sample <= good + bad))) {
        return std::numeric_limits<std::int64_t>::min();
    }
    if ((sample >= 10) && (sample <= good + bad - 10)) {
        return hypergeometric_hrua<T>(bg, good, bad, sample);
    }
    return hypergeometric_sample<T>(bg, good, bad, sample);
}
} // namespace dpnp::kernels::rng
