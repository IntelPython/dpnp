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

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#if defined(USE_ONEMATH)
#include <oneapi/math/rng/device.hpp>
#else
#include <oneapi/mkl/rng/device.hpp>
#endif

#include "umul_hi.hpp"

namespace dpnp::kernels::rng
{
#if defined(USE_ONEMATH)
namespace mkl_rng_dev = oneapi::math::rng::device;
#else
namespace mkl_rng_dev = oneapi::mkl::rng::device;
#endif

// The maximum number of 64-bit seed words any supported engine takes.
inline constexpr std::size_t max_seed_words = 10;

// Host-side state of a bit generator, passed by value into kernels.
//
// A generator never keeps state on the device: every kernel launch rebuilds
// one engine per work-item from this description, and each work-item draws
// from its own part of the stream, which cannot overlap the part of any
// other work-item, of this or any later launch, no matter how many draws a
// rejection sampler takes. For Philox, work-item `w` of a launch owns the
// counter block `counter + w * 2**64`, in units of 128-bit counter
// increments. PCG64DXSM and MRG32k3a keep their whole state in the seed
// words.
struct EngineState
{
    std::uint64_t seed[max_seed_words];
    std::uint64_t counter_lo;
    std::uint64_t counter_hi;
};

// Supported engines. The values are part of the Python-facing API of the
// extension and must stay in sync with dpnp.random's bit generators.
enum class engine_id : int
{
    philox4x32x10 = 0,
    pcg64dxsm = 1,
    mrg32k3a = 2,
};
inline constexpr int num_engines = 3;

// The conversions of raw bits to uniform floating-point values, for a bit
// generator `Derived` providing next_uint32() and next_uint64(). They are
// those of NumPy.
template <typename Derived>
class UniformBits
{
public:
    // 24 random bits, uniform on [0, 1)
    float next_float()
    {
        return static_cast<float>(self().next_uint32() >> 8) *
               (1.0f / 16777216.0f);
    }

    // 53 random bits, uniform on [0, 1)
    double next_double()
    {
        return static_cast<double>(self().next_uint64() >> 11) *
               (1.0 / 9007199254740992.0);
    }

    template <typename T>
    T next_uniform()
    {
        if constexpr (std::is_same_v<T, double>) {
            return next_double();
        }
        else {
            return next_float();
        }
    }

    // Uniform on the open interval (0, 1), from the words of one
    // next_uniform: the odd multiples of 2**-24, or 2**-53, so that 1 - u
    // is exact and of the same set
    template <typename T>
    T next_open_uniform()
    {
        if constexpr (std::is_same_v<T, double>) {
            return static_cast<double>((self().next_uint64() >> 11) | 1) *
                   (1.0 / 9007199254740992.0);
        }
        else {
            return static_cast<float>((self().next_uint32() >> 8) | 1) *
                   (1.0f / 16777216.0f);
        }
    }

private:
    Derived &self() { return static_cast<Derived &>(*this); }
};

// The stream of the oneMKL and oneMath philox4x32x10 engines for the seed
// words {key, counter_lo, counter_hi}, behind the next_uint32/next_uint64/
// next_float/next_double interface NumPy's distribution algorithms are
// written against. The engines of vector size 1 run the ten rounds twice
// for every four words, once for the first and again to keep the other
// three, and those of vector size 4 keep their own buffer and position
// next to this one; here each four words take one run of the rounds, and
// the state is just the counter, the key and the words not yet drawn. The
// words are shifted down as they are drawn, so that no register vector is
// indexed at run time.
class PhiloxBitGen : public UniformBits<PhiloxBitGen>
{
private:
    std::uint32_t c0_, c1_, c2_, c3_;
    std::uint32_t k0_, k1_;
    std::uint32_t w0_ = 0;
    std::uint32_t w1_ = 0;
    std::uint32_t w2_ = 0;
    std::uint32_t w3_ = 0;
    int left_ = 0;

    void refill()
    {
        std::uint32_t c0 = c0_, c1 = c1_, c2 = c2_, c3 = c3_;
        std::uint32_t k0 = k0_, k1 = k1_;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            if (r > 0) {
                k0 += 0x9E3779B9u;
                k1 += 0xBB67AE85u;
            }
            const std::uint64_t p0 =
                static_cast<std::uint64_t>(0xD2511F53u) * c0;
            const std::uint64_t p1 =
                static_cast<std::uint64_t>(0xCD9E8D57u) * c2;
            const std::uint32_t n0 =
                static_cast<std::uint32_t>(p1 >> 32) ^ c1 ^ k0;
            const std::uint32_t n2 =
                static_cast<std::uint32_t>(p0 >> 32) ^ c3 ^ k1;
            c1 = static_cast<std::uint32_t>(p1);
            c3 = static_cast<std::uint32_t>(p0);
            c0 = n0;
            c2 = n2;
        }
        w0_ = c0;
        w1_ = c1;
        w2_ = c2;
        w3_ = c3;
        left_ = 4;

        // the 128-bit counter, by one
        c0_ += 1;
        const std::uint32_t carry0 = (c0_ == 0);
        c1_ += carry0;
        const std::uint32_t carry1 = carry0 & (c1_ == 0);
        c2_ += carry1;
        c3_ += carry1 & (c2_ == 0);
    }

public:
    PhiloxBitGen(const std::uint64_t key,
                 const std::uint64_t counter_lo,
                 const std::uint64_t counter_hi)
        : c0_(static_cast<std::uint32_t>(counter_lo)),
          c1_(static_cast<std::uint32_t>(counter_lo >> 32)),
          c2_(static_cast<std::uint32_t>(counter_hi)),
          c3_(static_cast<std::uint32_t>(counter_hi >> 32)),
          k0_(static_cast<std::uint32_t>(key)),
          k1_(static_cast<std::uint32_t>(key >> 32))
    {
    }

    std::uint32_t next_uint32()
    {
        if (left_ == 0) {
            refill();
        }
        const std::uint32_t res = w0_;
        w0_ = w1_;
        w1_ = w2_;
        w2_ = w3_;
        --left_;
        return res;
    }

    std::uint64_t next_uint64()
    {
        const std::uint64_t hi = next_uint32();
        const std::uint64_t lo = next_uint32();
        return (hi << 32) | lo;
    }
};

// The first N words of the stream of PhiloxBitGen, for a oneMKL or
// oneMath device engine of vector size N, generated together in one engine
// call. The sampler must draw no more than N words (see
// SamplerBase::words_per_item); their positions are then known at compile
// time in a fully unrolled loop, so the words stay in registers. That needs
// everything touching them inlined: when the compiler instead returned the
// generator from an out-of-line call, the words lived in private memory and
// the kernel ran 2-3 times slower.
template <typename EngineT>
class BlockBitGen : public UniformBits<BlockBitGen<EngineT>>
{
private:
    static constexpr int N = EngineT::vec_size;

    sycl::vec<std::uint32_t, N> words_;
    int pos_ = 0;

public:
    __attribute__((always_inline)) explicit BlockBitGen(EngineT engine)
    {
        mkl_rng_dev::bits<std::uint32_t> bits;
        words_ = mkl_rng_dev::generate(bits, engine);
    }

    __attribute__((always_inline)) std::uint32_t next_uint32()
    {
        return words_[pos_++];
    }

    __attribute__((always_inline)) std::uint64_t next_uint64()
    {
        const std::uint64_t hi = next_uint32();
        const std::uint64_t lo = next_uint32();
        return (hi << 32) | lo;
    }
};

// Whether a sampler draws from a BlockBitGen
template <typename BitGenT>
inline constexpr bool is_block_bitgen_v = false;

template <typename EngineT>
inline constexpr bool is_block_bitgen_v<BlockBitGen<EngineT>> = true;

struct Philox4x32x10
{
    using bitgen_t = PhiloxBitGen;

    // Whether the fixed-consumption samplers draw the stream in order,
    // see SampleFunctor
    static constexpr bool ordered = false;

    // The elements a work-item produces in the strided and blocked layouts
    static constexpr std::size_t items_per_work_item = 8;

    // CPU devices run the samplers that set scalar_on_cpu in work-groups of
    // one, see SamplerBase
    static constexpr bool scalar_on_cpu = true;

    // The most words make_block can generate together
    static constexpr unsigned max_block_words = 16;

    // Philox takes the key and the initial 128-bit counter as the seed
    // words {key, counter_lo, counter_hi}, so a work-item's block is set up
    // directly, with no skip-ahead.
    static bitgen_t make(const EngineState &state, std::uint64_t subsequence)
    {
        return bitgen_t(state.seed[0], state.counter_lo,
                        state.counter_hi + subsequence);
    }

    template <unsigned Words>
    using block_engine_t = mkl_rng_dev::philox4x32x10<Words>;

    // The stream of make(), with its first `Words` words generated together
    template <unsigned Words>
    __attribute__((always_inline)) static BlockBitGen<block_engine_t<Words>>
        make_block(const EngineState &state, std::uint64_t subsequence)
    {
        static_assert(Words == 8 || Words == 16);
        return BlockBitGen<block_engine_t<Words>>(block_engine_t<Words>(
            {state.seed[0], state.counter_lo, state.counter_hi + subsequence}));
    }
};

// An unsigned 128-bit integer, with the arithmetic modulo 2**128 the LCG of
// PCG64 needs
struct UInt128
{
    std::uint64_t lo;
    std::uint64_t hi;
};

inline UInt128 operator+(const UInt128 &a, const UInt128 &b)
{
    const std::uint64_t lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + (lo < a.lo ? 1 : 0)};
}

inline UInt128 operator*(const UInt128 &a, const UInt128 &b)
{
    return {a.lo * b.lo, umul_hi(a.lo, b.lo) + a.lo * b.hi + a.hi * b.lo};
}

// The affine map x -> mult * x + inc modulo 2**128, as a step of an LCG
struct Affine128
{
    UInt128 mult;
    UInt128 inc;

    UInt128 operator()(const UInt128 &x) const { return mult * x + inc; }
};

// The map `m` applied `k` times, in O(log k) steps (F. Brown, "Random
// number generation with arbitrary stride", 1994)
inline Affine128 affine_power(Affine128 m, std::uint64_t k)
{
    Affine128 acc{{1, 0}, {0, 0}};
    while (k != 0) {
        if (k & 1) {
            acc = {acc.mult * m.mult, acc.inc * m.mult + m.inc};
        }
        m = {m.mult * m.mult, (m.mult + UInt128{1, 0}) * m.inc};
        k >>= 1;
    }
    return acc;
}

// NumPy's PCG64DXSM: a 128-bit LCG with the cheap 64-bit multiplier and an
// odd increment, whose output is the DXSM permutation of the state before
// the step. 32-bit draws take the low half of an output, and keep its high
// half for the next one, as NumPy does.
class Pcg64Dxsm : public UniformBits<Pcg64Dxsm>
{
private:
    UInt128 state_;
    UInt128 inc_;
    bool has_uint32_ = false;
    std::uint32_t uinteger_ = 0;

public:
    static constexpr std::uint64_t cheap_multiplier = 0xda942042e4dd58b5ULL;

    Pcg64Dxsm(const UInt128 &state, const UInt128 &inc)
        : state_(state), inc_(inc)
    {
    }

    // Use `value` for the next 32-bit draw
    void set_buffered(std::uint32_t value)
    {
        has_uint32_ = true;
        uinteger_ = value;
    }

    std::uint64_t next_uint64()
    {
        std::uint64_t hi = state_.hi;
        const std::uint64_t lo = state_.lo | 1;
        state_ = state_ * UInt128{cheap_multiplier, 0} + inc_;

        hi ^= hi >> 32;
        hi *= cheap_multiplier;
        hi ^= hi >> 48;
        hi *= lo;
        return hi;
    }

    std::uint32_t next_uint32()
    {
        if (has_uint32_) {
            has_uint32_ = false;
            return uinteger_;
        }
        const std::uint64_t next = next_uint64();
        set_buffered(static_cast<std::uint32_t>(next >> 32));
        return static_cast<std::uint32_t>(next);
    }
};

struct PCG64DXSM
{
    using bitgen_t = Pcg64Dxsm;

    // The samplers that take a fixed number of 32-bit halves of raw outputs
    // per element draw the stream in order, as NumPy does
    static constexpr bool ordered = true;

    // The elements a work-item produces in the strided layout. With 8, the
    // affine_power jump to a work-item's stream cost more than its values,
    // which made most samplers 2-4x slower than with Philox; 64 runs too
    // few work-items for a mid-size draw of a rejection sampler.
    static constexpr std::size_t items_per_work_item = 32;

    // Work-groups of one ran slower on CPU devices with work-items this long
    static constexpr bool scalar_on_cpu = false;

    // No make_block
    static constexpr unsigned max_block_words = 0;

    // The seed words are the state, the increment, the map of the stride
    // between the streams of the work-items (the step applied 2**64 times),
    // each as {lo, hi}, then NumPy's has_uint32 and uinteger.
    static UInt128 word128(const EngineState &state, std::size_t i)
    {
        return {state.seed[i], state.seed[i + 1]};
    }

    // The stream advanced `subsequence` strides, for the
    // samplers whose draws per element vary
    static bitgen_t make(const EngineState &state, std::uint64_t subsequence)
    {
        const Affine128 stride{word128(state, 4), word128(state, 6)};
        return bitgen_t(affine_power(stride, subsequence)(word128(state, 0)),
                        word128(state, 2));
    }

    // The stream at element `first` of a sampler taking `halves` 32-bit
    // halves of raw outputs per element
    static bitgen_t
        make_at(const EngineState &state, std::uint64_t first, unsigned halves)
    {
        const UInt128 inc = word128(state, 2);
        const Affine128 step{{Pcg64Dxsm::cheap_multiplier, 0}, inc};
        const UInt128 start = word128(state, 0);

        if (halves == 2) {
            // 64-bit draws, which leave the buffered half alone
            return bitgen_t(affine_power(step, first)(start), inc);
        }

        // 32-bit draws, the first of which is the buffered half, if any
        const bool has_uint32 = state.seed[8] != 0;
        if (has_uint32 && first == 0) {
            bitgen_t bg(start, inc);
            bg.set_buffered(static_cast<std::uint32_t>(state.seed[9]));
            return bg;
        }
        const std::uint64_t half = has_uint32 ? first - 1 : first;
        bitgen_t bg(affine_power(step, half / 2)(start), inc);
        if (half % 2 != 0) {
            // start with the high half of an output
            bg.next_uint32();
        }
        return bg;
    }
};

// Adapts the mrg32k3a of oneMKL or oneMath, whose raw values r are in
// [1, m1] with m1 = 2**32 - 209, to uniform 32-bit words. v = r - 1 is
// spread over the 32-bit range as v + floor(209 * v / 2**32), which
// increases strictly, so every word has probability 1 / m1, except 209
// words that never occur.
template <typename EngineT>
class Mrg32k3aBitGen : public UniformBits<Mrg32k3aBitGen<EngineT>>
{
private:
    // 2**32 - m1
    static constexpr std::uint64_t gap = 209;

    EngineT engine_;
    mkl_rng_dev::bits<std::uint32_t> bits_{};

public:
    explicit Mrg32k3aBitGen(const EngineT &engine) : engine_(engine) {}

    std::uint32_t next_uint32()
    {
        const std::uint64_t v = mkl_rng_dev::generate(bits_, engine_) - 1;
        return static_cast<std::uint32_t>(v + ((v * gap) >> 32));
    }

    std::uint64_t next_uint64()
    {
        const std::uint64_t hi = next_uint32();
        const std::uint64_t lo = next_uint32();
        return (hi << 32) | lo;
    }
};

// The jumps of the components of MRG32k3a by whole substreams: powers of
// their transition matrices by multiples of 2**76, computed at compile
// time. The skip_ahead of oneMKL's engine would copy its table of
// 910 matrices into every MRG32k3a kernel.
namespace mrg32k3a_jump
{
using Mat3 = std::array<std::array<std::uint32_t, 3>, 3>;

inline constexpr std::uint64_t m1 = 4294967087ULL;
inline constexpr std::uint64_t m2 = 4294944443ULL;

// a * b modulo m = 2**32 - c, for a, b < m, without a 64-bit division
template <std::uint64_t m>
constexpr std::uint64_t mulmod(std::uint64_t a, std::uint64_t b)
{
    constexpr std::uint64_t c = (std::uint64_t{1} << 32) - m;
    std::uint64_t x = a * b;
    x = (x >> 32) * c + (x & 0xffffffffULL);
    x = (x >> 32) * c + (x & 0xffffffffULL);
    return x >= m ? x - m : x;
}

template <std::uint64_t m>
constexpr std::uint64_t addmod(std::uint64_t a, std::uint64_t b)
{
    const std::uint64_t x = a + b;
    return x >= m ? x - m : x;
}

template <std::uint64_t m>
constexpr Mat3 matmul(const Mat3 &a, const Mat3 &b)
{
    Mat3 c{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            std::uint64_t acc = 0;
            for (int k = 0; k < 3; ++k) {
                acc = addmod<m>(acc, mulmod<m>(a[i][k], b[k][j]));
            }
            c[i][j] = static_cast<std::uint32_t>(acc);
        }
    }
    return c;
}

// the state is the three last values, the oldest first, as in oneMKL
inline constexpr Mat3 a1{
    {{0, 1, 0},
     {0, 0, 1},
     {static_cast<std::uint32_t>(m1 - 810728), 1403580, 0}}};
inline constexpr Mat3 a2{
    {{0, 1, 0},
     {0, 0, 1},
     {static_cast<std::uint32_t>(m2 - 1370589), 0, 527612}}};

template <std::uint64_t m>
inline void matvec(std::uint32_t s[3], const Mat3 &a)
{
    std::uint32_t r[3];
    for (int i = 0; i < 3; ++i) {
        std::uint64_t acc = 0;
        for (int j = 0; j < 3; ++j) {
            acc = addmod<m>(acc, mulmod<m>(a[i][j], s[j]));
        }
        r[i] = static_cast<std::uint32_t>(acc);
    }
    s[0] = r[0];
    s[1] = r[1];
    s[2] = r[2];
}

// The jumps by d * 16**g substreams, for the hexadecimal digits d = 1..15
// of the low 8 bits of the substream index, and by 2**k substreams for the
// bits k above. The low bits differ between neighbouring work-items, so a
// product per bit would run for each of them on a GPU, and a table of
// hexadecimal digits for every bit is larger with no gain in speed.
struct JumpTable
{
    std::array<std::array<Mat3, 15>, 2> hex;
    std::array<Mat3, 56> bits;
};

template <std::uint64_t m>
constexpr JumpTable table(Mat3 a)
{
    for (int i = 0; i < 76; ++i) {
        a = matmul<m>(a, a);
    }
    JumpTable t{};
    for (std::size_t g = 0; g < 2; ++g) {
        t.hex[g][0] = a;
        for (std::size_t d = 1; d < 15; ++d) {
            t.hex[g][d] = matmul<m>(t.hex[g][d - 1], a);
        }
        a = matmul<m>(t.hex[g][14], a);
    }
    for (std::size_t k = 0; k < 56; ++k) {
        t.bits[k] = a;
        a = matmul<m>(a, a);
    }
    return t;
}

inline constexpr JumpTable jumps1 = table<m1>(a1);
inline constexpr JumpTable jumps2 = table<m2>(a2);

// Moves the component `s` ahead by `w` substreams
template <std::uint64_t m>
inline void jump(std::uint32_t s[3], const JumpTable &t, std::uint64_t w)
{
    for (std::size_t g = 0; g < 2; ++g, w >>= 4) {
        const unsigned d = static_cast<unsigned>(w & 15);
        if (d != 0) {
            matvec<m>(s, t.hex[g][d - 1]);
        }
    }
    for (std::size_t k = 0; w != 0; ++k, w >>= 1) {
        if (w & 1) {
            matvec<m>(s, t.bits[k]);
        }
    }
}
} // namespace mrg32k3a_jump

// L'Ecuyer's MRG32k3a combined multiple recursive generator, as implemented
// by the device RNG API of oneMKL or oneMath
struct MRG32k3a
{
    using engine_t = mkl_rng_dev::mrg32k3a<1>;
    using bitgen_t = Mrg32k3aBitGen<engine_t>;

    static constexpr bool ordered = false;

    // The elements a work-item produces in the strided layout. With 32, the
    // jump to a work-item's substream made a float32 standard_normal of
    // 2**28 values 1.6x slower on a GPU. 128 runs few work-items for a
    // mid-size draw of a rejection sampler, which can then be several times
    // slower than with Philox.
    static constexpr std::size_t items_per_work_item = 128;

    // Work-groups of one ran slower on CPU devices with work-items this long
    static constexpr bool scalar_on_cpu = false;

    // No make_block: the engine computes its values one after another
    static constexpr unsigned max_block_words = 0;

    // The seed words are the state at the start of the launch, the three
    // words of the first component, then those of the second. Work-item
    // `w` draws from substream `w`, which starts 2**76 * w values later, as
    // the substreams of L'Ecuyer et al.'s RngStreams.
    static bitgen_t make(const EngineState &state, std::uint64_t subsequence)
    {
        const auto word = [&state](std::size_t i) {
            return static_cast<std::uint32_t>(state.seed[i]);
        };
        std::uint32_t s1[3] = {word(0), word(1), word(2)};
        std::uint32_t s2[3] = {word(3), word(4), word(5)};
        mrg32k3a_jump::jump<mrg32k3a_jump::m1>(s1, mrg32k3a_jump::jumps1,
                                               subsequence);
        mrg32k3a_jump::jump<mrg32k3a_jump::m2>(s2, mrg32k3a_jump::jumps2,
                                               subsequence);
        return bitgen_t(engine_t({s1[0], s1[1], s1[2], s2[0], s2[1], s2[2]}));
    }
};
} // namespace dpnp::kernels::rng
