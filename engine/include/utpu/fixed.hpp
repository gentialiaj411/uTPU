// Exact integer arithmetic shared by every kernel. Mirrors firmware/host/numerics_v2/fixed.py, which the RTL also matches.
// Products wrap modulo 2^64 like NumPy int64, so they are formed in unsigned arithmetic.
#pragma once
#include <cstdint>

namespace utpu::fixed {

// Internal linkage on purpose: these are compiled into translation units with different -m flags, and one shared
// inline definition could put AVX2 code behind a call from the baseline build.
#define UTPU_FIXED [[maybe_unused]] static inline

UTPU_FIXED int64_t wrap_mul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

UTPU_FIXED uint64_t magnitude(int64_t x) { return x < 0 ? 0 - static_cast<uint64_t>(x) : static_cast<uint64_t>(x); }

UTPU_FIXED int64_t with_sign(uint64_t mag, bool negative) {
    return static_cast<int64_t>(negative ? 0 - mag : mag);
}

// Right shift, round to nearest, ties to even, symmetric around zero.
UTPU_FIXED int64_t rshift_rne(int64_t x, unsigned shift) {
    if (shift == 0) return x;
    const uint64_t mag = magnitude(x);
    if (shift > 63) return 0;
    const uint64_t q = mag >> shift;
    const uint64_t rem = mag - (q << shift);
    const uint64_t half = uint64_t{1} << (shift - 1);
    return with_sign(q + (rem > half || (rem == half && (q & 1))), x < 0);
}

// Division, round to nearest, ties to even. denominator > 0.
UTPU_FIXED int64_t div_rne(int64_t numerator, int64_t denominator) {
    const uint64_t mag = magnitude(numerator), d = static_cast<uint64_t>(denominator);
    const uint64_t q = mag / d, rem = mag % d;
    return with_sign(q + (rem * 2 > d || (rem * 2 == d && (q & 1))), numerator < 0);
}

// The Q24 reciprocal the hardware computes once per group: RNE((target << 24) / denominator).
UTPU_FIXED int64_t reciprocal(int64_t target, int64_t denominator) { return div_rne(target << 24, denominator); }

UTPU_FIXED int64_t mul_recip(int64_t value, int64_t recip) { return rshift_rne(wrap_mul(value, recip), 24); }

// The Q32 reciprocal div_const uses: round(2^32 / d), except that the reference's constant for 127 is rounded up.
// The difference shows only above 2^31, but matching the reference is the point.
UTPU_FIXED uint64_t recip32(uint32_t d) { return d == 127 ? 33818641 : ((uint64_t{1} << 32) + d / 2) / d; }

// Division by a model constant through a Q32 reciprocal and one +-1 correction, exactly as the RTL does it.
// Up to 2^31 this is true round-half-even. Above 2^31 it can be off by many units, and that error is part of the
// specification: the RMSNorm mean reaches it and the hardware reproduces it bit for bit.
UTPU_FIXED int64_t div_const(int64_t value, uint32_t d) {
    const uint64_t mag = magnitude(value), r = recip32(d);
    if (mag <= (uint64_t{1} << 31)) {
        int64_t q = rshift_rne(static_cast<int64_t>(mag * r), 32);
        const int64_t m = static_cast<int64_t>(mag), diff = m - q * d;
        const int64_t twice = 2 * (diff < 0 ? -diff : diff);
        const bool odd = q & 1;
        if (twice > d) q += diff > 0 ? 1 : -1;
        else if (twice == d && odd && diff < 0) q -= 1;
        return value < 0 ? -q : q;
    }
    const unsigned __int128 product = static_cast<unsigned __int128>(mag) * r + (uint64_t{1} << 31);
    __int128 q = static_cast<__int128>(product >> 32);
    const __int128 diff = static_cast<__int128>(mag) - q * d;
    const __int128 twice = 2 * (diff < 0 ? -diff : diff);
    if (twice > d) q += diff > 0 ? 1 : -1;
    else if (twice == d && (q & 1) && diff < 0) q -= 1;
    return with_sign(static_cast<uint64_t>(q), value < 0);
}

// floor(sqrt(v)). Integer Newton iteration from above, so there is no floating point to trust.
UTPU_FIXED uint64_t isqrt(unsigned __int128 v) {
    if (v == 0) return 0;
    const uint64_t high = static_cast<uint64_t>(v >> 64), low = static_cast<uint64_t>(v);
    const int bits = high ? 128 - __builtin_clzll(high) : 64 - __builtin_clzll(low);
    unsigned __int128 x = static_cast<unsigned __int128>(1) << ((bits + 1) / 2);
    for (;;) {
        const unsigned __int128 y = (x + v / x) >> 1;
        if (y >= x) return static_cast<uint64_t>(x);
        x = y;
    }
}

UTPU_FIXED int64_t clamp(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : x > hi ? hi : x; }

#undef UTPU_FIXED
}  // namespace utpu::fixed
