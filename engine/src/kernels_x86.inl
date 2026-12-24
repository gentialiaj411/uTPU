// Shared by kernels_avx2.cpp and kernels_avxvnni.cpp, which differ only in the integer dot product.
#include <immintrin.h>

#include <cstring>

#include "kernels.hpp"
#include "utpu/fixed.hpp"

namespace utpu {
namespace {

inline __m256i load(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

inline __m256i broadcast4(const void* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

// Four columns at a time, one activation quad against eight rows.
inline __m256i dot_int8(const uint8_t* w, const QuantizedVector& a, int g, const int32_t* row_sum) {
#if UTPU_VNNI
    // vpdpbusd wants an unsigned left operand, so use a+128 and subtract 128 * sum(w) afterwards.
    const uint8_t* x = a.offset_code.data() + g * kWeightGroup;
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 8; ++j) acc = _mm256_dpbusd_avx_epi32(acc, broadcast4(x + 4 * j), load(w + 32 * j));
    return _mm256_sub_epi32(acc, _mm256_slli_epi32(load(row_sum), 7));
#else
    // The offset trick would saturate vpmaddubsw (255*127*2 > 32767). |a| * sign(w, a) stays at 127*127*2 = 32258.
    (void)row_sum;
    const int8_t* x = a.code.data() + g * kWeightGroup;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 8; ++j) {
        const __m256i v = broadcast4(x + 4 * j);
        const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(load(w + 32 * j), v));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
    }
    return acc;
#endif
}

inline __m256i dot_int4(const uint8_t* w, const QuantizedVector& a, int g) {
    // Codes are stored +8, so the weights are the unsigned operand and the correction 8 * sum(a) is the same for all rows.
    const int8_t* x = a.code.data() + g * kWeightGroup;
    const __m256i nibble = _mm256_set1_epi8(15);
    const __m256i correction = _mm256_set1_epi32(8 * a.group_sum[g]);
#if UTPU_VNNI
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
        const __m256i bytes = load(w + 32 * j);
        acc = _mm256_dpbusd_avx_epi32(acc, _mm256_and_si256(bytes, nibble), broadcast4(x + 8 * j));
        acc = _mm256_dpbusd_avx_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble), broadcast4(x + 8 * j + 4));
    }
#else
    // Each step adds at most 15*127*2 = 3810 per 16-bit lane, so all eight fit (30480) before widening once.
    __m256i narrow = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
        const __m256i bytes = load(w + 32 * j);
        narrow = _mm256_add_epi16(narrow, _mm256_maddubs_epi16(_mm256_and_si256(bytes, nibble), broadcast4(x + 8 * j)));
        narrow = _mm256_add_epi16(narrow, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble),
                                                               broadcast4(x + 8 * j + 4)));
    }
    const __m256i acc = _mm256_madd_epi16(narrow, _mm256_set1_epi16(1));
#endif
    return _mm256_sub_epi32(acc, correction);
}

// Round half to even: add half - 1, plus one more when the truncated quotient is odd. Needs shift >= 1.
inline __m256i round_shift(__m256i mag, __m256i shift) {
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i odd = _mm256_and_si256(_mm256_srlv_epi64(mag, shift), one);
    const __m256i below_half = _mm256_sub_epi64(_mm256_sllv_epi64(one, _mm256_sub_epi64(shift, one)), one);
    return _mm256_srlv_epi64(_mm256_add_epi64(mag, _mm256_add_epi64(below_half, odd)), shift);
}

// The same with one shift for all lanes.
struct RoundShift {
    __m128i shift;
    __m256i below_half, one = _mm256_set1_epi64x(1);
    explicit RoundShift(unsigned s) : shift(_mm_cvtsi32_si128(static_cast<int>(s))), below_half(_mm256_set1_epi64x((int64_t{1} << (s - 1)) - 1)) {}
    __m256i operator()(__m256i mag) const {
        const __m256i odd = _mm256_and_si256(_mm256_srl_epi64(mag, shift), one);
        return _mm256_srl_epi64(_mm256_add_epi64(mag, _mm256_add_epi64(below_half, odd)), shift);
    }
};

// round(r / 127) = floor((r + 63) / 127); 127 is odd, so there are no ties. With M = ceil(2^38 / 127) = 2164392969,
// 127 * M = 2^38 + 119, and floor(n * M / 2^38) is exact while 119 * n < 2^38. That holds for n up to 2^31 + 63.
inline __m256i divide127(__m256i r) {
    return _mm256_srli_epi64(_mm256_mul_epu32(_mm256_add_epi64(r, _mm256_set1_epi64x(63)), _mm256_set1_epi64x(2164392969LL)), 38);
}

// The same for 7: 7 * 2454267027 = 2^34 + 5, exact for r + 3 < 2^31.
inline __m256i divide7(__m256i r) {
    return _mm256_srli_epi64(_mm256_mul_epu32(_mm256_add_epi64(r, _mm256_set1_epi64x(3)), _mm256_set1_epi64x(2454267027LL)), 34);
}

inline __m256i apply_sign(__m256i mag, __m256i sign) { return _mm256_sub_epi64(_mm256_xor_si256(mag, sign), sign); }
inline __m256i sign64(__m256i x) { return _mm256_cmpgt_epi64(_mm256_setzero_si256(), x); }
inline __m256i abs64(__m256i x) { return apply_sign(x, sign64(x)); }
inline __m256i widen(const int32_t* p) { return _mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }

// 64-bit x 32-bit product, modulo 2^64.
inline __m256i mul64x32(__m256i a, __m256i b32) {
    return _mm256_add_epi64(_mm256_mul_epu32(a, b32), _mm256_slli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b32), 32));
}

inline __m128i low_halves(__m256i x) {
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)));
}
inline void store_low(int32_t* p, __m256i x) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), low_halves(x)); }

// Values with any bit at or above 31 are outside the range where divide127 is exact.
inline bool any_wide(__m256i x) { return !_mm256_testz_si256(x, _mm256_set1_epi64x(static_cast<int64_t>(~uint64_t{0} << 31))); }

// divide127(round_shift(acc * peak * mult, shift)) with the sign restored. `wide` collects the shifted values so the
// caller can redo the block in scalar code when any_wide.
inline __m256i rescale4(__m256i mag, __m256i sign, __m256i peak, __m256i mult, __m256i shift, __m256i& wide) {
    const __m256i r = round_shift(mul64x32(_mm256_mul_epu32(mag, peak), mult), shift);
    wide = _mm256_or_si256(wide, r);
    return apply_sign(divide127(r), sign);
}

void matvec_block(const PackedMatrix& w, int block, const QuantizedVector& a, int32_t* out) {
    // acc < 2^19, multiplier < 2^15 and peak < 2^28, so the product is below 2^62 and adding half (<= 2^61) cannot wrap.
    bool safe = !w.has_zero_shift;
    for (int32_t p : a.peak) safe &= p < (1 << 28);
    if (!safe) return scalar_kernels().matvec_block(w, block, a, out);

    __m256i sum_lo = _mm256_setzero_si256(), sum_hi = _mm256_setzero_si256(), wide = _mm256_setzero_si256();
    for (int g = 0; g < w.groups; ++g) {
        const std::size_t s = w.scale_index(block, g);
        const uint8_t* codes = w.group_codes(block, g);
        const __m256i acc = w.int4 ? dot_int4(codes, a, g) : dot_int8(codes, a, g, w.row_sum.data() + s);
        const __m256i mag = _mm256_abs_epi32(acc), sign = _mm256_srai_epi32(acc, 31);
        const __m256i mult = load(w.multiplier.data() + s), shift = load(w.shift.data() + s);
        const __m256i peak = _mm256_set1_epi64x(a.peak[g / 2]);
        sum_lo = _mm256_add_epi64(sum_lo, rescale4(_mm256_cvtepu32_epi64(_mm256_castsi256_si128(mag)),
                                                   _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sign)), peak,
                                                   _mm256_cvtepu32_epi64(_mm256_castsi256_si128(mult)),
                                                   _mm256_cvtepu32_epi64(_mm256_castsi256_si128(shift)), wide));
        sum_hi = _mm256_add_epi64(sum_hi, rescale4(_mm256_cvtepu32_epi64(_mm256_extracti128_si256(mag, 1)),
                                                   _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sign, 1)), peak,
                                                   _mm256_cvtepu32_epi64(_mm256_extracti128_si256(mult, 1)),
                                                   _mm256_cvtepu32_epi64(_mm256_extracti128_si256(shift, 1)), wide));
    }
    if (any_wide(wide)) return scalar_kernels().matvec_block(w, block, a, out);
    store_low(out, sum_lo);
    store_low(out + 4, sum_hi);
}

int32_t peak_abs(const int32_t* x, int n) {
    __m256i peak = _mm256_set1_epi32(1);
    int i = 0;
    for (; i + 8 <= n; i += 8) peak = _mm256_max_epu32(peak, _mm256_abs_epi32(load(x + i)));
    alignas(32) uint32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), peak);
    uint32_t best = static_cast<uint32_t>(scalar_kernels().peak_abs(x + i, n - i));
    for (uint32_t v : lanes) best = v > best ? v : best;
    return static_cast<int32_t>(best > INT32_MAX ? INT32_MAX : best);
}

void quantize(const int32_t* x, int n, int32_t peak, int qmax, int8_t* code) {
    const __m256i recip = _mm256_set1_epi64x(fixed::reciprocal(qmax, peak));   // at most 127 << 24, so 32 bits
    const __m256i one = _mm256_set1_epi64x(1), below_half = _mm256_set1_epi64x((1 << 23) - 1);
    const __m256i top = _mm256_set1_epi32(qmax);
    const auto scale = [&](__m256i mag) {
        const __m256i p = _mm256_mul_epu32(mag, recip);
        const __m256i odd = _mm256_and_si256(_mm256_srli_epi64(p, 24), one);
        return _mm256_srli_epi64(_mm256_add_epi64(p, _mm256_add_epi64(below_half, odd)), 24);
    };
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i v = load(x + i), mag = _mm256_abs_epi32(v);
        const __m256i even = scale(mag), odd = scale(_mm256_srli_epi64(mag, 32));
        // |x| <= peak, so results are at most qmax + 1 and fit the low half of each lane
        const __m256i q = _mm256_min_epu32(_mm256_or_si256(even, _mm256_slli_epi64(odd, 32)), top);
        const __m256i r = _mm256_sign_epi32(q, v);
        const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(code + i), _mm_packs_epi16(words, words));
    }
    scalar_kernels().quantize(x + i, n - i, peak, qmax, code + i);
}

void key_dots(const int8_t* q, const int8_t* keys, int stride, int tokens, int32_t* out) {
    for (int t = 0; t < tokens; ++t, keys += stride) {
        __m256i acc = _mm256_setzero_si256();
        for (int i = 0; i < stride; i += 32) {
            const __m256i a = load(q + i), mag = _mm256_abs_epi8(a), b = _mm256_sign_epi8(load(keys + i), a);
#if UTPU_VNNI
            acc = _mm256_dpbusd_avx_epi32(acc, mag, b);
#else
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(mag, b), _mm256_set1_epi16(1)));
#endif
        }
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        out[t] = _mm_cvtsi128_si32(s);
    }
}

int32_t rescale_scores(int32_t* score, const int32_t* peak, int tokens, int64_t scale, unsigned shift, int key_qmax) {
    // |score| < 2^20 (64 products of 127 * 127), so the check below keeps the full product under 2^62.
    const auto top = static_cast<unsigned __int128>(peak_abs(peak, tokens)) * static_cast<uint64_t>(scale) << 20;
    int32_t best = INT32_MIN;
    int t = 0;
    if (shift >= 1 && scale >= 0 && top >> 62 == 0) {
        const RoundShift round(shift);
        const __m256i lo = _mm256_set1_epi64x(scale & 0xFFFFFFFF), hi = _mm256_set1_epi64x(scale >> 32);
        __m256i running = _mm256_set1_epi32(INT32_MIN);
        for (; t + 4 <= tokens; t += 4) {
            const __m256i s = widen(score + t), sign = sign64(s);
            const __m256i sp = _mm256_mul_epu32(apply_sign(s, sign), widen(peak + t));
            const __m256i r = round(_mm256_add_epi64(mul64x32(sp, lo), _mm256_slli_epi64(_mm256_mul_epu32(sp, hi), 32)));
            if (any_wide(r)) break;   // scalar finishes the row from here
            const __m256i q = divide127(r);
            const __m128i v = low_halves(apply_sign(key_qmax == 7 ? divide7(q) : divide127(q), sign));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(score + t), v);
            running = _mm256_max_epi32(running, _mm256_set_m128i(v, v));
        }
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), running);
        for (int32_t v : lanes) best = v > best ? v : best;
    }
    const int32_t rest = scalar_kernels().rescale_scores(score + t, peak + t, tokens - t, scale, shift, key_qmax);
    return rest > best ? rest : best;
}

void normalize(int32_t* prob, int tokens, int64_t recip) {
    int t = 0;
    if (recip >> 31 == 0) {
        const __m256i factor = _mm256_set1_epi64x(recip);
        const RoundShift round(24);
        for (; t + 4 <= tokens; t += 4) store_low(prob + t, round(_mm256_mul_epu32(widen(prob + t), factor)));
    }
    scalar_kernels().normalize(prob + t, tokens - t, recip);
}

void accumulate_values(const int32_t* prob, const int8_t* pairs, int head_size, int32_t peak, int64_t* sum) {
    // |acc| <= 16 * 32767 * 127 < 2^26, so below this peak the shifted product stays under 2^31.
    if (head_size % 8 || peak >= 1 << 20) return scalar_kernels().accumulate_values(prob, pairs, head_size, peak, sum);
    __m256i p[kValueGroup / 2];
    for (int t = 0; t < kValueGroup; t += 2) p[t / 2] = _mm256_set1_epi32((prob[t] & 0xFFFF) | (prob[t + 1] << 16));
    const __m256i scale = _mm256_set1_epi64x(peak);
    const RoundShift round(15);
    const auto add = [&](int64_t* dst, __m128i acc) {
        const __m256i v = _mm256_cvtepi32_epi64(acc), sign = sign64(v);
        const __m256i q = apply_sign(divide127(round(_mm256_mul_epu32(apply_sign(v, sign), scale))), sign);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi64(load(dst), q));
    };
    for (int d = 0; d < head_size; d += 8) {
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < kValueGroup / 2; ++j) {
            const auto* row = reinterpret_cast<const __m128i*>(pairs + j * head_size * 2 + d * 2);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p[j], _mm256_cvtepi8_epi16(_mm_loadu_si128(row))));
        }
        add(sum + d, _mm256_castsi256_si128(acc));
        add(sum + d + 4, _mm256_extracti128_si256(acc, 1));
    }
}

void rotate(int32_t* x, const int16_t* cos, const int16_t* sin, int head_size) {
    if (head_size % 8) return scalar_kernels().rotate(x, cos, sin, head_size);
    const RoundShift round(15);
    const auto signed_round = [&](__m256i v) { return apply_sign(round(abs64(v)), sign64(v)); };
    for (int i = 0; i < head_size / 2; i += 4) {
        const __m256i v = load(x + 2 * i), a = v, b = _mm256_srli_epi64(v, 32);   // vpmuldq reads the low half of each lane
        const __m256i c = _mm256_cvtepi16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cos + i)));
        const __m256i s = _mm256_cvtepi16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sin + i)));
        const __m256i re = signed_round(_mm256_sub_epi64(_mm256_mul_epi32(a, c), _mm256_mul_epi32(b, s)));
        const __m256i im = signed_round(_mm256_add_epi64(_mm256_mul_epi32(a, s), _mm256_mul_epi32(b, c)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + 2 * i), _mm256_blend_epi32(re, _mm256_slli_epi64(im, 32), 0xAA));
    }
}

void rms_scale(const int32_t* x, const uint16_t* gamma, int n, const RmsScale& s, int32_t* out) {
    // Checked against the actual peak: unit >> gamma_bits < 2^15, so x * recip < 2^55, unit < 2^31 and the gamma step < 2^31.
    const auto unit_top = static_cast<unsigned __int128>(peak_abs(x, n)) * static_cast<uint64_t>(s.recip);
    int i = 0;
    if (s.recip >= 0 && s.gamma_bits >= 1 && s.gamma_bits <= 16 && (unit_top >> (24 + s.gamma_bits)) < (1u << 15) &&
        s.mult >= 0 && s.mult < (int64_t{1} << 31) && s.shift >= 1) {
        const __m256i lo = _mm256_set1_epi64x(s.recip & 0xFFFFFFFF), hi = _mm256_set1_epi64x(s.recip >> 32), mult = _mm256_set1_epi64x(s.mult);
        const RoundShift by24(24), by_gamma(s.gamma_bits), by_norm(s.shift);
        for (; i + 4 <= n; i += 4) {
            const __m256i v = widen(x + i), sign = sign64(v), mag = apply_sign(v, sign);
            const __m256i unit = by24(_mm256_add_epi64(_mm256_mul_epu32(mag, lo), _mm256_slli_epi64(_mm256_mul_epu32(mag, hi), 32)));
            const __m256i g = _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gamma + i)));
            store_low(out + i, apply_sign(by_norm(_mm256_mul_epu32(by_gamma(_mm256_mul_epu32(unit, g)), mult)), sign));
        }
    }
    scalar_kernels().rms_scale(x + i, gamma + i, n - i, s, out + i);
}

void swiglu(const int32_t* h1, const int32_t* h3, const int32_t* gate, int n, const SwigluScale& s, int32_t* out) {
    const auto top = static_cast<unsigned __int128>(static_cast<uint64_t>(peak_abs(h1, n)) * static_cast<uint64_t>(peak_abs(h3, n))) *
                     static_cast<uint64_t>(s.mult);
    int i = 0;
    if (s.index_mult >= 0 && s.index_mult < (int64_t{1} << 31) && s.index_shift >= 1 && s.mult >= 0 && s.mult < (int64_t{1} << 31) &&
        s.shift >= 1 && top >> 62 == 0) {
        const __m256i index_mult = _mm256_set1_epi64x(s.index_mult), mult = _mm256_set1_epi64x(s.mult), limit = _mm256_set1_epi64x(513);
        const RoundShift by_index(s.index_shift), by15(15), by_out(s.shift);
        for (; i + 4 <= n; i += 4) {
            const __m256i a = widen(h1 + i), b = widen(h3 + i), sa = sign64(a), sb = sign64(b);
            const __m256i ma = apply_sign(a, sa), mb = apply_sign(b, sb);
            __m256i index = by_index(_mm256_mul_epu32(ma, index_mult));
            index = _mm256_blendv_epi8(index, limit, _mm256_cmpgt_epi64(index, limit));
            const __m256i at = _mm256_add_epi64(apply_sign(index, sa), limit);
            const __m256i g = _mm256_cvtepi32_epi64(_mm256_i64gather_epi32(gate, at, 4));
            const __m256i silu = by15(_mm256_mul_epu32(ma, g));
            store_low(out + i, apply_sign(by_out(mul64x32(_mm256_mul_epu32(silu, mb), mult)), _mm256_xor_si256(sa, sb)));
        }
    }
    scalar_kernels().swiglu(h1 + i, h3 + i, gate, n - i, s, out + i);
}

}  // namespace
}  // namespace utpu
