// The hot loops, each in three versions that must agree bit for bit: scalar (the readable reference), AVX2 and AVX-VNNI.
#pragma once
#include <cstdint>
#include <span>

#include "aligned.hpp"

namespace utpu {

inline constexpr int kWeightGroup = 32;       // columns that share one weight scale
inline constexpr int kActivationGroup = 64;   // columns that share one activation scale
inline constexpr int kBlockRows = 8;          // rows computed together: one int32 lane each
inline constexpr int kValueGroup = 16;        // tokens that share one attention-value scale

// A weight matrix repacked for the vector kernels. Within a (row block, weight group):
//   INT8: 8 vectors of 32 bytes. Vector j holds columns 4j..4j+3 of rows 0..7.
//   INT4: 4 vectors of 32 bytes, codes stored +8 so they are unsigned. Vector j holds columns 8j..8j+3 in the low
//         nibbles and 8j+4..8j+7 in the high nibbles.
struct PackedMatrix {
    int rows = 0, cols = 0, groups = 0, blocks = 0;
    bool int4 = false;
    AlignedVector<uint8_t> codes;
    AlignedVector<uint32_t> multiplier, shift;   // [block][group][kBlockRows]; shift already has the 16 removed
    AlignedVector<int32_t> row_sum;              // INT8 only: sum of codes, undoes the unsigned activation offset
    uint32_t max_multiplier = 0;
    bool has_zero_shift = false;                 // the vector rounding needs shift >= 1

    int group_bytes() const { return int4 ? 128 : 256; }
    const uint8_t* group_codes(int block, int group) const {
        return codes.data() + (static_cast<std::size_t>(block) * groups + group) * group_bytes();
    }
    std::size_t scale_index(int block, int group) const {
        return (static_cast<std::size_t>(block) * groups + group) * kBlockRows;
    }
    int code(int row, int col) const;            // unpacked, for the scalar kernel and tests
};

// Row-major codes in, packed matrix out. `multiplier` and `shift` are [row][group].
PackedMatrix pack_matrix(int rows, int cols, bool int4, std::span<const int8_t> codes,
                         std::span<const uint32_t> multiplier, std::span<const uint32_t> shift);

// One quantized activation vector, zero padded to whole weight groups.
struct QuantizedVector {
    AlignedVector<int8_t> code;
    AlignedVector<uint8_t> offset_code;   // code + 128
    AlignedVector<int32_t> peak;          // per activation group
    AlignedVector<int32_t> group_sum;     // sum of codes per weight group, undoes the INT4 weight offset

    void resize(int cols);
};

struct RmsScale { int64_t recip; unsigned gamma_bits; int64_t mult; unsigned shift; };
struct SwigluScale { int64_t index_mult; unsigned index_shift; int64_t mult; unsigned shift; };

struct Kernels {
    const char* name;
    // out[row] for the 8 rows of `block`. Every value fits INT32 (checked when the matrix is packed).
    void (*matvec_block)(const PackedMatrix& w, int block, const QuantizedVector& a, int32_t* out);
    int32_t (*peak_abs)(const int32_t* x, int n);                                    // max(1, max |x|)
    void (*quantize)(const int32_t* x, int n, int32_t peak, int qmax, int8_t* code); // one scale group
    // dot(q, keys[t]) for t < tokens. Both are zero padded to `stride`, a multiple of 32.
    void (*key_dots)(const int8_t* q, const int8_t* keys, int stride, int tokens, int32_t* out);
    // score[t] = dot[t] * peak[t] * scale / 2^shift / 127 / key_qmax, rounding at each division. Returns the maximum.
    int32_t (*rescale_scores)(int32_t* score, const int32_t* peak, int tokens, int64_t scale, unsigned shift, int key_qmax);
    // prob[t] = prob[t] * recip / 2^24 for non-negative prob.
    void (*normalize)(int32_t* prob, int tokens, int64_t recip);
    // sum[d] += (sum over t < 16 of prob[t] * code[t][d]) * peak / 2^15 / 127; codes are stored [t/2][d][t%2].
    void (*accumulate_values)(const int32_t* prob, const int8_t* pairs, int head_size, int32_t peak, int64_t* sum);
    // One head's rotation; cos and sin have head_size / 2 entries.
    void (*rotate)(int32_t* x, const int16_t* cos, const int16_t* sin, int head_size);
    void (*rms_scale)(const int32_t* x, const uint16_t* gamma, int n, const RmsScale& s, int32_t* out);
    // `gate` has 1027 entries: 0, the 1025-entry sigmoid table for [-512, 512], 32767.
    void (*swiglu)(const int32_t* h1, const int32_t* h3, const int32_t* gate, int n, const SwigluScale& s, int32_t* out);
};

const Kernels& scalar_kernels();
const Kernels* avx2_kernels();      // null when the build or this CPU lacks it
const Kernels* avxvnni_kernels();
const Kernels& best_kernels();
const Kernels* kernels_by_name(const char* name);

void quantize_vector(const Kernels& k, const int32_t* x, int cols, QuantizedVector& out);

}  // namespace utpu
