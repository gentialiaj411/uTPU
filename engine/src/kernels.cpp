#include "kernels.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string_view>

#include "utpu/fixed.hpp"

namespace utpu {

int PackedMatrix::code(int row, int col) const {
    const uint8_t* g = group_codes(row / kBlockRows, col / kWeightGroup);
    const int lane = row % kBlockRows, c = col % kWeightGroup;
    if (!int4) return static_cast<int8_t>(g[(c / 4) * 32 + lane * 4 + c % 4]);
    const uint8_t byte = g[(c / 8) * 32 + lane * 4 + c % 4];
    return (c % 8 < 4 ? byte & 15 : byte >> 4) - 8;
}

PackedMatrix pack_matrix(int rows, int cols, bool int4, std::span<const int8_t> codes,
                         std::span<const uint32_t> multiplier, std::span<const uint32_t> shift) {
    PackedMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.int4 = int4;
    m.groups = (cols + kWeightGroup - 1) / kWeightGroup;
    m.blocks = (rows + kBlockRows - 1) / kBlockRows;
    // Each group adds at most 2^31 / 127 < 2^25 to an output, so 64 groups always fit INT32 when no term is wide.
    if (m.groups > 64) throw std::runtime_error("matrix has too many weight groups");
    const std::size_t cells = static_cast<std::size_t>(m.blocks) * m.groups;
    m.codes.assign(cells * m.group_bytes(), int4 ? 0x88 : 0);
    m.multiplier.assign(cells * kBlockRows, 0);
    m.shift.assign(cells * kBlockRows, 1);
    m.row_sum.assign(cells * kBlockRows, 0);
    for (int r = 0; r < rows; ++r) {
        const int block = r / kBlockRows, lane = r % kBlockRows;
        for (int g = 0; g < m.groups; ++g) {
            const std::size_t s = m.scale_index(block, g) + lane;
            m.multiplier[s] = multiplier[static_cast<std::size_t>(r) * m.groups + g];
            m.shift[s] = shift[static_cast<std::size_t>(r) * m.groups + g];
            if (m.multiplier[s] >= (1u << 15) || m.shift[s] > 62) throw std::runtime_error("weight scale out of range");
            m.max_multiplier = std::max(m.max_multiplier, m.multiplier[s]);
            m.has_zero_shift |= m.shift[s] == 0;
            uint8_t* dst = m.codes.data() + (static_cast<std::size_t>(block) * m.groups + g) * m.group_bytes();
            for (int c = 0; c < kWeightGroup && g * kWeightGroup + c < cols; ++c) {
                const int v = codes[static_cast<std::size_t>(r) * cols + g * kWeightGroup + c];
                if (v < (int4 ? -8 : -127)) throw std::runtime_error("weight code out of range");
                m.row_sum[s] += v;
                if (!int4) {
                    dst[(c / 4) * 32 + lane * 4 + c % 4] = static_cast<uint8_t>(v);
                } else {
                    uint8_t& byte = dst[(c / 8) * 32 + lane * 4 + c % 4];
                    const auto u = static_cast<uint8_t>(v + 8);
                    byte = c % 8 < 4 ? static_cast<uint8_t>((byte & 0xF0) | u) : static_cast<uint8_t>((byte & 0x0F) | (u << 4));
                }
            }
        }
    }
    return m;
}

void QuantizedVector::resize(int cols) {
    const int groups = (cols + kWeightGroup - 1) / kWeightGroup;
    code.assign(static_cast<std::size_t>(groups) * kWeightGroup, 0);
    offset_code.assign(code.size(), 128);
    group_sum.assign(groups, 0);
    peak.assign((cols + kActivationGroup - 1) / kActivationGroup, 1);
}

void quantize_vector(const Kernels& k, const int32_t* x, int cols, QuantizedVector& out) {
    for (int begin = 0, g = 0; begin < cols; begin += kActivationGroup, ++g) {
        const int n = std::min(kActivationGroup, cols - begin);
        out.peak[g] = k.peak_abs(x + begin, n);
        k.quantize(x + begin, n, out.peak[g], 127, out.code.data() + begin);
    }
    for (std::size_t i = 0; i < out.code.size(); ++i) out.offset_code[i] = static_cast<uint8_t>(out.code[i] + 128);
    for (std::size_t g = 0; g < out.group_sum.size(); ++g) {
        int32_t sum = 0;
        for (int c = 0; c < kWeightGroup; ++c) sum += out.code[g * kWeightGroup + c];
        out.group_sum[g] = sum;
    }
}

namespace {

void scalar_matvec_block(const PackedMatrix& w, int block, const QuantizedVector& a, int32_t* out) {
    for (int lane = 0; lane < kBlockRows; ++lane) {
        const int row = block * kBlockRows + lane;
        int64_t sum = 0;
        for (int g = 0; g < w.groups; ++g) {
            int32_t acc = 0;
            for (int c = 0; c < kWeightGroup; ++c) acc += a.code[g * kWeightGroup + c] * w.code(row, g * kWeightGroup + c);
            const std::size_t s = w.scale_index(block, g) + lane;
            const int64_t product = fixed::wrap_mul(fixed::wrap_mul(acc, a.peak[g / 2]), w.multiplier[s]);
            sum += fixed::div_const(fixed::rshift_rne(product, w.shift[s]), 127);
        }
        if (sum != static_cast<int32_t>(sum)) throw std::overflow_error("linear output exceeds INT32");
        out[lane] = static_cast<int32_t>(sum);
    }
}

int32_t scalar_peak_abs(const int32_t* x, int n) {
    uint64_t peak = 1;
    for (int i = 0; i < n; ++i) peak = std::max(peak, fixed::magnitude(x[i]));
    return static_cast<int32_t>(std::min<uint64_t>(peak, INT32_MAX));
}

void scalar_quantize(const int32_t* x, int n, int32_t peak, int qmax, int8_t* code) {
    const int64_t recip = fixed::reciprocal(qmax, peak);
    for (int i = 0; i < n; ++i) code[i] = static_cast<int8_t>(fixed::clamp(fixed::mul_recip(x[i], recip), -qmax, qmax));
}

void scalar_key_dots(const int8_t* q, const int8_t* keys, int stride, int tokens, int32_t* out) {
    for (int t = 0; t < tokens; ++t, keys += stride) {
        int32_t acc = 0;
        for (int i = 0; i < stride; ++i) acc += q[i] * keys[i];
        out[t] = acc;
    }
}

int32_t scalar_rescale_scores(int32_t* score, const int32_t* peak, int tokens, int64_t scale, unsigned shift, int key_qmax) {
    int32_t best = INT32_MIN;
    for (int t = 0; t < tokens; ++t) {
        const int64_t product = fixed::wrap_mul(fixed::wrap_mul(score[t], peak[t]), scale);
        const int64_t s = fixed::div_const(fixed::div_const(fixed::rshift_rne(product, shift), 127), static_cast<uint32_t>(key_qmax));
        if (s != static_cast<int32_t>(s)) throw std::overflow_error("attention score exceeds INT32");
        score[t] = static_cast<int32_t>(s);
        best = std::max(best, score[t]);
    }
    return best;
}

void scalar_normalize(int32_t* prob, int tokens, int64_t recip) {
    for (int t = 0; t < tokens; ++t) prob[t] = static_cast<int32_t>(fixed::mul_recip(prob[t], recip));
}

void scalar_accumulate_values(const int32_t* prob, const int8_t* pairs, int head_size, int32_t peak, int64_t* sum) {
    for (int d = 0; d < head_size; ++d) {
        int32_t acc = 0;
        for (int t = 0; t < kValueGroup; ++t) acc += prob[t] * pairs[(t / 2) * head_size * 2 + d * 2 + t % 2];
        sum[d] += fixed::div_const(fixed::rshift_rne(int64_t{acc} * peak, 15), 127);
    }
}

void scalar_rotate(int32_t* x, const int16_t* cos, const int16_t* sin, int head_size) {
    for (int i = 0; i < head_size / 2; ++i) {
        const int64_t a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = static_cast<int32_t>(fixed::rshift_rne(a * cos[i] - b * sin[i], 15));
        x[2 * i + 1] = static_cast<int32_t>(fixed::rshift_rne(a * sin[i] + b * cos[i], 15));
    }
}

void scalar_rms_scale(const int32_t* x, const uint16_t* gamma, int n, const RmsScale& s, int32_t* out) {
    for (int i = 0; i < n; ++i) {
        const int64_t unit = fixed::mul_recip(x[i], s.recip);
        const int64_t scaled = fixed::rshift_rne(fixed::wrap_mul(unit, gamma[i]), s.gamma_bits);
        out[i] = static_cast<int32_t>(fixed::rshift_rne(fixed::wrap_mul(scaled, s.mult), s.shift));
    }
}

void scalar_swiglu(const int32_t* h1, const int32_t* h3, const int32_t* gate, int n, const SwigluScale& s, int32_t* out) {
    for (int i = 0; i < n; ++i) {
        const int64_t index = fixed::clamp(fixed::rshift_rne(fixed::wrap_mul(h1[i], s.index_mult), s.index_shift), -513, 513);
        const int64_t silu = static_cast<int32_t>(fixed::rshift_rne(int64_t{h1[i]} * gate[index + 513], 15));
        out[i] = static_cast<int32_t>(fixed::rshift_rne(fixed::wrap_mul(silu * h3[i], s.mult), s.shift));
    }
}

}  // namespace

const Kernels& scalar_kernels() {
    static const Kernels k{"scalar", scalar_matvec_block, scalar_peak_abs, scalar_quantize, scalar_key_dots,
                           scalar_rescale_scores, scalar_normalize, scalar_accumulate_values, scalar_rotate, scalar_rms_scale, scalar_swiglu};
    return k;
}

#if !defined(UTPU_X86)
const Kernels* avx2_kernels() { return nullptr; }
const Kernels* avxvnni_kernels() { return nullptr; }
#endif

const Kernels& best_kernels() {
    if (const Kernels* k = avxvnni_kernels()) return *k;
    if (const Kernels* k = avx2_kernels()) return *k;
    return scalar_kernels();
}

const Kernels* kernels_by_name(const char* name) {
    const std::string_view n = name;
    if (n.empty() || n == "auto") return &best_kernels();
    if (n == "scalar") return &scalar_kernels();
    if (n == "avx2") return avx2_kernels();
    if (n == "avxvnni") return avxvnni_kernels();
    return nullptr;
}

}  // namespace utpu
