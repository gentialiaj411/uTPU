// A model bundle: a small header and lookup tables, followed by the exact byte image the FPGA streams from flash.
// Written by tools/engine/bundle.py.
#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

#include "kernels.hpp"

namespace utpu {

// Field order is the file format. Keep it in step with FIELDS in tools/engine/bundle.py.
struct ModelParams {
    int64_t dim, hidden, layers, heads, kv_heads, head_size, vocab, max_seq, kv_bits;
    int64_t cls4, wq4, wk4, wv4, wo4, w14, w34, w24;
    int64_t emb_scale_base, layers_base, image_bytes;
    int64_t gamma_bits, norm_mult, norm_shift, eps;
    int64_t silu_mult, silu_shift, swiglu_mult, swiglu_shift, score_mult, score_shift;
};

struct Layer {
    std::vector<uint16_t> gamma_att, gamma_ffn;
    PackedMatrix wq, wk, wv, wo, w1, w3, w2;
};

struct Model {
    ModelParams p{};
    std::vector<int16_t> rope_cos, rope_sin;   // [max_seq][head_size / 2], Q15
    std::vector<uint16_t> sigmoid, exponent;   // 1025 entries each, Q15
    std::vector<Layer> layers;
    std::vector<uint16_t> gamma_final;
    PackedMatrix classifier;                   // also the token embedding: the codes are tied
    std::vector<uint32_t> embedding_mult;      // [vocab][group], full precision, unlike the classifier's own scales
    std::vector<uint8_t> embedding_shift;
};

Model load_model(const std::filesystem::path& path);

}  // namespace utpu
