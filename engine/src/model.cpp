#include "model.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace utpu {
namespace {

constexpr char kMagic[8] = {'U', 'T', 'P', 'U', 'M', 'D', 'L', '1'};
constexpr int kTileRows = 16;

class Reader {
public:
    Reader(const uint8_t* data, std::size_t size) : data_(data), size_(size) {}
    const uint8_t* take(std::size_t n) {
        if (n > size_ - at_) throw std::runtime_error("model bundle is truncated");
        const uint8_t* p = data_ + at_;
        at_ += n;
        return p;
    }
    template <class T> std::vector<T> array(std::size_t n) {
        if (n > size_ / sizeof(T)) throw std::runtime_error("model bundle is truncated");
        std::vector<T> v(n);
        std::memcpy(v.data(), take(n * sizeof(T)), n * sizeof(T));
        return v;
    }
    std::size_t at() const { return at_; }
    std::size_t left() const { return size_ - at_; }

private:
    const uint8_t* data_;
    std::size_t size_, at_ = 0;
};

// The tile layout is documented in tools/decode/pack_decode_image.py: 16 rows at a time, all scales, then all codes.
PackedMatrix read_matrix(Reader& in, int rows, int cols, bool int4) {
    const int groups = (cols + kWeightGroup - 1) / kWeightGroup;
    const int row_bytes = int4 ? cols / 2 : cols;
    std::vector<int8_t> codes(static_cast<std::size_t>(rows) * cols);
    std::vector<uint32_t> mult(static_cast<std::size_t>(rows) * groups), shift(mult.size());
    for (int t0 = 0; t0 < rows; t0 += kTileRows) {
        for (int g = 0; g < groups; ++g)
            for (int r = t0; r < t0 + kTileRows; ++r) {
                const uint8_t* rec = in.take(3);
                if (r >= rows) continue;
                if (rec[2] < 16) throw std::runtime_error("weight shift below 16");
                mult[static_cast<std::size_t>(r) * groups + g] = rec[0] | rec[1] << 8;
                shift[static_cast<std::size_t>(r) * groups + g] = rec[2] - 16u;
            }
        for (int r = t0; r < t0 + kTileRows; ++r) {
            const uint8_t* src = in.take(row_bytes);
            if (r >= rows) continue;
            int8_t* dst = codes.data() + static_cast<std::size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                if (!int4) { dst[c] = static_cast<int8_t>(src[c]); continue; }
                const int nibble = c % 2 ? src[c / 2] >> 4 : src[c / 2] & 15;
                dst[c] = static_cast<int8_t>(nibble >= 8 ? nibble - 16 : nibble);
            }
        }
    }
    return pack_matrix(rows, cols, int4, codes, mult, shift);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("invalid model bundle: ") + what);
}

void validate(const ModelParams& p) {
    const auto in = [](int64_t v, int64_t lo, int64_t hi) { return v >= lo && v <= hi; };
    require(in(p.dim, 1, 2048) && in(p.hidden, 1, 2048), "dimensions");
    require(in(p.layers, 1, 256) && in(p.vocab, 1, 65536) && in(p.max_seq, 1, 4096), "layers, vocabulary or context");
    require(in(p.heads, 1, 64) && in(p.kv_heads, 1, p.heads) && p.heads % p.kv_heads == 0, "head counts");
    // One activation scale covers a whole head, which is what the reference and the RTL assume.
    require(in(p.head_size, 2, kActivationGroup) && p.head_size % 2 == 0 && p.head_size * p.heads == p.dim, "head size");
    require(p.kv_bits == 4 || p.kv_bits == 8, "KV cache width");
    require(p.dim % 2 == 0 && p.hidden % 2 == 0, "odd dimensions");
    require(p.score_shift >= 16 && p.swiglu_shift >= 16, "scale shifts");
    for (int64_t s : {p.gamma_bits, p.norm_shift, p.silu_shift, p.swiglu_shift, p.score_shift}) require(in(s, 0, 62), "shift range");
    require(p.eps > 0, "epsilon");
}

}  // namespace

Model load_model(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::vector<uint8_t> bytes(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("cannot read " + path.string());

    Reader head(bytes.data(), bytes.size());
    if (std::memcmp(head.take(sizeof kMagic), kMagic, sizeof kMagic) != 0) throw std::runtime_error("not a uTPU model bundle");
    Model m;
    std::memcpy(&m.p, head.take(sizeof m.p), sizeof m.p);
    const ModelParams& p = m.p;
    validate(p);
    m.rope_cos = head.array<int16_t>(p.max_seq * p.head_size / 2);
    m.rope_sin = head.array<int16_t>(p.max_seq * p.head_size / 2);
    m.sigmoid = head.array<uint16_t>(1025);
    m.exponent = head.array<uint16_t>(1025);
    require(static_cast<int64_t>(head.left()) == p.image_bytes, "image size");

    Reader image(bytes.data() + head.at(), head.left());
    const int d = static_cast<int>(p.dim), h = static_cast<int>(p.hidden), kv = static_cast<int>(p.kv_heads * p.head_size);
    m.classifier = read_matrix(image, static_cast<int>(p.vocab), d, p.cls4);
    require(static_cast<int64_t>(image.at()) == p.emb_scale_base, "embedding scale offset");
    const std::size_t scales = static_cast<std::size_t>(p.vocab) * m.classifier.groups;
    m.embedding_mult.resize(scales);
    m.embedding_shift.resize(scales);
    for (std::size_t i = 0; i < scales; ++i) {
        const uint8_t* rec = image.take(5);
        std::memcpy(&m.embedding_mult[i], rec, 4);
        m.embedding_shift[i] = rec[4];
    }
    require(static_cast<int64_t>(image.at()) == p.layers_base, "layer offset");
    m.layers.resize(p.layers);
    for (Layer& l : m.layers) {
        l.gamma_att = image.array<uint16_t>(d);
        l.wq = read_matrix(image, d, d, p.wq4);
        l.wk = read_matrix(image, kv, d, p.wk4);
        l.wv = read_matrix(image, kv, d, p.wv4);
        l.wo = read_matrix(image, d, d, p.wo4);
        l.gamma_ffn = image.array<uint16_t>(d);
        l.w1 = read_matrix(image, h, d, p.w14);
        l.w3 = read_matrix(image, h, d, p.w34);
        l.w2 = read_matrix(image, d, h, p.w24);
    }
    m.gamma_final = image.array<uint16_t>(d);
    require(image.left() == 0, "trailing image bytes");
    return m;
}

}  // namespace utpu
