#include "engine.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "utpu/fixed.hpp"

namespace utpu {
namespace {

constexpr int kMaxSeq = 4096;

int round_up(int n, int to) { return (n + to - 1) / to * to; }

int32_t narrow(int64_t v, const char* what) {
    if (v != static_cast<int32_t>(v)) throw std::overflow_error(what);
    return static_cast<int32_t>(v);
}

// The 15-bit multiplier the hardware uses: RNE(multiplier / 2^16).
int64_t small(int64_t multiplier) { return fixed::rshift_rne(multiplier, 16); }

// Quantizes `tokens` rows of values with a shared peak into the paired layout accumulate_values reads.
void write_value_rows(const Kernels& k, const int32_t* values, int first, int tokens, int hs, int32_t peak, int8_t* pairs) {
    int8_t code[kActivationGroup];
    for (int t = first; t < first + tokens; ++t) {
        k.quantize(values + t * hs, hs, peak, 127, code);
        for (int d = 0; d < hs; ++d) pairs[(t / 2) * hs * 2 + d * 2 + t % 2] = code[d];
    }
}

}  // namespace

Engine::Engine(std::shared_ptr<const Model> model, EngineOptions options)
    : model_(std::move(model)), k_(options.kernels ? options.kernels : &best_kernels()),
      pool_(std::max(1, options.threads)), max_batch_(std::max(1, options.max_batch)) {
    const ModelParams& p = model_->p;
    d_ = static_cast<int>(p.dim);
    h_ = static_cast<int>(p.hidden);
    hs_ = static_cast<int>(p.head_size);
    kvd_ = static_cast<int>(p.kv_heads * p.head_size);
    vocab_ = static_cast<int>(p.vocab);
    d_stride_ = round_up(d_, 16);        // kernels write whole 8-row blocks
    h_stride_ = round_up(h_, 16);
    kv_stride_ = round_up(kvd_, 16);
    vocab_stride_ = round_up(vocab_, 16);
    key_stride_ = round_up(hs_, 32);
    max_batch_ = std::min<int>(max_batch_, static_cast<int>(p.max_seq));

    const std::size_t slots = p.layers * p.kv_heads * p.max_seq;
    blocks_ = static_cast<int>((p.max_seq + kValueGroup - 1) / kValueGroup);
    const std::size_t blocks = p.layers * p.kv_heads * blocks_;
    keys_.assign(slots * key_stride_, 0);
    key_peak_.assign(slots, 1);
    values_.assign(slots * hs_, 0);
    value_blocks_.assign(blocks * kValueGroup * hs_, 0);
    block_peak_.assign(blocks, 1);

    const std::size_t n = max_batch_;
    open_blocks_.assign(n * p.kv_heads * kValueGroup * hs_, 0);
    open_peak_.assign(n * p.kv_heads, 1);
    gate_.assign(1027, 0);
    std::copy(model_->sigmoid.begin(), model_->sigmoid.end(), gate_.begin() + 1);
    gate_.back() = 32767;
    for (auto* b : {&x_, &norm_, &q_, &att_, &out_}) b->assign(n * d_stride_, 0);
    for (auto* b : {&key_, &value_}) b->assign(n * kv_stride_, 0);
    for (auto* b : {&h1_, &h3_}) b->assign(n * h_stride_, 0);
    logits_.assign(n * vocab_stride_, 0);
    qd_.resize(n);
    qh_.resize(n);
    for (auto& v : qd_) v.resize(d_);
    for (auto& v : qh_) v.resize(h_);
}

void Engine::truncate(int position) {
    if (position < 0 || position > position_) throw std::out_of_range("cannot truncate past the current position");
    if (position < position_) rebuild_ = true;   // the open value block may hold dropped tokens
    position_ = position;
}

void Engine::run_linear(std::span<const LinearJob> jobs, int n) {
    int total = 0;
    for (const LinearJob& j : jobs) total += j.w->blocks;
    pool_.parallel_for(total, std::max(4, total / (pool_.size() * 8)), [&](int begin, int end) {
        int base = 0;
        for (const LinearJob& j : jobs) {
            const int lo = std::max(begin - base, 0), hi = std::min(end - base, j.w->blocks);
            for (int b = lo; b < hi; ++b)
                for (int i = 0; i < n; ++i)   // reuse the block for every token while it is in cache
                    k_->matvec_block(*j.w, b, j.in[i], j.out + static_cast<std::size_t>(i) * j.out_stride + b * kBlockRows);
            base += j.w->blocks;
        }
    });
}

void Engine::embed(int32_t token, int32_t* x) const {
    const PackedMatrix& e = model_->classifier;
    for (int c = 0; c < d_; ++c) {
        const std::size_t s = static_cast<std::size_t>(token) * e.groups + c / kWeightGroup;
        x[c] = static_cast<int32_t>(fixed::rshift_rne(int64_t{e.code(token, c)} * model_->embedding_mult[s], model_->embedding_shift[s]));
    }
}

void Engine::rms_norm(const int32_t* x, const uint16_t* gamma, int32_t* out) const {
    const ModelParams& p = model_->p;
    uint64_t squares = 0;
    for (int i = 0; i < d_; ++i) squares += static_cast<uint64_t>(int64_t{x[i]} * x[i]);
    const int64_t mean = fixed::div_const(static_cast<int64_t>(squares), static_cast<uint32_t>(d_)) + p.eps;
    const uint64_t root = std::max<uint64_t>(1, fixed::isqrt(static_cast<unsigned __int128>(mean) << 30));
    k_->rms_scale(x, gamma, d_, {fixed::reciprocal(int64_t{1} << 30, static_cast<int64_t>(root)), static_cast<unsigned>(p.gamma_bits),
                                 p.norm_mult, static_cast<unsigned>(p.norm_shift)}, out);
}

void Engine::rope(int32_t* x, int heads, int position) const {
    const std::size_t at = static_cast<std::size_t>(position) * (hs_ / 2);
    for (int h = 0; h < heads; ++h) k_->rotate(x + h * hs_, model_->rope_cos.data() + at, model_->rope_sin.data() + at, hs_);
}

void Engine::store_kv(int layer, int slot, bool rebuild, const int32_t* k, const int32_t* v) {
    const ModelParams& p = model_->p;
    const int qmax = p.kv_bits == 8 ? 127 : 7, position = position_ + slot, in_block = position % kValueGroup;
    for (int head = 0; head < p.kv_heads; ++head) {
        const std::size_t lane = static_cast<std::size_t>(layer) * p.kv_heads + head, at = lane * p.max_seq + position;
        key_peak_[at] = k_->peak_abs(k + head * hs_, hs_);
        k_->quantize(k + head * hs_, hs_, key_peak_[at], qmax, keys_.data() + at * key_stride_);

        int8_t code[kActivationGroup];
        const int32_t peak = k_->peak_abs(v + head * hs_, hs_);
        k_->quantize(v + head * hs_, hs_, peak, qmax, code);
        int32_t* value = values_.data() + at * hs_;
        for (int i = 0; i < hs_; ++i) value[i] = static_cast<int32_t>(qmax == 7 ? fixed::div_const(int64_t{code[i]} * peak, 7) : fixed::div_const(int64_t{code[i]} * peak, 127));

        // Keep the open block quantized under the peak of the tokens seen so far. Only a new peak touches older rows.
        const std::size_t block = lane * blocks_ + position / kValueGroup;
        const int32_t* block_values = value - in_block * hs_;
        int8_t* pairs = value_blocks_.data() + block * kValueGroup * hs_;
        const int32_t row_peak = k_->peak_abs(value, hs_);
        if (in_block == 0 || (!rebuild && row_peak <= block_peak_[block])) {
            if (in_block == 0) block_peak_[block] = row_peak;
            write_value_rows(*k_, block_values, in_block, 1, hs_, block_peak_[block], pairs);
        } else {
            block_peak_[block] = rebuild ? k_->peak_abs(block_values, (in_block + 1) * hs_) : row_peak;
            write_value_rows(*k_, block_values, 0, in_block + 1, hs_, block_peak_[block], pairs);
        }
        // Later tokens of this batch may change the block's scale, so this token keeps the version it is allowed to see.
        const std::size_t open = static_cast<std::size_t>(slot) * p.kv_heads + head;
        open_peak_[open] = block_peak_[block];
        std::copy_n(pairs, kValueGroup * hs_, open_blocks_.data() + open * kValueGroup * hs_);
    }
}

void Engine::attend(int layer, int slot, int head, const int32_t* q, int32_t* out) const {
    const ModelParams& p = model_->p;
    const int tokens = position_ + slot + 1, kv_head = head / static_cast<int>(p.heads / p.kv_heads);
    const std::size_t lane = static_cast<std::size_t>(layer) * p.kv_heads + kv_head, base = lane * p.max_seq;

    // Scores at scale 1/64.
    alignas(32) int8_t code[kActivationGroup] = {};
    const int32_t q_peak = k_->peak_abs(q, hs_);
    k_->quantize(q, hs_, q_peak, 127, code);
    alignas(32) int32_t score[kMaxSeq], prob[kMaxSeq + kValueGroup];
    k_->key_dots(code, keys_.data() + base * key_stride_, key_stride_, tokens, score);
    const int32_t best = k_->rescale_scores(score, key_peak_.data() + base, tokens, fixed::wrap_mul(q_peak, small(p.score_mult)),
                                            static_cast<unsigned>(p.score_shift - 16), p.kv_bits == 8 ? 127 : 7);

    // Softmax: exp lookup on the distance below the best score, then one reciprocal for the row.
    int32_t total = 0;
    for (int t = 0; t < tokens; ++t) {
        prob[t] = model_->exponent[std::min<int64_t>(int64_t{best} - score[t], 1024)];
        total += prob[t];
    }
    k_->normalize(prob, tokens, fixed::reciprocal(32767, total));
    std::fill(prob + tokens, prob + round_up(tokens, kValueGroup), 0);

    // Weighted sum of values, one 16-token block at a time. The last block is the version this token may see.
    int64_t sum[kActivationGroup] = {};
    const int last = (tokens - 1) / kValueGroup;
    for (int b = 0; b < last; ++b)
        k_->accumulate_values(prob + b * kValueGroup, value_blocks_.data() + (lane * blocks_ + b) * kValueGroup * hs_, hs_,
                              block_peak_[lane * blocks_ + b], sum);
    const std::size_t open = static_cast<std::size_t>(slot) * p.kv_heads + kv_head;
    k_->accumulate_values(prob + last * kValueGroup, open_blocks_.data() + open * kValueGroup * hs_, hs_, open_peak_[open], sum);
    for (int i = 0; i < hs_; ++i) out[i] = narrow(sum[i], "attention value exceeds INT32");
}

std::span<const int32_t> Engine::forward(std::span<const int32_t> tokens) {
    const ModelParams& p = model_->p;
    const int n = static_cast<int>(tokens.size()), start = position_, heads = static_cast<int>(p.heads);
    if (n < 1 || n > max_batch_) throw std::invalid_argument("batch size out of range");
    if (start + n > p.max_seq) throw std::length_error("context is full");
    for (int32_t t : tokens)
        if (t < 0 || t >= vocab_) throw std::invalid_argument("token outside the vocabulary");

    // If this call throws half way, some layers have stored tokens that the position does not count.
    const bool rebuild = std::exchange(rebuild_, true);
    const SwigluScale gate_scale{p.silu_mult, static_cast<unsigned>(p.silu_shift), small(p.swiglu_mult), static_cast<unsigned>(p.swiglu_shift - 16)};
    for (int i = 0; i < n; ++i) embed(tokens[i], row(x_, d_stride_, i));

    const auto normalize = [&](const std::vector<uint16_t>& gamma) {
        for (int i = 0; i < n; ++i) {
            rms_norm(row(x_, d_stride_, i), gamma.data(), row(norm_, d_stride_, i));
            quantize_vector(*k_, row(norm_, d_stride_, i), d_, qd_[i]);
        }
    };
    const auto add_residual = [&] {
        for (int i = 0; i < n; ++i) {
            int32_t* x = row(x_, d_stride_, i);
            const int32_t* o = row(out_, d_stride_, i);
            for (int c = 0; c < d_; ++c) x[c] = static_cast<int32_t>(static_cast<uint32_t>(x[c]) + static_cast<uint32_t>(o[c]));
        }
    };

    for (int l = 0; l < p.layers; ++l) {
        const Layer& layer = model_->layers[l];
        normalize(layer.gamma_att);
        const LinearJob qkv[] = {{&layer.wq, qd_.data(), q_.data(), d_stride_},
                                 {&layer.wk, qd_.data(), key_.data(), kv_stride_},
                                 {&layer.wv, qd_.data(), value_.data(), kv_stride_}};
        run_linear(qkv, n);
        for (int i = 0; i < n; ++i) {
            rope(row(q_, d_stride_, i), heads, start + i);
            rope(row(key_, kv_stride_, i), static_cast<int>(p.kv_heads), start + i);
            store_kv(l, i, rebuild && i == 0, row(key_, kv_stride_, i), row(value_, kv_stride_, i));
        }
        pool_.parallel_for(n * heads, 1, [&](int begin, int end) {
            for (int j = begin; j < end; ++j) {
                const int i = j / heads, head = j % heads;
                attend(l, i, head, row(q_, d_stride_, i) + head * hs_, row(att_, d_stride_, i) + head * hs_);
            }
        });
        for (int i = 0; i < n; ++i) quantize_vector(*k_, row(att_, d_stride_, i), d_, qd_[i]);
        const LinearJob wo[] = {{&layer.wo, qd_.data(), out_.data(), d_stride_}};
        run_linear(wo, n);
        add_residual();

        normalize(layer.gamma_ffn);
        const LinearJob w13[] = {{&layer.w1, qd_.data(), h1_.data(), h_stride_}, {&layer.w3, qd_.data(), h3_.data(), h_stride_}};
        run_linear(w13, n);
        for (int i = 0; i < n; ++i) {
            k_->swiglu(row(h1_, h_stride_, i), row(h3_, h_stride_, i), gate_.data(), h_, gate_scale, row(h1_, h_stride_, i));
            quantize_vector(*k_, row(h1_, h_stride_, i), h_, qh_[i]);
        }
        const LinearJob w2[] = {{&layer.w2, qh_.data(), out_.data(), d_stride_}};
        run_linear(w2, n);
        add_residual();
    }
    normalize(model_->gamma_final);
    const LinearJob classify[] = {{&model_->classifier, qd_.data(), logits_.data(), vocab_stride_}};
    run_linear(classify, n);
    if (vocab_stride_ != vocab_)   // hand back a dense [n][vocab] array
        for (int i = 1; i < n; ++i)
            std::copy_n(logits_.data() + static_cast<std::size_t>(i) * vocab_stride_, vocab_, logits_.data() + static_cast<std::size_t>(i) * vocab_);
    rebuild_ = false;
    position_ += n;
    batch_ = n;
    return {logits_.data(), static_cast<std::size_t>(n) * vocab_};
}

int32_t Engine::argmax(int i) const {
    if (i < 0 || i >= batch_) throw std::out_of_range("no such token in the last batch");
    const int32_t* l = logits_.data() + static_cast<std::size_t>(i) * vocab_;
    return static_cast<int32_t>(std::max_element(l, l + vocab_) - l);   // first maximum
}

}  // namespace utpu
