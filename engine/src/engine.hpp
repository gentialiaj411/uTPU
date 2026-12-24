// Bit-exact integer decoder. Same arithmetic as firmware/host/numerics_v2/runq_runtime.py and rtl/decode/top_decode.sv.
#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "kernels.hpp"
#include "model.hpp"
#include "thread_pool.hpp"

namespace utpu {

struct EngineOptions {
    int threads = 1;
    const Kernels* kernels = nullptr;   // null: fastest this CPU supports
    int max_batch = 16;                 // most tokens one forward() can take
};

class Engine {
public:
    Engine(std::shared_ptr<const Model> model, EngineOptions options = {});

    // Appends `tokens` at the current position and runs them through one pass over the weights: each weight block is
    // loaded once and used for every token. Results are identical to feeding the tokens one at a time.
    // Returns logits as [tokens.size()][vocab], valid until the next call.
    std::span<const int32_t> forward(std::span<const int32_t> tokens);

    // Highest logit for token `i` of the last forward(); the lowest index wins ties, as in the RTL.
    int32_t argmax(int i = 0) const;

    // Drops everything from `position` on, e.g. after a rejected draft.
    void truncate(int position);
    int position() const { return position_; }
    const Model& model() const { return *model_; }
    const Kernels& kernels() const { return *k_; }
    int threads() const { return pool_.size(); }
    int max_batch() const { return max_batch_; }

private:
    struct LinearJob { const PackedMatrix* w; const QuantizedVector* in; int32_t* out; int out_stride; };

    void run_linear(std::span<const LinearJob> jobs, int n);
    void embed(int32_t token, int32_t* x) const;
    void rms_norm(const int32_t* x, const uint16_t* gamma, int32_t* out) const;
    void rope(int32_t* x, int heads, int position) const;
    // `slot` is the token's index in this batch. `rebuild` requantizes the whole open value block.
    void store_kv(int layer, int slot, bool rebuild, const int32_t* k, const int32_t* v);
    void attend(int layer, int slot, int head, const int32_t* q, int32_t* out) const;

    int32_t* row(AlignedVector<int32_t>& buffer, int stride, int i) const { return buffer.data() + static_cast<std::size_t>(i) * stride; }

    std::shared_ptr<const Model> model_;
    const Kernels* k_;
    ThreadPool pool_;
    int max_batch_, position_ = 0, batch_ = 0;
    int d_, h_, hs_, kvd_, vocab_, d_stride_, h_stride_, kv_stride_, vocab_stride_, key_stride_, blocks_;

    // KV cache. Values are kept twice: decoded to INT32, and requantized per 16-token block. The block being filled is
    // updated as tokens arrive, and each token of a batch gets its own copy of that block as of its position.
    AlignedVector<int8_t> keys_;           // [layer][kv_head][token][key_stride]
    AlignedVector<int32_t> key_peak_;      // [layer][kv_head][token]
    AlignedVector<int32_t> values_;        // [layer][kv_head][token][head_size]
    AlignedVector<int8_t> value_blocks_;   // [layer][kv_head][block][8][head_size][2]
    AlignedVector<int32_t> block_peak_;    // [layer][kv_head][block]
    AlignedVector<int8_t> open_blocks_;    // [slot][kv_head][8][head_size][2]
    AlignedVector<int32_t> open_peak_;     // [slot][kv_head]
    AlignedVector<int32_t> gate_;          // sigmoid table with its two asymptotes
    bool rebuild_ = false;

    AlignedVector<int32_t> x_, norm_, q_, key_, value_, att_, out_, h1_, h3_, logits_;
    std::vector<QuantizedVector> qd_, qh_;
};

}  // namespace utpu
