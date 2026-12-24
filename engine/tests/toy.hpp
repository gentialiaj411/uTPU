// A stand-in for the language model. Its next token depends on every token the board holds, so one wrong token in the
// board's memory changes everything after it. That makes it a stricter check than a real model, and it needs no files.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "drafter.hpp"
#include "sim_board.hpp"
#include "vocabulary.hpp"

namespace toy {

inline uint64_t mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15u;
    return h ^ h >> 29;
}

inline int32_t next_token(std::span<const int32_t> held, int vocab) {
    uint64_t h = 1;
    for (int32_t t : held) h = mix(h, static_cast<uint64_t>(t) + 1);
    return static_cast<int32_t>(h % static_cast<uint64_t>(vocab));
}

class Model final : public utpu::BoardModel {
public:
    Model(int vocab, int context) : vocab_(vocab), memory_(static_cast<std::size_t>(context), 0) {}
    void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override {
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::size_t at = static_cast<std::size_t>(position) + i;
            memory_[at] = tokens[i];
            best[i] = next_token(std::span(memory_).first(at + 1), vocab_);
            logit[i] = best[i] * 1000 - 4'000'000;
        }
    }
    int vocab() const override { return vocab_; }
    int context() const override { return static_cast<int>(memory_.size()); }

private:
    int vocab_;
    std::vector<int32_t> memory_;
};

// One token at a time, straight from the model.
inline std::vector<int32_t> greedy(std::vector<int32_t> text, int vocab, int limit) {
    while (static_cast<int>(text.size()) < limit) {
        const int32_t next = next_token(text, vocab);
        if (utpu::ends_text(next)) break;
        text.push_back(next);
    }
    return text;
}

// Knows the answer and is right about two times in three.
class Drafter final : public utpu::Drafter {
public:
    explicit Drafter(int vocab) : vocab_(vocab) {}
    int propose(std::span<const int32_t> text, std::span<utpu::Guess> out) const override {
        std::vector<int32_t> seen(text.begin(), text.end());
        for (auto& g : out) {
            const int32_t right = next_token(seen, vocab_);
            const uint64_t dice = mix(static_cast<uint64_t>(right), seen.size() + 77);
            g = {dice % 3 ? right : static_cast<int32_t>(dice / 3 % static_cast<uint64_t>(vocab_)), 0.66};
            seen.push_back(g.token);
        }
        return static_cast<int>(out.size());
    }

private:
    int vocab_;
};

}  // namespace toy
