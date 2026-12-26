// Finds a board that computes with wrong weights. Every other check covers the serial line or the board's own state. If the flash holds another image,
// or is read wrongly, the board still answers in perfect order, with a wrong text. So before the first text the PC lets it read a short known one and
// compares the choices and logits with the C++ engine's. Every pass uses every layer's weights, so gross mistakes cannot stay hidden. One wrong byte can.
#pragma once
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "board_client.hpp"

namespace utpu {

struct KnownAnswer { int32_t token, next, logit; };       // the model's choice after `token` and all before it, and that choice's logit

inline std::vector<KnownAnswer> load_known_answers(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read the known answers in " + path.string());
    std::vector<KnownAnswer> out;
    for (KnownAnswer a; in >> a.token >> a.next >> a.logit;) out.push_back(a);
    if (out.empty() || !in.eof()) throw std::runtime_error(path.string() + " is not a file of known answers");
    return out;
}

inline std::vector<KnownAnswer> record_known_answers(BoardClient& board, std::span<const int32_t> tokens) {
    std::vector<KnownAnswer> out;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const PassResult r = board.run(static_cast<int>(i), tokens.subspan(i, 1), 1);
        out.push_back({tokens[i], r.next, r.logit});
    }
    return out;
}

// A reply only has the last token's answer, so with four tokens per pass every fourth answer is compared..
inline void check_known_answers(BoardClient& board, std::span<const KnownAnswer> answers) {
    std::vector<int32_t> tokens;
    for (const KnownAnswer& a : answers) tokens.push_back(a.token);
    for (std::size_t at = 0; at < tokens.size();) {
        const std::size_t count = std::min(tokens.size() - at, static_cast<std::size_t>(std::min(board.info().max_count, 4)));
        const PassResult r = board.run(static_cast<int>(at), std::span(tokens).subspan(at, count), static_cast<int>(count));
        at += count;
        if (r.next != answers[at - 1].next || r.logit != answers[at - 1].logit)
            throw std::runtime_error("the board computes wrong numbers: at position " + std::to_string(at - 1) + " it gave token " + std::to_string(r.next) + ", logit " + std::to_string(r.logit) +
                                     " instead of " + std::to_string(answers[at - 1].next) + ", " + std::to_string(answers[at - 1].logit) +
                                     ". Are the weights in the flash the right ones, and is its QUAD bit set (tools/board2/board_host.py info)?");
    }
}

}  // namespace utpu
