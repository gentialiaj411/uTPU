// The drafting loop: guess, let the board check, keep what was right. The text is the same as one token at a time,
// because only tokens the board's own model chose are ever added to it.
#pragma once
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "board_client.hpp"
#include "drafter.hpp"

namespace utpu {

struct GenerateOptions {
    int limit = 0;                  // stop when prompt plus story reach this many tokens. 0: the board's context
    int tokens_per_pass = 4;        // capped by what the board supports. 1 is ordinary decoding
    double min_chance = 0;          // stop guessing when the chance that all guesses so far are right is lower
    // Read the prompt without guessing and give its last token a pass of its own, as the study counts. Slightly slower.
    bool count_like_study = false;
};

struct Pass {
    int position, given, guesses, accepted;
    int written;                    // tokens this pass added to the text
    uint32_t board_cycles;
    Time host;                      // the PC's own time: everything outside the connection, including `emit`
};

struct Generated {
    std::vector<int32_t> text;      // prompt and story, without the token that ended it
    std::vector<Pass> passes;
    bool ended = false;             // the model ended the story, rather than reaching the limit
    int restarts = 0;               // times the board lost the text and was given it again
};

// Receives new tokens in order. `guessed` of them, from the front, were accepted guesses.
using Emit = std::function<void(std::span<const int32_t> tokens, int guessed)>;

// The drafter may be null. Throws LinkError or ConnectionError; everything emitted before that is correct.
Generated generate(BoardClient& board, const MeteredConnection& connection, const Drafter* drafter, std::span<const int32_t> prompt,
                   const GenerateOptions& options, const Emit& emit = {});

}  // namespace utpu
