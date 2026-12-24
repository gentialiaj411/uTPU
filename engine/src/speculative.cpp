#include "speculative.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

#include "vocabulary.hpp"

namespace utpu {
namespace {
constexpr int kMaxRestarts = 5;     // without a new token in between
}

Generated generate(BoardClient& board, const MeteredConnection& connection, const Drafter* drafter, std::span<const int32_t> prompt,
                   const GenerateOptions& options, const Emit& emit) {
    using Clock = std::chrono::steady_clock;
    const int context = board.info().context, limit = options.limit ? options.limit : context;
    const int most = std::clamp(options.tokens_per_pass, 1, board.info().max_count);
    if (prompt.empty()) throw std::invalid_argument("the prompt has no tokens");
    if (limit > context) throw std::invalid_argument("the limit is beyond the board's context");
    if (static_cast<int>(prompt.size()) >= limit) throw std::invalid_argument("the prompt leaves no room for a story");

    Generated out;
    out.text.reserve(static_cast<std::size_t>(limit) + 1);
    out.text.assign(prompt.begin(), prompt.end());
    out.passes.reserve(static_cast<std::size_t>(limit));
    std::array<int32_t, protocol::kMaxCount + 1> tokens;   // one more, for the board's own token
    std::array<Guess, protocol::kMaxCount> guess;
    int held = 0;                   // the board holds text[0 .. held)
    int restarts = 0;
    while (static_cast<int>(out.text.size()) < limit && !out.ended) {
        const auto began = Clock::now();
        const Time link_before = connection.spent();

        // First the tokens that are already decided: the unread prompt, or just the last token.
        const int length = static_cast<int>(out.text.size()), unread = length - held;
        int given = std::min(unread, most);
        if (options.count_like_study && length == static_cast<int>(prompt.size()) && unread > 1) given = std::min(given, unread - 1);
        const bool writes = given == unread;
        std::copy_n(out.text.begin() + held, given, tokens.begin());

        // Then guesses. The pass adds one token more than it accepts, so the last token before the limit is never guessed.
        int guesses = 0;
        if (writes && drafter) {
            const int room = std::min(most - given, limit - length - 1);
            const int made = drafter->propose(out.text, std::span(guess).first(static_cast<std::size_t>(std::max(room, 0))));
            for (double chance = 1; guesses < made; ++guesses) {
                chance *= guess[guesses].chance;
                if (chance < options.min_chance) break;
                tokens[given + guesses] = guess[guesses].token;
            }
        }

        PassResult r;
        try {
            r = board.run(held, {tokens.data(), static_cast<std::size_t>(given + guesses)}, given);
        } catch (const TextLost& e) {
            // Its memory cannot be trusted below the lost position either, so read the whole accepted text again.
            if (++restarts > kMaxRestarts) throw LinkError(std::string("the board keeps losing the text: ") + e.what());
            ++out.restarts;
            held = 0;
            continue;
        }

        Pass pass{held, given, guesses, r.accepted, 0, r.cycles, {}};
        held += given + r.accepted;
        if (writes) {
            tokens[given + r.accepted] = r.next;
            const int32_t* fresh = tokens.data() + given;
            while (pass.written <= r.accepted && !ends_text(fresh[pass.written])) ++pass.written;
            out.ended = pass.written <= r.accepted;
            out.text.insert(out.text.end(), fresh, fresh + pass.written);
            restarts = 0;
            if (emit && pass.written) emit({fresh, static_cast<std::size_t>(pass.written)}, std::min(pass.written, r.accepted));
        }
        pass.host = std::chrono::duration_cast<Time>(Clock::now() - began) - (connection.spent() - link_before);
        out.passes.push_back(pass);
    }
    return out;
}

}  // namespace utpu
