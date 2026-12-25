// The PC's end of docs/SERIAL_BATCH_PROTOCOL.md. A damaged, late, repeated or missing message is handled here: run()
// either returns the board's answer to exactly the frame it sent, or throws.
#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "connection.hpp"
#include "protocol.hpp"

namespace utpu {

// Gave up after repeating a frame several times. The message says what the last attempt ran into.
struct LinkError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// The board no longer holds the text before this position: it was reset, or an old frame made it start another text.
struct TextLost : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct BoardInfo {
    int max_count = 1, context = 0, vocab = 0;
    bool batches = true;                      // false: an older build that only knows T frames
};

struct PassResult {
    int accepted = 0;                         // guesses that were right, from the first
    int32_t next = 0;                         // the model's own token after the last accepted one
    uint32_t cycles = 0;
    int32_t logit = 0;
};

struct LinkStats {
    uint64_t frames = 0, retries = 0, no_reply = 0, cut_replies = 0, bad_replies = 0, stale_replies = 0, board_errors = 0;
};

struct ClientOptions {
    int attempts = 6;                         // per frame
    Time reply_timeout = protocol::kReplyTimeout;
    Time retry_delay = protocol::kRetryDelay;
    uint8_t first_tag = 0;                    // give each run of the program its own, so an old reply cannot match
    uint8_t first_text = 0;                   // likewise for the text number, so an old frame cannot match
    // T frames have no error check and cannot report the vocabulary, so an old board is refused unless this describes it.
    BoardInfo old_board{};                    // set vocab and context to allow it
};

class BoardClient {
public:
    explicit BoardClient(Connection& connection, ClientOptions options = {});

    // Finds out what is connected. Call it first. Throws if nothing answers or the vocabulary is not `expected_vocab`.
    const BoardInfo& connect(int expected_vocab);
    // Runs tokens at positions position, position + 1, ... in one pass. The first `given` are certain, the rest are guesses.
    // Every call with position 0 starts a new text and gives it the next text number.
    PassResult run(int position, std::span<const int32_t> tokens, int given);

    const BoardInfo& info() const { return info_; }
    const LinkStats& stats() const { return stats_; }

private:
    enum class Got { kReply, kNothing, kCut, kGarbage, kError };
    Got receive(uint8_t tag, std::size_t size, Time deadline);
    PassResult run_single(int position, int32_t token);
    template <class Accept> void exchange(std::span<const uint8_t> frame, uint8_t reply, std::size_t reply_size, int position, Accept&& accept);
    void start_old_text();

    Connection& connection_;
    ClientOptions options_;
    BoardInfo info_;
    LinkStats stats_;
    uint8_t tag_, text_;
    uint8_t reply_[16] = {};
};

}  // namespace utpu
