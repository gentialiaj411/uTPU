#include "board_client.hpp"

#include <algorithm>
#include <chrono>

namespace utpu {
namespace {

using namespace protocol;
using std::chrono::milliseconds;

const char* describe(uint8_t code) {
    switch (code) {
        case kBadToken: return "a token is outside the vocabulary";
        case kPastContext: return "the frame goes beyond the context";
        case kPositionSkipped: return "the position skips ahead";
        case kPassTooLong: return "the pass took too long";
        case kSpiTooLong: return "SPI frame too long";
        case kBadCount: return "bad token counts";
        case kBadCrc: return "the frame arrived damaged";
        case kTextOpen: return "T and S frames are refused while M frames write a text";
        case kOtherText: return "the board holds another text";
        case kScaleTooLarge: return "a KV scale does not fit the board's memory";
        default: return "unknown error";
    }
}

uint32_t u32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | static_cast<uint32_t>(p[3]) << 24; }
int u16(const uint8_t* p) { return p[0] | p[1] << 8; }

bool crc_ok(std::span<const uint8_t> frame) {
    const auto body = frame.first(frame.size() - kCrcBytes);
    return crc16(body) == (frame[body.size()] << 8 | frame[body.size() + 1]);   // high byte first, unlike the numbers
}

}  // namespace

BoardClient::BoardClient(Connection& connection, ClientOptions options) : connection_(connection), options_(options), tag_(options.first_tag), text_(options.first_text) {
    if (options_.attempts < 1) throw std::invalid_argument("at least one attempt is needed");
}

// Reads one reply into reply_. An error frame may come instead of any reply.
BoardClient::Got BoardClient::receive(uint8_t tag, std::size_t size, Time deadline) {
    if (!connection_.read({reply_, 1}, std::max(Time{0}, deadline - connection_.now()))) return Got::kNothing;
    if (reply_[0] != tag && reply_[0] != kError) return Got::kGarbage;
    const std::size_t need = reply_[0] == kError ? kErrorBytes : size;
    deadline = connection_.now() + kRestOfReply;
    for (std::size_t have = 1; have < need;) {
        const std::size_t n = connection_.read({reply_ + have, need - have}, std::max(Time{0}, deadline - connection_.now()));
        if (!n) return Got::kCut;
        have += n;
    }
    return reply_[0] == kError ? Got::kError : Got::kReply;
}

// Sends a frame until accept() takes a reply. accept() returns false for an answer to an earlier frame, which is skipped,
// and clears `ok` for a reply that cannot be right.
template <class Accept>
void BoardClient::exchange(std::span<const uint8_t> frame, uint8_t reply, std::size_t reply_size, int position, Accept&& accept) {
    std::string problem;
    for (int attempt = 0; attempt < options_.attempts; ++attempt) {
        if (attempt) {
            ++stats_.retries;
            connection_.sleep(options_.retry_delay);
        }
        connection_.discard_input();
        connection_.write(frame);
        ++stats_.frames;
        const Time deadline = connection_.now() + options_.reply_timeout;
        for (bool waiting = true; waiting;) {
            waiting = false;
            switch (receive(reply, reply_size, deadline)) {
                case Got::kReply: {
                    bool ok = true;
                    if (accept(ok)) return;
                    if (ok) {
                        ++stats_.stale_replies;
                        waiting = true;
                    } else {
                        ++stats_.bad_replies;
                        problem = "damaged reply";
                    }
                    break;
                }
                case Got::kError:
                    ++stats_.board_errors;
                    if (reply_[1] == kOtherText && position > 0) throw TextLost("the board holds another text than the one at position " + std::to_string(position));
                    if (reply_[1] == kPositionSkipped && position > 0) throw TextLost("the board expected position " + std::to_string(reply_[2]) + ", not " + std::to_string(position));
                    problem = "the board reported error " + std::to_string(reply_[1]) + " (" + describe(reply_[1]) + ")";
                    break;
                case Got::kNothing: ++stats_.no_reply; problem = "no reply"; break;
                case Got::kCut: ++stats_.cut_replies; problem = "a reply was cut off"; break;
                case Got::kGarbage: ++stats_.bad_replies; problem = "unexpected bytes"; break;
            }
        }
    }
    throw LinkError("gave up at position " + std::to_string(position) + " after " + std::to_string(options_.attempts) + " attempts: " + problem);
}

const BoardInfo& BoardClient::connect(int expected_vocab) {
    // A board may still be busy with a pass from an earlier program for up to 5.4 s, so keep asking for longer than that.
    // Only a board that is silent on `I` and twice names an older build is taken for one: V has no error check.
    constexpr uint8_t info[] = {kInfo}, version[] = {kVersion};
    constexpr milliseconds wait{500};
    const Time give_up = connection_.now() + options_.reply_timeout + 4 * wait;
    int old_answers = 0;
    while (connection_.now() < give_up) {
        connection_.discard_input();
        connection_.write(info);
        if (receive(kInfoReply, kInfoReplyBytes, connection_.now() + wait) == Got::kReply && crc_ok({reply_, kInfoReplyBytes})) {
            if (reply_[1] != kFormat) throw LinkError("the board uses message format " + std::to_string(reply_[1]) + ", this program knows format " + std::to_string(kFormat));
            info_ = {reply_[2], u16(reply_ + 3), u16(reply_ + 5), true};
            if (info_.vocab != expected_vocab)
                throw LinkError("the board's vocabulary has " + std::to_string(info_.vocab) + " tokens, this program's files have " + std::to_string(expected_vocab));
            if (info_.max_count < 1 || info_.max_count > kMaxCount || info_.context < 1 || info_.context > 256) throw LinkError("the board reports impossible limits");
            return info_;
        }
        connection_.sleep(options_.retry_delay);
        connection_.discard_input();
        connection_.write(version);
        const bool old = receive(kVersionReply, 2, connection_.now() + wait) == Got::kReply && reply_[1] < kBatchBuild;
        old_answers = old ? old_answers + 1 : 0;
        if (old_answers < 2) continue;
        if (options_.old_board.vocab == 0)
            throw LinkError("this board (build " + std::to_string(reply_[1]) + ") only knows T frames, which have no error check: a damaged byte could change the text unnoticed");
        if (options_.old_board.vocab != expected_vocab) throw LinkError("the vocabulary files do not match the old board's description");
        info_ = options_.old_board;
        info_.max_count = 1;
        info_.batches = false;
        return info_;
    }
    throw LinkError("no uTPU board answered");
}

PassResult BoardClient::run(int position, std::span<const int32_t> tokens, int given) {
    const int count = static_cast<int>(tokens.size());
    if (count < 1 || count > info_.max_count || given < 1 || given > count) throw std::invalid_argument("bad token counts for one pass");
    if (position < 0 || position + count > info_.context) throw std::invalid_argument("the pass goes beyond the context");
    for (int32_t t : tokens)
        if (t < 0 || t >= info_.vocab) throw std::invalid_argument("token outside the vocabulary");
    if (!info_.batches) return run_single(position, tokens[0]);

    uint8_t frame[kRunHeader + 2 * kMaxCount + kCrcBytes];
    const uint8_t tag = tag_++;               // one per frame. A repeat is the same bytes, so it keeps its tag
    frame[0] = kRun;
    frame[1] = static_cast<uint8_t>(given << 4 | count);
    frame[2] = static_cast<uint8_t>(position);
    frame[3] = tag;
    if (position == 0) ++text_;               // the first frame of a text, also when the same text has to be read again
    frame[4] = text_;
    std::size_t size = kRunHeader;
    for (int32_t t : tokens) {
        frame[size++] = static_cast<uint8_t>(t);
        frame[size++] = static_cast<uint8_t>(t >> 8);
    }
    const uint16_t crc = crc16({frame, size});
    frame[size++] = static_cast<uint8_t>(crc >> 8);
    frame[size++] = static_cast<uint8_t>(crc);

    PassResult r;
    exchange({frame, size}, kRunReply, kRunReplyBytes, position, [&](bool& ok) {
        ok = crc_ok({reply_, kRunReplyBytes});
        if (!ok || reply_[1] != tag) return false;
        r = {reply_[2], u16(reply_ + 3), u32(reply_ + 5), static_cast<int32_t>(u32(reply_ + 9))};
        // The CRC can miss heavy damage about once in 65,536 times, so the answer must also make sense.
        const int guesses = count - given;
        ok = r.accepted <= guesses && r.next < info_.vocab && (r.accepted == guesses || r.next != tokens[given + r.accepted]);
        return ok;
    });
    return r;
}

void BoardClient::start_old_text() {
    constexpr uint8_t frame[] = {kNewText};
    exchange(frame, kNewTextReply, 2, 0, [&](bool& ok) { return ok = reply_[1] == 1; });
}

PassResult BoardClient::run_single(int position, int32_t token) {
    if (position == 0) start_old_text();
    const uint8_t frame[] = {kStep, static_cast<uint8_t>(token), static_cast<uint8_t>(token >> 8), static_cast<uint8_t>(position), 0, 0};
    PassResult r;
    exchange(frame, kStepReply, kStepReplyBytes, position, [&](bool& ok) {
        r = {0, u16(reply_ + 1), u32(reply_ + 3), 0};   // the logit belongs to the probed token 0, not to `next`
        return ok = r.next < info_.vocab;
    });
    return r;
}

}  // namespace utpu
