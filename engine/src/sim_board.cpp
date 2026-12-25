#include "sim_board.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace utpu {

using namespace protocol;

void EngineModel::run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) {
    engine_.truncate(position);
    const auto logits = engine_.forward(tokens);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        best[i] = engine_.argmax(static_cast<int>(i));
        logit[i] = logits[i * static_cast<std::size_t>(vocab()) + static_cast<std::size_t>(best[i])];
    }
}

uint32_t estimated_cycles(int position, int count) {
    return static_cast<uint32_t>(13'550'000 + 12'400 * position + (count - 1) * (540'000 + 12'600 * position));
}

// ---- the board ----

void SimBoard::send(Time at, std::vector<uint8_t> bytes) {
    busy_until_ = at + static_cast<int64_t>(bytes.size()) * SimulatedLink::kByte;
    sent_.push_back({at, std::move(bytes)});
}

std::optional<Time> SimBoard::next_timer() const {
    if (state_ == State::kFrame) return last_byte_ + kBoardFrameTimeout;
    if (state_ == State::kQuiet) return last_byte_ + kBoardQuiet;
    return std::nullopt;
}

void SimBoard::advance(Time to) {
    const auto timer = next_timer();
    if (!timer || *timer > to) return;
    const bool report = state_ == State::kQuiet && code_;
    state_ = State::kIdle;              // half a frame is dropped without a word
    if (report) refuse(*timer, code_);
}

void SimBoard::receive(Time at, uint8_t byte) {
    advance(at);
    if (at <= busy_until_) return;      // nobody listens during a pass or a reply
    last_byte_ = at;
    switch (state_) {
        case State::kIdle: command(at, byte); break;
        case State::kQuiet: break;
        case State::kFrame: {
            frame_.push_back(byte);
            if (frame_[0] == kStep) {
                if (frame_.size() == 6) { state_ = State::kIdle; step_frame(at); }
                break;
            }
            const int count = frame_[1] & 15, given = frame_[1] >> 4;
            // Without a valid count the length is unknown, so this cannot wait for the CRC.
            if (count < 1 || count > rules_.max_count || given < 1 || given > count) refuse_when_quiet(kBadCount);
            else if (frame_.size() == kRunHeader + 2 * static_cast<std::size_t>(count) + kCrcBytes) { state_ = State::kIdle; run_frame(at); }
            break;
        }
    }
}

void SimBoard::command(Time at, uint8_t byte) {
    const bool guarded = !rules_.old_build && !rules_.first_draft;
    if (byte == kVersion) return send(at, {kVersionReply, static_cast<uint8_t>(rules_.old_build ? 1 : kBatchBuild)});
    if (byte == kNewText) {
        next_ = 0;
        text_open_ = false;
        return send(at, {kNewTextReply, 1});
    }
    if (byte == kInfo && !rules_.old_build) {
        const int vocab = model_.vocab(), context = model_.context();
        std::vector<uint8_t> r{kInfoReply, kFormat, static_cast<uint8_t>(rules_.max_count), static_cast<uint8_t>(context), static_cast<uint8_t>(context >> 8),
                               static_cast<uint8_t>(vocab), static_cast<uint8_t>(vocab >> 8)};
        const unsigned crc = crc16(r);
        r.push_back(static_cast<uint8_t>(crc >> 8));
        r.push_back(static_cast<uint8_t>(crc));
        return send(at, std::move(r));
    }
    if ((byte == kStep || byte == kSpi) && text_open_ && guarded) return refuse_when_quiet(kTextOpen);
    if (byte == kStep || (byte == kRun && !rules_.old_build)) {
        frame_.assign(1, byte);
        state_ = State::kFrame;
        return;
    }
    // Not a command (or S: this board has no flash). It may be the rest of a frame that lost its first byte.
    if (guarded) refuse_when_quiet(0);
}

void SimBoard::run_frame(Time at) {
    const std::size_t body = frame_.size() - kCrcBytes;
    if (crc16(std::span(frame_).first(body)) != (frame_[body] << 8 | frame_[body + 1])) return refuse_when_quiet(kBadCrc);
    const int count = frame_[1] & 15, given = frame_[1] >> 4, position = frame_[2];
    int32_t tokens[kMaxCount];
    for (int i = 0; i < count; ++i) tokens[i] = frame_[kRunHeader + 2 * i] | frame_[kRunHeader + 2 * i + 1] << 8;
    if (std::any_of(tokens, tokens + count, [&](int32_t t) { return t >= model_.vocab(); })) return refuse(at, kBadToken);
    if (position + count > model_.context()) return refuse(at, kPastContext);
    if (position > next_) return refuse(at, kPositionSkipped);
    if (position > 0 && (!text_open_ || frame_[4] != text_) && !rules_.first_draft && !rules_.ignore_text) return refuse(at, kOtherText);

    text_open_ = true;
    text_ = frame_[4];
    const int before = next_;
    next_ = position;                   // from here on, later positions no longer belong to this text
    if (std::exchange(stall_, false)) return refuse(at + kBoardPassLimit, kPassTooLong);
    compute(position, {tokens, static_cast<std::size_t>(count)});
    if (scale_error_) return refuse(at + Time{int64_t{rules_.cycles(position, count)} * 20}, kScaleTooLarge);
    int accepted = 0;
    while (given + accepted < count && tokens[given + accepted] == best_[given + accepted - 1]) ++accepted;
    next_ = position + given + accepted;
    if (rules_.first_draft) next_ = std::max(next_, before);

    const int chosen = given - 1 + accepted;
    const uint32_t cycles = rules_.cycles(position, count), logit = static_cast<uint32_t>(logit_[chosen]);
    std::vector<uint8_t> r{kRunReply, frame_[3], static_cast<uint8_t>(accepted), static_cast<uint8_t>(best_[chosen]), static_cast<uint8_t>(best_[chosen] >> 8)};
    for (uint32_t v : {cycles, logit})
        for (int s = 0; s < 32; s += 8) r.push_back(static_cast<uint8_t>(v >> s));
    const unsigned crc = crc16(r);
    r.push_back(static_cast<uint8_t>(crc >> 8));
    r.push_back(static_cast<uint8_t>(crc));
    send(at + Time{int64_t{cycles} * 20}, std::move(r));     // 50 MHz
}

// The T frame of rtl/board/board_ctrl.sv.
void SimBoard::step_frame(Time at) {
    const int32_t token = frame_[1] | frame_[2] << 8;
    const int position = frame_[3];
    if (token >= model_.vocab()) return refuse(at, kBadToken);
    if (position >= model_.context()) return refuse(at, kPastContext);
    if (position > next_) return refuse(at, kPositionSkipped);
    if (std::exchange(stall_, false)) return refuse(at + kBoardPassLimit, kPassTooLong);
    compute(position, {&token, 1});
    if (scale_error_) return refuse(at + Time{int64_t{rules_.cycles(position, 1)} * 20}, kScaleTooLarge);
    if (position == next_) ++next_;
    const uint32_t cycles = rules_.cycles(position, 1);
    std::vector<uint8_t> r{kStepReply, static_cast<uint8_t>(best_[0]), static_cast<uint8_t>(best_[0] >> 8)};
    for (int s = 0; s < 32; s += 8) r.push_back(static_cast<uint8_t>(cycles >> s));
    r.insert(r.end(), 4, 0);            // the probed logit, which this client does not use
    send(at + Time{int64_t{cycles} * 20}, std::move(r));
}

void SimBoard::compute(int position, std::span<const int32_t> tokens) {
    ++passes_;
    scale_error_ = std::exchange(spoil_, false) || (scale_error_ && position > 0);
    model_.run(position, tokens, best_, logit_);
}

void SimBoard::reset() {
    state_ = State::kIdle;
    next_ = 0;
    text_open_ = false;
}

// ---- the line ----

void SimulatedLink::put(Line& line, Time start, std::span<const uint8_t> bytes) {
    for (uint8_t b : bytes) line.emplace(start += kByte, b);
}

void SimulatedLink::carry(Line& line, Time start, std::vector<uint8_t> bytes) {
    const Faults& f = faults_;
    const int size = static_cast<int>(bytes.size());
    double dice = std::uniform_real_distribution<>(0, 1)(rng_);
    const auto hit = [&](double p) {
        const bool yes = dice >= 0 && dice < p;
        dice -= p;
        injected_ += yes;
        return yes;
    };
    // Up to 12 s, but often short: a copy right behind the original is a different problem from one much later.
    const auto delay = [&] { return Time{std::chrono::microseconds(pick(0, pick(0, 1) ? 12'000'000 : 5'000))}; };
    if (hit(f.flipped_bits)) for (int n = pick(1, 3); n > 0; --n) bytes[pick(0, size - 1)] ^= static_cast<uint8_t>(1 << pick(0, 7));
    if (hit(f.burst)) for (int at = pick(0, size - 1), n = pick(2, 6); n > 0 && at < size; --n) bytes[at++] = static_cast<uint8_t>(pick(0, 255));
    if (hit(f.cut_off)) bytes.resize(pick(0, size - 1));
    if (hit(f.lost_byte)) bytes.erase(bytes.begin() + pick(0, size - 1));
    if (hit(f.extra_byte)) bytes.insert(bytes.begin() + pick(0, size), static_cast<uint8_t>(pick(0, 255)));
    if (hit(f.missing)) return;
    if (hit(f.duplicated)) put(line, start + size * kByte + delay(), bytes);
    if (hit(f.late)) start += delay();
    put(line, start, bytes);
}

void SimulatedLink::run_board(Time until) {
    for (;;) {
        const auto timer = board_.next_timer();
        const bool byte = !to_board_.empty() && to_board_.begin()->first <= until;
        if (byte && (!timer || to_board_.begin()->first <= *timer)) {
            const auto [at, value] = *to_board_.begin();
            to_board_.erase(to_board_.begin());
            board_.receive(at, value);
        } else if (timer && *timer <= until) {
            board_.advance(*timer);
        } else {
            return;
        }
        for (auto& m : board_.take_messages()) carry(to_pc_, m.start, std::move(m.bytes));
    }
}

void SimulatedLink::write(std::span<const uint8_t> bytes) {
    run_board(now_);
    if (chance(faults_.board_reset)) { board_.reset(); ++injected_; }
    if (chance(faults_.pass_stalls)) { board_.stall_next_pass(); ++injected_; }
    carry(to_board_, now_, {bytes.begin(), bytes.end()});
    now_ += static_cast<int64_t>(bytes.size()) * kByte;
}

std::size_t SimulatedLink::read(std::span<uint8_t> into, Time timeout) {
    const Time deadline = now_ + timeout;
    // Move the board forward only as far as the first byte for the PC, because the PC may answer it.
    for (;;) {
        const Time horizon = to_pc_.empty() ? deadline : std::min(deadline, to_pc_.begin()->first);
        const auto timer = board_.next_timer();
        Time event = to_board_.empty() ? Time::max() : to_board_.begin()->first;
        if (timer) event = std::min(event, *timer);
        if (event > horizon) break;
        run_board(event);
    }
    if (to_pc_.empty() || to_pc_.begin()->first > deadline) {
        now_ = deadline;
        return 0;
    }
    now_ = std::max(now_, to_pc_.begin()->first);
    std::size_t n = 0;
    while (n < into.size() && !to_pc_.empty() && to_pc_.begin()->first <= now_) {
        into[n++] = to_pc_.begin()->second;
        to_pc_.erase(to_pc_.begin());
    }
    return n;
}

void SimulatedLink::discard_input() {
    run_board(now_);
    to_pc_.erase(to_pc_.begin(), to_pc_.upper_bound(now_));
}

void SimulatedLink::sleep(Time duration) {
    now_ += duration;
    run_board(now_);
}

}  // namespace utpu
