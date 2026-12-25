// The new board controller in simulation, clock by clock, with everything around it: the two serial lines (serial_line.hpp), a stand-in
// decoder that follows docs/BATCH_DECODER_INTERFACE.md, and an SPI slave.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "Vboard2_tb.h"
#include "serial_line.hpp"
#include "sim_board.hpp"
#include "verilated.h"

namespace rtl {

inline constexpr int kMaxCount = TB_MAX_COUNT, kVocab = TB_VOCAB, kContext = TB_MAX_SEQ;

// ---- the SPI flash's place ----

// Answers with a known pattern that depends on what was sent, and keeps a log of every pin change after chip select falls.
class SpiSlave {
public:
    bool miso() const { return miso_; }
    void sample(bool active, bool sclk, bool cs_n, bool mosi) {
        const int pins = active ? 8 | sclk << 2 | cs_n << 1 | mosi : 2;
        ++since_;
        if (pins != last_) {
            if (!(pins >> 3 & 1) || !(last_ >> 3 & 1)) since_ = 0;
            log.push_back({since_, pins});
        }
        const bool was_low = !(last_ >> 2 & 1), was_cs_n = last_ >> 1 & 1;
        if (!cs_n && was_cs_n) { count_ = 0; in_ = 0; sum_ = 0x3C; }
        if (!cs_n && sclk && was_low) {
            in_ = static_cast<uint8_t>(in_ << 1 | mosi);
            if (++count_ % 8 == 0) sum_ = static_cast<uint8_t>(sum_ * 5 + in_ + 1);
        }
        if (!sclk) miso_ = sum_ >> (7 - count_ % 8) & 1;
        last_ = pins;
    }
    std::vector<std::pair<int, int>> log;

private:
    int last_ = 2, count_ = 0, since_ = 0;
    uint8_t in_ = 0, sum_ = 0;
    bool miso_ = false;
};

// ---- the stand-in decoder ----

// Follows the interface document, runs the pass on any BoardModel, and complains when the controller breaks its side.
class Decoder {
public:
    using Latency = std::function<uint32_t(int position, int count)>;    // clocks, as the reply should report them

    Decoder(utpu::BoardModel& model, Latency latency) : model_(model), latency_(std::move(latency)) {}

    struct Out { bool start, abort; int count, position; std::vector<int32_t> tokens; };
    struct In { bool valid = false, done = false, logit_valid = false; int32_t token = 0, logit = 0, index = 0, value = 0; };

    template <class Tokens> In clock(bool start, bool abort, int count, int position, Tokens&& tokens) {
        In in;
        if (abort) {
            ++abort_clocks_;
            if (running_) {
                running_ = false;
                if (scribble) leave_garbage();
            }
            return in;
        }
        if (abort_clocks_) { last_abort = abort_clocks_; abort_clocks_ = 0; }
        if (start) {
            if (running_) complain("started during a pass");
            scale_error = std::exchange(spoil_next, false) || (scale_error && position > 0);
            position_ = position;
            tokens_ = tokens();
            begin(count);
            return in;
        }
        if (!running_ || stalled_) return in;
        ++clock_;
        if (stream && clock_ <= static_cast<uint32_t>(model_.vocab())) {
            in.logit_valid = true;
            in.index = static_cast<int32_t>(clock_ - 1);
            in.value = first_logit ? first_logit(in.index) : in.index * 3 - 7;
        }
        // Results in token order: together at the end, or spread over the pass.
        const int count_now = static_cast<int>(tokens_.size());
        if (next_ < count_now && clock_ + 2 >= total_ - gap_ * static_cast<uint32_t>(count_now - 1 - next_) && !(short_ && next_ == count_now - 1)) {
            in.valid = true;
            in.token = best_[next_];
            in.logit = logit_[next_];
            ++next_;
        }
        if (clock_ + 2 == total_) {
            in.done = true;
            running_ = false;
            if (tokens() != tokens_ || position != position_ || count != count_now) complain("the pass changed while it ran");
        }
        return in;
    }
    void reset() { running_ = false; abort_clocks_ = 0; }
    bool busy() const { return (running_ && !stalled_) || abort_clocks_; }

    void complain(const std::string& what) { if (problems.size() < 5) problems.push_back(what); }
    std::vector<std::string> problems;
    std::function<int32_t(int)> first_logit;
    bool stream = false;            // send every logit of the first token, as the real decoder will. Slow, so only for T frames
    bool scribble = true;           // an aborted pass leaves garbage where it was working
    bool stall_next = false;        // the next pass never ends
    bool short_next = false;        // the next pass ends with a result missing
    bool spoil_next = false;        // the next pass stores a KV scale that does not fit
    bool scale_error = false;       // as kv_scale_err of rtl/decode2: survives an abort, ends when a text starts
    uint64_t passes = 0;
    int last_abort = 0;             // length of the last dec_abort pulse

private:
    void begin(int count) {
        ++passes;
        clock_ = 0;
        next_ = 0;
        running_ = true;
        stalled_ = std::exchange(stall_next, false);
        short_ = std::exchange(short_next, false);
        if (count < 1 || count > kMaxCount || position_ + count > model_.context()) { complain("counts or position out of range"); tokens_.resize(1); position_ = 0; }
        for (auto& t : tokens_) if (t >= model_.vocab()) { complain("token outside the vocabulary"); t = 0; }
        total_ = latency_(position_, static_cast<int>(tokens_.size()));
        total_ = std::max(total_, stream ? static_cast<uint32_t>(model_.vocab()) + 8 : 8u);
        gap_ = passes % 3 == 0 ? std::max(1u, (total_ - 4) / 5) : 1;
        if (!stalled_) model_.run(position_, tokens_, best_, logit_);
    }
    void leave_garbage() {
        std::vector<int32_t> junk(tokens_.size());
        for (auto& t : junk) t = static_cast<int32_t>(rng_() % static_cast<uint64_t>(model_.vocab()));
        int32_t best[16], logit[16];
        model_.run(position_, junk, best, logit);
    }
    utpu::BoardModel& model_;
    Latency latency_;
    std::vector<int32_t> tokens_;
    int position_ = 0, next_ = 0, abort_clocks_ = 0;
    uint32_t clock_ = 0, total_ = 0, gap_ = 1;
    bool running_ = false, stalled_ = false, short_ = false;
    int32_t best_[16] = {}, logit_[16] = {};
    std::mt19937_64 rng_{99};
};

// ---- the board ----

class RtlBoard {
public:
    RtlBoard(utpu::BoardModel& model, Decoder::Latency latency) : decoder(model, std::move(latency)) {
        top_->clk = 0;
        top_->old_clk = 0;
        top_->rxd = 1;
        top_->old_rxd = 1;
        top_->rst = 1;
        top_->eval();
        reset();
        for (int i = 0; i < 20; ++i) clock();
    }
    ~RtlBoard() { top_->final(); }

    Time now() const { return ns(static_cast<double>(cycle_) * kPeriod); }
    void run_until(Time t) { while (now() < t) clock(); }
    void run_for(Time t) { run_until(now() + t); }
    void reset() { reset_ = 4; quiet_ = false; }
    void stall_next_pass() { decoder.stall_next = true; }

    void clock() {
        auto& t = *top_;
        ++total_clocks;
        if (quiet_ && to_board.still(static_cast<double>(cycle_) * kPeriod)) {        // nothing moves around the board, so only its own counters need simulating
            t.clk = 1;
            t.eval();
            ++cycle_;
            t.clk = 0;
            t.eval();
            quiet_ = t.txd && !t.dec_start && !t.dec_abort && !t.pt_active && !reset_;
            return;
        }
        const double now = static_cast<double>(cycle_) * kPeriod;
        // what the board drives now, which its surroundings see at the coming edge
        const bool rst = t.rst;
        Decoder::In in;
        if (rst) decoder.reset();
        else in = decoder.clock(t.dec_start, t.dec_abort, t.dec_count, t.dec_pos, [&] { return tokens(); });
        spi.sample(t.pt_active, t.pt_sclk, t.pt_cs_n, t.pt_mosi);
        const bool txd = t.txd;

        t.clk = 1;
        t.eval();
        ++cycle_;

        t.rst = reset_ > 0;
        if (reset_) --reset_;
        t.rxd = to_board.level(now + kPeriod);
        t.res_valid = in.valid;
        t.res_token = static_cast<uint16_t>(in.token);
        t.res_logit = static_cast<uint32_t>(in.logit);
        t.dec_done = in.done;
        t.kv_scale_err = decoder.scale_error;
        t.logit_valid = in.logit_valid;
        t.logit_idx = static_cast<uint16_t>(in.index);
        t.logit_val = static_cast<uint32_t>(in.value);
        t.pt_miso = spi.miso();
        t.clk = 0;
        t.eval();

        if (receiver_.sample(txd ^ (now >= noise_from_ && now < noise_to_), now)) {
            messages.add(receiver_.got);
            if (on_byte) on_byte(receiver_.got);
        }
        if (messages.pending() && receiver_.idle()) messages.tick(ns(now));
        quiet_ = !reset_ && !t.rst && t.txd && t.rxd && receiver_.idle() && !messages.pending() && !t.dec_start && !t.dec_abort && !decoder.busy()
                 && !in.valid && !in.done && !in.logit_valid && !t.pt_active && noise_to_ <= now;
    }
    static inline uint64_t total_clocks = 0;
    void noise_towards_pc(Time start, Time length) { quiet_ = false; noise_from_ = static_cast<double>(start.count()); noise_to_ = noise_from_ + static_cast<double>(length.count()); }

    // Sends the bytes now, waits until nothing has come back for `wait`, and returns everything that did.
    Bytes ask(const Bytes& bytes, Time wait) {
        messages.take();
        send(bytes);
        Time last = now() + static_cast<int64_t>(bytes.size()) * kByte;
        Bytes out;
        while (now() < last + wait) {
            clock();
            if (messages.pending()) last = now();
            for (auto& m : messages.take()) { reply_start = m.start; out.insert(out.end(), m.bytes.begin(), m.bytes.end()); }
        }
        return out;
    }
    void send(const Bytes& bytes) { send(now(), bytes); }
    void send(Time at, const Bytes& bytes) { for (uint8_t b : bytes) { to_board.byte(at, b); at += kByte; } }

    Sender to_board;
    Decoder decoder;
    SpiSlave spi;
    Grouper messages;
    Time reply_start{0};
    std::function<void(const Receiver::Got&)> on_byte;
    Vboard2_tb& top() { return *top_; }

private:
    std::vector<int32_t> tokens() const {
        std::vector<int32_t> out;
        const int count = std::min<int>(top_->dec_count, kMaxCount);
        for (int i = 0; i < count; ++i) out.push_back(static_cast<int32_t>(static_cast<uint64_t>(top_->dec_tokens) >> 16 * i & 0xFFFF));
        return out;
    }
    std::unique_ptr<Vboard2_tb> top_ = std::make_unique<Vboard2_tb>();
    uint64_t cycle_ = 0;
    int reset_ = 0;
    bool quiet_ = false;
    double noise_from_ = 0, noise_to_ = 0;
    Receiver receiver_;
};

// Today's board_ctrl in the same simulation, on its own clock. One token per pass.
class OldBoard {
public:
    OldBoard(Vboard2_tb& top, utpu::BoardModel& model, Decoder::Latency latency) : decoder(model, std::move(latency)), t(top) {
        decoder.stream = true;
        t.old_rst = 1;
        for (int i = 0; i < 24; ++i) { if (i == 4) t.old_rst = 0; clock(); }
    }
    Time now() const { return ns(static_cast<double>(cycle_) * kPeriod); }
    void clock() {
        const double now = static_cast<double>(cycle_) * kPeriod;
        const Decoder::In in = decoder.clock(t.old_dec_start, t.old_dec_abort, 1, t.old_dec_pos, [&] { return std::vector<int32_t>{t.old_dec_token}; });
        spi.sample(t.old_pt_active, t.old_pt_sclk, t.old_pt_cs_n, t.old_pt_mosi);
        const bool txd = t.old_txd;
        t.old_clk = 1;
        t.eval();
        ++cycle_;
        t.old_rxd = to_board.level(now + kPeriod);
        t.old_dec_done = in.done;
        if (in.valid) t.old_token_out = static_cast<uint16_t>(in.token);
        t.old_logit_valid = in.logit_valid;
        t.old_logit_idx = static_cast<uint16_t>(in.index);
        t.old_logit_val = static_cast<uint32_t>(in.value);
        t.old_pt_miso = spi.miso();
        t.old_clk = 0;
        t.eval();
        if (receiver_.sample(txd, now)) messages.add(receiver_.got);
        if (messages.pending() && receiver_.idle()) messages.tick(ns(now));
    }
    Sender to_board;
    Decoder decoder;
    SpiSlave spi;
    Grouper messages;

private:
    Vboard2_tb& t;
    uint64_t cycle_ = 0;
    Receiver receiver_;
};

}  // namespace rtl
