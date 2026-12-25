// The serial line of the board simulations: the wire in both directions, bit by bit, what can go wrong on it, and RtlLink, which makes
// it a utpu::Connection, so the PC's own code talks to the simulated RTL. Used by board2_test.cpp and system_test.cpp.
// The build defines TB_CLK_HZ.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <random>
#include <utility>
#include <vector>

#include "connection.hpp"
#include "sim_board.hpp"

namespace rtl {

using utpu::Time;
using Bytes = std::vector<uint8_t>;

inline constexpr int kClockHz = TB_CLK_HZ;
inline constexpr double kPeriod = 1e9 / kClockHz;       // ns
inline constexpr double kBit = 1e9 / 115200;            // ns
inline constexpr Time kByte = utpu::SimulatedLink::kByte;

inline Time ns(double v) { return Time{static_cast<int64_t>(v)}; }
inline Time bits(double n) { return ns(n * kBit); }

// ---- the wire towards the board ----

// Sends bytes at given times. Bytes from different senders (a frame and a late copy of another) cannot overlap on a wire, so
// each waits until the line is free.
class Sender {
public:
    void byte(Time start, uint8_t value, bool bad_stop = false) { queue_.emplace(start, Item{value, bad_stop, Time{0}}); }
    void low(Time start, Time length) { queue_.emplace(start, Item{0, false, length}); }     // a break: the line held low
    void noise(Time start, Time length) { noise_.emplace(start, start + length); }          // the line inverted for a while
    bool still(double now) const { return !busy_ && noise_.empty() && (queue_.empty() || static_cast<double>(queue_.begin()->first.count()) > now + 4 * kPeriod); }

    bool level(double now) {
        if (!busy_ && !queue_.empty() && static_cast<double>(queue_.begin()->first.count()) <= now) {
            item_ = queue_.begin()->second;
            start_ = std::max(static_cast<double>(queue_.begin()->first.count()), free_);
            queue_.erase(queue_.begin());
            busy_ = true;
            bit_ = 0;
        }
        bool out = true;
        if (busy_ && now >= start_) {
            if (item_.low.count()) {
                out = now >= start_ + static_cast<double>(item_.low.count());
                if (out) finish(now);
            } else {
                while (bit_ < 10 && now >= start_ + (bit_ + 1) * kBit) ++bit_;
                if (bit_ == 10) finish(start_ + 10 * kBit);
                else out = bit_ == 0 ? false : bit_ == 9 ? !item_.bad_stop : (item_.value >> (bit_ - 1) & 1);
            }
        }
        return out ^ inverted(now);
    }

private:
    struct Item { uint8_t value; bool bad_stop; Time low; };
    void finish(double at) { busy_ = false; free_ = at; }
    bool inverted(double now) {
        bool on = false;
        for (auto it = noise_.begin(); it != noise_.end() && static_cast<double>(it->first.count()) <= now;) {
            if (now < static_cast<double>(it->second.count())) { on = !on; ++it; }
            else it = noise_.erase(it);
        }
        return on;
    }
    std::multimap<Time, Item> queue_;
    std::multimap<Time, Time> noise_;
    Item item_{};
    bool busy_ = false;
    int bit_ = 0;
    double start_ = 0, free_ = 0;
};

// Reads bytes off a wire, sampling the middle of each bit. A byte with a bad stop bit is dropped, as a PC's port may do.
class Receiver {
public:
    struct Got { Time start; uint8_t byte; };
    // True when a byte has just been completed; it is then in `got`.
    bool sample(bool level, double now) {
        if (bit_ < 0) {
            if (level) return false;
            start_ = now;
            bit_ = 0;
            next_ = now + kBit / 2;
            return false;
        }
        if (now < next_) return false;
        next_ += kBit;
        if (bit_ == 0) { bit_ = level ? -1 : 1; return false; }
        if (bit_ <= 8) { shift_ = static_cast<uint8_t>(shift_ >> 1 | (level ? 0x80 : 0)); ++bit_; return false; }
        bit_ = -1;
        if (!level) return false;
        got = {ns(start_), shift_};
        return true;
    }
    bool idle() const { return bit_ < 0; }
    Got got{};

private:
    int bit_ = -1;
    double start_ = 0, next_ = 0;
    uint8_t shift_ = 0;
};

struct Message { Time start; Bytes bytes; };

// Joins bytes that follow each other directly into messages.
class Grouper {
public:
    void add(const Receiver::Got& g) {
        if (open_ && g.start > last_ + kByte + bits(1.5)) close();
        if (!open_) { now_ = {g.start, {}}; open_ = true; }
        now_.bytes.push_back(g.byte);
        last_ = g.start;
    }
    void tick(Time now) { if (open_ && now > last_ + kByte + bits(1.5)) close(); }
    std::vector<Message> take() { return std::exchange(done_, {}); }
    bool pending() const { return open_; }

private:
    void close() { done_.push_back(std::move(now_)); open_ = false; }
    Message now_;
    Time last_{0};
    bool open_ = false;
    std::vector<Message> done_;
};

// ---- the line ----

struct Faults {
    double flipped_bits = 0, burst = 0, cut_off = 0, lost_byte = 0, extra_byte = 0, missing = 0, duplicated = 0, late = 0;  // as in SimulatedLink
    double noise = 0;                           // the wire inverted for 0.1 to 3 bit times, anywhere in the message
    double line_break = 0;                      // the wire held low for 0.1 to 30 ms, just before, inside or after the message
    double bad_stop = 0;                        // one byte with a low stop bit
    double board_reset = 0, pass_stalls = 0;    // per frame the PC sends
    static Faults all(double each) { return {each, each, each, each, each, each, each, each, each, each, each, each / 3, each / 10}; }
};

// Board is a simulated board with clock(), now(), reset(), stall_next_pass(), noise_towards_pc(), and the members to_board, messages and on_byte.
template <class Board>
class RtlLink final : public utpu::Connection {
public:
    RtlLink(Board& board, Faults faults = {}, uint64_t seed = 1) : board_(board), faults_(faults), rng_(seed) {
        board_.on_byte = [this](const Receiver::Got& g) { if (!any_) to_pc_.emplace(board_.now(), g.byte); };
        const double* f = reinterpret_cast<const double*>(&faults_);
        any_ = std::any_of(f, f + sizeof(Faults) / sizeof(double), [](double p) { return p > 0; });
    }
    ~RtlLink() override { board_.on_byte = {}; }

    void write(std::span<const uint8_t> bytes) override {
        if (chance(faults_.board_reset)) { reset_at_ = board_.now() + spread(); ++injected; }
        if (chance(faults_.pass_stalls)) { board_.stall_next_pass(); ++injected; }
        carry(true, board_.now(), {bytes.begin(), bytes.end()});
        run_until(board_.now() + static_cast<int64_t>(bytes.size()) * kByte);
    }
    std::size_t read(std::span<uint8_t> into, Time timeout) override {
        const Time deadline = board_.now() + timeout;
        while (arrived() == 0 && board_.now() < deadline) clock();
        std::size_t n = 0;
        while (n < into.size() && arrived()) { into[n++] = to_pc_.begin()->second; to_pc_.erase(to_pc_.begin()); }
        return n;
    }
    void discard_input() override { while (arrived()) to_pc_.erase(to_pc_.begin()); }
    Time now() override { return board_.now(); }
    void sleep(Time d) override { run_until(board_.now() + d); }
    uint64_t injected = 0;

private:
    bool arrived() const { return !to_pc_.empty() && to_pc_.begin()->first <= board_.now(); }
    void run_until(Time t) { while (board_.now() < t) clock(); }
    void clock() {
        board_.clock();
        if (reset_at_ > Time{0} && board_.now() >= reset_at_) { board_.reset(); reset_at_ = Time{0}; }
        if (!any_) { if (!board_.messages.pending()) board_.messages.take(); return; }
        // With faults, a reply is passed on as a whole: it arrives one message length late.
        for (auto& m : board_.messages.take()) carry(false, board_.now(), std::move(m.bytes));
    }
    bool chance(double p) { return p > 0 && std::uniform_real_distribution<>(0, 1)(rng_) < p; }
    int pick(int low, int high) { return std::uniform_int_distribution<>(low, high)(rng_); }
    Time spread() {     // often right behind the original, sometimes in the middle of a later exchange, sometimes after a retry
        const int most[] = {5'000, 5'000, 400'000, 12'000'000};
        return std::chrono::microseconds(pick(0, most[pick(0, 3)]));
    }
    void deliver(bool to_board, Time start, const Bytes& bytes, int bad_stop = -1) {
        for (std::size_t i = 0; i < bytes.size(); ++i, start += kByte) {
            if (to_board) board_.to_board.byte(start, bytes[i], static_cast<int>(i) == bad_stop);
            else if (static_cast<int>(i) != bad_stop) to_pc_.emplace(start + kByte, bytes[i]);    // the PC's port drops such a byte
        }
    }
    void carry(bool to_board, Time start, Bytes bytes) {
        const Faults& f = faults_;
        const int size = static_cast<int>(bytes.size());
        double dice = std::uniform_real_distribution<>(0, 1)(rng_);
        const auto hit = [&](double p) {
            const bool yes = dice >= 0 && dice < p;
            dice -= p;
            injected += yes;
            return yes;
        };
        int bad_stop = -1;
        if (hit(f.flipped_bits)) for (int n = pick(1, 3); n > 0; --n) bytes[pick(0, size - 1)] ^= static_cast<uint8_t>(1 << pick(0, 7));
        if (hit(f.burst)) for (int at = pick(0, size - 1), n = pick(2, 6); n > 0 && at < size; --n) bytes[at++] = static_cast<uint8_t>(pick(0, 255));
        if (hit(f.cut_off)) bytes.resize(pick(0, size - 1));
        if (hit(f.lost_byte)) bytes.erase(bytes.begin() + pick(0, size - 1));
        if (hit(f.extra_byte)) bytes.insert(bytes.begin() + pick(0, size), static_cast<uint8_t>(pick(0, 255)));
        if (hit(f.missing)) return;
        if (hit(f.duplicated)) deliver(to_board, start + size * kByte + spread(), bytes);
        if (hit(f.late)) start += spread();
        const Time length = size * kByte;
        if (hit(f.noise)) {
            const Time at = start + Time{pick(0, static_cast<int>(length.count()))}, how_long = bits(pick(1, 30) / 10.0);
            if (to_board) board_.to_board.noise(at, how_long);
            else board_.noise_towards_pc(board_.now(), how_long);       // hits whatever the board sends next
        }
        if (hit(f.line_break)) {
            const Time at = start + Time{pick(0, static_cast<int>(length.count()) + 1'000'000)}, how_long = std::chrono::microseconds(pick(100, pick(0, 1) ? 30'000 : 1'000));
            if (to_board) board_.to_board.low(at, how_long);
            else board_.noise_towards_pc(board_.now(), how_long);
        }
        if (hit(f.bad_stop)) bad_stop = pick(0, size - 1);
        deliver(to_board, start, bytes, bad_stop);
    }

    Board& board_;
    Faults faults_;
    std::mt19937_64 rng_;
    std::multimap<Time, uint8_t> to_pc_;
    Time reset_at_{0};
    bool any_ = false;
};

}  // namespace rtl
