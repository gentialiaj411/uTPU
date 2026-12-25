// board2-test GROUP[,GROUP...] [--document docs/SERIAL_BATCH_PROTOCOL.md] [--texts N] [--bundle model.utpu]
// The new board controller (rtl/board2) against the protocol document, the simulated board, today's controller and the PC's own code.
// Built and run by tools/board2/run.py. The first failing check of each group is printed. Exit status: 0 pass, 1 fail, 2 error.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "../../../engine/tests/toy.hpp"
#include "board_client.hpp"
#include "engine.hpp"
#include "protocol.hpp"
#include "rtl_board.hpp"
#include "speculative.hpp"

using namespace utpu;
using namespace std::chrono_literals;
using rtl::Bytes, rtl::RtlBoard, rtl::bits, rtl::kByte, rtl::kMaxCount, rtl::kVocab, rtl::kContext;

namespace {
using RtlLink = rtl::RtlLink<RtlBoard>;
int checks = 0, failures = 0;

bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 3) std::printf("FAIL %s\n", what.c_str());
    return ok;
}

std::string hex(const Bytes& b) {
    std::string out;
    char s[4];
    for (uint8_t v : b) { std::snprintf(s, sizeof s, "%02x ", v); out += s; }
    return out.empty() ? "(nothing)" : out;
}
void same(const Bytes& got, const Bytes& want, const std::string& what) { check(got == want, what + ": got " + hex(got) + "want " + hex(want)); }

// ---- frames ----

Bytes with_crc(Bytes b) {
    const uint16_t crc = protocol::crc16(b);
    b.push_back(static_cast<uint8_t>(crc >> 8));
    b.push_back(static_cast<uint8_t>(crc));
    return b;
}
Bytes run_frame(int position, const std::vector<int32_t>& tokens, int given, int tag, int text = 1) {
    Bytes b{0x4D, static_cast<uint8_t>(given << 4 | static_cast<int>(tokens.size())), static_cast<uint8_t>(position), static_cast<uint8_t>(tag), static_cast<uint8_t>(text)};
    for (int32_t t : tokens) { b.push_back(static_cast<uint8_t>(t)); b.push_back(static_cast<uint8_t>(t >> 8)); }
    return with_crc(b);
}
Bytes step_frame(int token, int position, int index) {
    return {0x54, static_cast<uint8_t>(token), static_cast<uint8_t>(token >> 8), static_cast<uint8_t>(position), static_cast<uint8_t>(index), static_cast<uint8_t>(index >> 8)};
}
Bytes run_reply(int tag, int accepted, int32_t next, uint32_t cycles, int32_t logit) {
    Bytes b{0x6D, static_cast<uint8_t>(tag), static_cast<uint8_t>(accepted), static_cast<uint8_t>(next), static_cast<uint8_t>(next >> 8)};
    for (uint32_t v : {cycles, static_cast<uint32_t>(logit)}) for (int s = 0; s < 32; s += 8) b.push_back(static_cast<uint8_t>(v >> s));
    return with_crc(b);
}
Bytes error(int code, int next) { return {0x45, static_cast<uint8_t>(code), static_cast<uint8_t>(next)}; }
const Bytes kInfoReply = with_crc({0x69, 2, static_cast<uint8_t>(kMaxCount), static_cast<uint8_t>(kContext), static_cast<uint8_t>(kContext >> 8),
                                   static_cast<uint8_t>(kVocab), static_cast<uint8_t>(kVocab >> 8)});

uint32_t short_pass(int position, int count) { return static_cast<uint32_t>(900 + 7 * position + 113 * count); }

// ---- the document's examples ----

std::map<std::string, Bytes> read_examples(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::map<std::string, Bytes> out;
    bool here = false;
    for (std::string line; std::getline(in, line);) {
        if (line.starts_with("## ")) here = line.starts_with("## Examples");
        const auto a = line.find('`'), b = line.rfind('`');
        if (!here || !line.starts_with("| ") || a == b) continue;
        Bytes bytes;
        for (std::size_t i = a + 1; i + 1 < b; i += 3) bytes.push_back(static_cast<uint8_t>(std::stoul(line.substr(i, 2), nullptr, 16)));
        const std::string what = line.substr(2, line.find(" |", 2) - 2);
        out.emplace(what.substr(0, what.find(':')), bytes);
    }
    return out;
}

class ExampleModel final : public BoardModel {
public:
    void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override {
        const std::map<int, std::pair<int32_t, int32_t>> after{{3, {512, 81234}}, {4, {300, 100}}, {5, {7000, 200}}, {6, {8191, -5}}, {7, {300, 9}},
                                                               {8, {301, 8}}, {9, {300, 7}}, {10, {301, 1}}, {11, {302, 2}}, {12, {4000, -1'000'000}}};
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto it = after.find(position + static_cast<int>(i));
            best[i] = it == after.end() ? 77 : it->second.first;
            logit[i] = it == after.end() ? 0 : it->second.second;
        }
    }
    int vocab() const override { return 8192; }
    int context() const override { return 128; }
};

// Byte for byte, including the cycle counts, when the clock is the real one. A slower clock would hit the 5.4 s limit
// first, so there the passes are shorter and the expected replies are given those counts.
void test_examples(const std::string& document) {
    const bool real = rtl::kClockHz == 50'000'000;
    const auto ex = read_examples(document);
    check(ex.size() == 12, "the document has twelve examples");
    const auto cycles = [real](int position, int) { return real ? (position == 0 ? 17'000'000u : 18'193'642u) : 5000u + static_cast<uint32_t>(position); };
    const auto adapt = [&](Bytes reply, int position) {
        if (real) return reply;
        const uint32_t c = cycles(position, 0);
        for (int i = 0; i < 4; ++i) reply[static_cast<std::size_t>(5 + i)] = static_cast<uint8_t>(c >> 8 * i);
        reply.resize(13);
        return with_crc(reply);
    };
    ExampleModel model;
    RtlBoard board(model, cycles);
    const auto wait = real ? 400ms : 40ms;
    same(board.ask(ex.at("Info request"), 5ms), ex.at("Info reply"), "example: info");
    same(board.ask(ex.at("Prompt"), wait), adapt(ex.at("Prompt reply"), 0), "example: prompt");
    same(board.ask(ex.at("Damaged frame"), 15ms), ex.at("Damaged frame reply"), "example: damaged frame");
    same(board.ask(ex.at("Guesses"), wait), adapt(ex.at("Guesses reply"), 4), "example: guesses");
    same(board.ask(ex.at("Other text"), 15ms), ex.at("Other text reply"), "example: a frame of another text");
    const uint32_t seven = cycles(7, 1), ten = cycles(10, 3);
    same(board.ask(ex.at("One token"), wait), run_reply(2, 0, 300, seven, 9), "example: one token");
    same(board.ask(ex.at("Mixed"), 15ms), error(3, 8), "example: mixed frame, position 10 after 8");
    board.ask(run_frame(8, {300, 301}, 2, 0), wait);
    same(board.ask(ex.at("Mixed"), wait), run_reply(3, 1, 4000, ten, -1'000'000), "example: mixed frame");
    check(board.decoder.problems.empty(), "decoder: " + (board.decoder.problems.empty() ? "" : board.decoder.problems[0]));
}

// ---- one rule at a time ----

struct Bench {
    explicit Bench(uint32_t (*latency)(int, int) = short_pass) : model(kVocab, kContext), board(model, latency) {
        while (static_cast<int>(text.size()) < kContext) text.push_back(toy::next_token(text, kVocab));     // does not stop at an end token
    }
    ~Bench() { for (const auto& p : board.decoder.problems) check(false, "decoder interface: " + p); }
    Bytes ask(const Bytes& b, Time wait = 15ms) { return board.ask(b, wait); }
    // The first `count` tokens of the text, one by one.
    void fill(int count) { for (int at = 0; at < count; ++at) ask(run_frame(at, {text[static_cast<std::size_t>(at)]}, 1, at), 3ms); }
    int next_position() {   // a frame that skips ahead reveals it without running
        const Bytes r = ask(run_frame(kContext - 1, {5}, 1, 250));
        return r.size() == 3 && r[0] == 0x45 && r[1] == 3 ? r[2] : -1;
    }
    // Makes `position` the next one, with the text's own tokens in front of it.
    void set_next(int position, int tag) {
        const uint64_t before = board.decoder.passes;
        for (int at = 0; at < position;) {
            const int n = std::min(kMaxCount, position - at);
            ask(run_frame(at, {text.begin() + at, text.begin() + at + n}, n, tag), 4ms);
            at += n;
        }
        setup_passes += static_cast<int>(board.decoder.passes - before);
    }
    int setup_passes = 0;
    toy::Model model;
    RtlBoard board;
    std::vector<int32_t> text{1, 50, 60};
    int32_t after(int position) const { return toy::next_token(std::span(text).first(static_cast<std::size_t>(position) + 1), kVocab); }
};

void test_commands() {
    Bench b;
    same(b.ask({'I'}), kInfoReply, "I");
    same(b.ask({'V'}), {'v', 3}, "V");
    same(b.ask({'X'}), {'x', 1}, "X");
    b.fill(3);
    same(b.ask({'I'}), kInfoReply, "I during a text");
    same(b.ask({'V'}), {'v', 3}, "V during a text");
    check(b.next_position() == 3, "I and V do not touch the text");
}

// Every combination of count, given and number of right guesses.
void test_guess_checking() {
    Bench b;
    std::mt19937_64 rng(5);
    int tag = 200;
    for (int round = 0; round < 6; ++round)
        for (int count = 1; count <= kMaxCount; ++count)
            for (int given = 1; given <= count; ++given)
                for (int right = 0; right <= count - given; ++right)
                for (const bool repeat : {false, true}) {
                    if (repeat && right + 1 >= count - given) continue;     // needs a guess after the wrong one
                    const int start = static_cast<int>(rng() % 20);
                    std::vector<int32_t> held(b.text.begin(), b.text.begin() + start), tokens;
                    for (int i = 0; i < given; ++i) tokens.push_back(static_cast<int32_t>(rng() % static_cast<uint64_t>(kVocab)));
                    held.insert(held.end(), tokens.begin(), tokens.end());
                    int32_t next = toy::next_token(held, kVocab);
                    std::vector<int32_t> seen = held;
                    for (int i = 0; i < count - given; ++i) {
                        int32_t t = toy::next_token(seen, kVocab);      // after a wrong guess, the next one is "right" again but must not count
                        if (i == right) t = (t + 1) % kVocab;
                        if (repeat && i > right) t = next;              // or it repeats the last accepted choice
                        tokens.push_back(t);
                        seen.push_back(t);
                        if (i < right) next = toy::next_token(seen, kVocab);
                    }
                    if (start) b.set_next(start, tag);
                    const std::string what = "count " + std::to_string(count) + " given " + std::to_string(given) + " right " + std::to_string(right) + (repeat ? " then a repeat" : "");
                    ++tag;
                    same(b.ask(run_frame(start, tokens, given, tag), 5ms), run_reply(tag & 255, right, next, short_pass(start, count), next * 1000 - 4'000'000), what);
                    check(b.next_position() == start + given + right, what + ": next expected position");
                }
}

void test_errors() {
    const int last = kMaxCount - 1;
    Bench b;
    b.fill(5);
    const auto damaged = [](Bytes f) { f.back() ^= 1; return f; };
    // 01: in every slot, at the edge of the vocabulary
    for (int slot = 0; slot < kMaxCount; ++slot)
        for (const int32_t bad : {kVocab, 65535}) {
            std::vector<int32_t> t(static_cast<std::size_t>(kMaxCount), 7);
            t[static_cast<std::size_t>(slot)] = bad;
            same(b.ask(run_frame(5, t, 1, 1)), error(1, 5), "01 in slot " + std::to_string(slot));
        }
    check(b.ask(run_frame(5, {kVocab - 1}, 1, 1)).size() == 15, "the last token of the vocabulary is allowed");
    // 03, and the count and position ranges
    same(b.ask(run_frame(7, {7}, 1, 1)), error(3, 6), "03");
    same(b.ask(run_frame(255, {7}, 1, 1)), error(2, 6), "02 at position 255");
    b.set_next(kContext - kMaxCount, 9);
    check(b.ask(run_frame(kContext - kMaxCount, std::vector<int32_t>(static_cast<std::size_t>(kMaxCount), 3), kMaxCount, 1)).size() == 15, "a pass may end at the last position");
    check(b.ask(run_frame(kContext - 1, {7}, 1, 1)).size() == 15, "the last position");
    same(b.ask(run_frame(kContext, {7}, 1, 1)), error(2, kContext), "02 just past the context");
    if (last) same(b.ask(run_frame(kContext - last, std::vector<int32_t>(static_cast<std::size_t>(kMaxCount), 3), 1, 1)), error(2, kContext), "02 because of count");
    // 06 is reported without the rest of the frame
    for (const int counts : {0x00, 0x10, 0x01, 0x1F, 0x10 | (kMaxCount + 1), 0x21, (kMaxCount + 1) << 4 | kMaxCount, 0xF1, 0x81, 0x18, 0x19})
        same(b.ask({0x4D, static_cast<uint8_t>(counts)}), error(6, kContext), "06 for counts " + hex({static_cast<uint8_t>(counts)}));
    // the order of the checks
    b.ask({'X'});
    same(b.ask(damaged(run_frame(200, {65535}, 1, 1))), error(7, 0), "07 comes before 01, 02 and 03");
    same(b.ask(run_frame(200, {65535}, 1, 1)), error(1, 0), "01 comes before 02 and 03");
    same(b.ask(run_frame(200, {7}, 1, 1)), error(2, 0), "02 comes before 03");
    check(b.board.decoder.passes == 5 + 1 + 1 + 1 + static_cast<uint64_t>(b.setup_passes), "a refused frame runs nothing");
    // 07 for one wrong bit anywhere after the counts byte, and for a wrong first byte nothing at all
    const Bytes good = run_frame(0, {1, 2, 3}, 1, 9);
    if (kMaxCount >= 3)
        for (std::size_t i = 16; i < good.size() * 8; i += 3) {
            Bytes f = good;
            f[i / 8] ^= static_cast<uint8_t>(1 << i % 8);
            same(b.ask(f), error(7, 0), "07 for bit " + std::to_string(i));
        }
}

void test_quiet() {
    const Bytes bad{0x4D, 0x00};
    Bench b;
    const auto send_at = [&](Time from_end_of_bad, uint8_t byte) { b.board.to_board.byte(b.board.now() + 2 * kByte + from_end_of_bad, byte); };
    const auto measured = [&](const std::string& what, Time want, double late = 1.5) {     // from the end of `bad` to the start of the reply
        const Time end = b.board.now() + 2 * kByte;
        same(b.ask(bad, 80ms), error(6, 0), what);
        const Time took = b.board.reply_start - end;
        check(took > want - bits(1.5) && took < want + bits(late), what + ": the reply came after " + std::to_string(took.count() / 1000) + " us");
    };
    measured("quiet for 10 ms, then the error", 10ms);
    send_at(9ms, 0x00);
    measured("a byte starts the 10 ms again", 19ms + kByte);
    for (int i = 0; i < 5; ++i) b.board.to_board.byte(b.board.now() + 2 * kByte + i * 8ms, 'V');
    measured("commands are discarded too", 32ms + kByte + 10ms);
    b.board.to_board.low(b.board.now() + 2 * kByte + 1ms, 30ms);
    measured("a break is not quiet", 41ms, 11);         // its end can look like the end of one more byte
    // an unknown byte: no reply, but the same rule
    same(b.ask({0x00}, 30ms), {}, "an unknown byte gets no reply");
    b.board.to_board.byte(b.board.now() + 6ms, 'V');
    same(b.ask({0x33}, 30ms), {}, "V within 10 ms of an unknown byte is discarded");
    b.board.to_board.byte(b.board.now() + 11ms, 'V');
    same(b.ask({0x33}, 30ms), {'v', 3}, "V after 10 ms is answered");
    b.board.to_board.byte(b.board.now() + 5ms, 0x11, true);
    b.board.to_board.byte(b.board.now() + 12ms, 'V');
    same(b.ask({0x33}, 30ms), {}, "a byte with a bad stop bit starts the 10 ms again");
    // leftover bytes of a frame at position 84 ('T')
    b.fill(3);
    Bytes rest = run_frame(84, {0x1E0A, 9}, 1, 0x3C);
    rest.erase(rest.begin(), rest.begin() + 2);
    b.ask({'X'});
    b.ask({0x00}, 0ms);
    same(b.ask(rest), {}, "the rest of a frame is not run as T");
    check(b.board.decoder.passes == 3, "the rest of a frame runs nothing");
}

void test_timeouts() {
    Bench b;
    const Bytes f = run_frame(0, {b.text[0]}, 1, 7);
    // half a frame, then the rest
    for (const auto& [gap, whole] : {std::pair{335ms, true}, std::pair{345ms, false}}) {
        b.board.send({f.begin(), f.begin() + 5});
        b.board.run_for(5 * kByte + gap);
        const Bytes r = b.ask({f.begin() + 5, f.end()});
        check(r.size() == (whole ? 15u : 0u), whole ? "a frame may pause for 335 ms" : "after 340 ms half a frame is dropped");
    }
    b.board.send({0x4D});
    b.board.run_for(kByte + 345ms);
    same(b.ask({'V'}), {'v', 3}, "V after a lone M");
    // a pass that never ends
    b.fill(4);
    b.board.decoder.stall_next = true;
    const Bytes again = run_frame(2, {b.text[2]}, 1, 77);
    const Time before = b.board.now() + static_cast<int64_t>(again.size()) * kByte;
    same(b.ask(again, 6s), error(4, 2), "04, and the text now ends where the pass began");
    const double took = std::chrono::duration<double>(b.board.reply_start - before).count();
    check(took > 5.39 && took < 5.41, "the pass limit is 5.4 s, not " + std::to_string(took));
    check(b.board.decoder.last_abort == 16, "dec_abort lasts 16 clocks, not " + std::to_string(b.board.decoder.last_abort));
    same(b.ask(again), run_reply(77, 0, b.text[3], short_pass(2, 1), b.text[3] * 1000 - 4'000'000), "the same frame works after 04");
    // a pass that ends without all its results
    b.board.decoder.short_next = true;
    same(b.ask(run_frame(3, {b.text[3]}, 1, 78), 30ms), error(4, 3), "a missing result is an error, not a wrong text");
    check(b.ask(run_frame(3, {b.text[3]}, 1, 78)).size() == 15, "and the frame can be repeated");
}

void test_positions() {
    Bench b;
    b.fill(20);
    if (kMaxCount >= 2) {       // an old frame arrives again. Its wrong guess overwrites position 11
        const Bytes old = run_frame(10, {b.text[10], (b.text[11] + 1) % kVocab}, 1, 3);
        same(b.ask(old), run_reply(3, 0, b.text[11], short_pass(10, 2), b.text[11] * 1000 - 4'000'000), "an old frame may run again");
    } else b.ask(run_frame(10, {b.text[10]}, 1, 3));
    same(b.ask(run_frame(20, {b.text[20]}, 1, 4)), error(3, 11), "after an old frame the later positions no longer count");
    check(b.ask(run_frame(0, {9}, 1, 5)).size() == 15, "a text can start at position 0 without X");
    same(b.ask(run_frame(11, {9}, 1, 6)), error(3, 1), "and the old text is gone");
    b.ask({'X'});
    same(b.ask(run_frame(1, {9}, 1, 7)), error(3, 0), "X forgets the text");
    b.fill(4);
    b.board.reset();
    b.board.run_for(1ms);
    same(b.ask(run_frame(4, {9}, 1, 8)), error(3, 0), "a reset forgets the text");
}

void test_old_frames() {
    Bench b;
    b.board.decoder.stream = true;
    b.board.decoder.first_logit = [](int i) { return 100 - 7 * i; };
    const auto reply = [&](int32_t next, int position, int index) {
        const uint32_t c = std::max(short_pass(position, 1), static_cast<uint32_t>(kVocab + 8));
        Bytes r = run_reply(0, 0, next, c, 100 - 7 * index);
        r = {r.begin() + 3, r.end() - 2};
        r.insert(r.begin(), 0x52);
        return r;
    };
    const auto step = [&](int position, int index) { return b.ask(step_frame(b.text[static_cast<std::size_t>(position)], position, index), 30ms); };
    same(b.ask(run_frame(3, {1}, 1, 1)), error(3, 0), "a refused M");
    same(step(0, 0), reply(b.after(0), 0, 0), "T still runs after a refused M");
    same(step(1, kVocab - 1), reply(b.after(1), 1, kVocab - 1), "T with another probe");
    same(step(0, 5), reply(b.after(0), 0, 5), "T again");
    same(b.ask(step_frame(1, 3, 0)), error(3, 2), "T does not lower the next position");
    same(b.ask(step_frame(kVocab, 200, 0)), error(1, 2), "T: 01 first");
    same(b.ask(step_frame(1, kContext, 0)), error(2, 2), "T: 02");
    same(b.ask(run_frame(2, {b.text[2]}, 1, 1)), error(9, 2), "after a T frame an M text cannot go on");
    for (int at = 0; at < 3; ++at) check(b.ask(run_frame(at, {b.text[static_cast<std::size_t>(at)]}, 1, at), 30ms).size() == 15, "but it can start");
    const uint64_t passes = b.board.decoder.passes;
    same(step(0, 0), error(8, 3), "T is refused during an M text");
    same(b.ask({'S', 1, 1, 0x05}), error(8, 3), "S is refused during an M text");
    const Bytes slow{'T', 'V', 'V'};
    same(b.ask(slow), error(8, 3), "the rest of a refused T is discarded");
    check(b.board.decoder.passes == passes, "a refused T runs nothing");
    check(b.ask(run_frame(3, {b.text[3]}, 1, 1), 30ms).size() == 15, "M goes on after 08");
    b.ask({'X'});
    same(step(0, 0), reply(b.after(0), 0, 0), "T is allowed again after X");
    check(b.ask({'S', 1, 1, 0x05}).size() == 3, "S is allowed again after X");
}

void test_text_numbers() {
    Bench b;
    b.fill(5);
    const uint64_t passes = b.board.decoder.passes;
    for (int bit = 0; bit < 8; ++bit) same(b.ask(run_frame(5, {b.text[5]}, 1, 1, 1 ^ 1 << bit)), error(9, 5), "09 for wrong bit " + std::to_string(bit) + " of the text number");
    same(b.ask(run_frame(3, {b.text[3]}, 1, 1, 9)), error(9, 5), "09 at an earlier position too");
    same(b.ask(run_frame(6, {b.text[5]}, 1, 1, 9)), error(3, 5), "03 comes before 09");
    same(b.ask(run_frame(5, {kVocab}, 1, 1, 9)), error(1, 5), "01 comes before 09");
    check(b.board.decoder.passes == passes, "none of them ran");
    check(b.ask(run_frame(5, {b.text[5]}, 1, 1)).size() == 15, "the text goes on after 09");
    for (const int number : {0, 255, 1}) {
        check(b.ask(run_frame(0, {b.text[0]}, 1, 1, number)).size() == 15, "position 0 takes any number");
        same(b.ask(run_frame(1, {b.text[1]}, 1, 1, number ^ 0x55)), error(9, 1), "and makes it the text's number");
        same(b.ask(run_frame(1, {b.text[1]}, 1, 1, number)), run_reply(1, 0, b.after(1), short_pass(1, 1), b.after(1) * 1000 - 4'000'000), "the text with that number goes on");
    }
    Bytes damaged = run_frame(0, {b.text[0]}, 1, 1, 77);
    damaged.back() ^= 1;
    b.ask(damaged);
    check(b.ask(run_frame(2, {b.text[2]}, 1, 1)).size() == 15, "a refused frame does not change the number");
}

// kv_scale_err: the pass is an error, whatever it returned, until a text starts at position 0.
void test_scale_error() {
    Bench b;
    b.fill(4);
    b.board.decoder.spoil_next = true;
    const Bytes f = run_frame(4, {b.text[4]}, 1, 9);
    same(b.ask(f), error(10, 4), "0A, and the text ends where the pass began");
    same(b.ask(f), error(10, 4), "0A again for the same frame");
    b.board.decoder.stall_next = true;
    same(b.ask(f, 6s), error(4, 4), "04 in between");
    same(b.ask(f), error(10, 4), "0A survives an aborted pass");
    b.board.decoder.short_next = true;
    same(b.ask(f, 30ms), error(4, 4), "a missing result is reported first");
    b.fill(4);
    check(b.ask(f).size() == 15, "a new text ends it");
    b.ask({'X'});
    b.board.decoder.spoil_next = true;
    same(b.ask(step_frame(b.text[0], 0, 0), 30ms), error(10, 0), "0A for a T frame");
    check(b.ask(step_frame(b.text[0], 0, 0), 30ms).size() == 11, "and the next T frame at position 0 works");
}

// Nobody listens during a pass or a reply, up to the end of the reply's last byte.
void test_busy() {
    Bench b([](int, int) { return static_cast<uint32_t>(rtl::kClockHz / 50); });       // 20 ms
    const Bytes f = run_frame(0, {b.text[0]}, 1, 7);
    const Time end = static_cast<int64_t>(f.size()) * kByte;
    for (const auto& [name, at] : {std::pair{"early in the pass", 1ms + 0ns}, {"late in the pass", 19ms + 0ns}, {"during the reply", 20ms + 5 * kByte},
                                   {"during the last byte of the reply", 20ms + 13 * kByte + bits(5)}}) {
        b.board.to_board.byte(b.board.now() + end + at, 'V');
        check(b.ask(f, 40ms).size() == 15, std::string("a byte ") + name + " is ignored");
    }
    b.board.to_board.byte(b.board.now() + end + 20ms + 15 * kByte + bits(1), 'V');
    check(b.ask(f, 40ms).size() == 17, "a byte right after the reply is heard");
}

// Two gaps of message format 1, which format 2 closes: the board now refuses the frame that used to run on the wrong text.
// The controller and sim_board.cpp must behave alike.
void test_known_gaps() {
    toy::Model hard(kVocab, kContext), soft(kVocab, kContext);
    // 1. A frame of an earlier text, delivered late, can fit exactly into the next text.
    // 2. X reopens T frames, which have no CRC. Stray bytes can then change position 0 of an M text.
    for (const int which : {1, 2}) {
        RtlBoard board(hard, short_pass);
        SimBoard sim(soft);
        Time at{0};
        const auto both = [&](const Bytes& f) -> Bytes {
            const Bytes a = board.ask(f, 30ms);
            for (uint8_t v : f) sim.receive(at += kByte, v);
            sim.advance(at + 1s);
            Bytes s;
            for (const auto& m : sim.take_messages()) s.insert(s.end(), m.bytes.begin(), m.bytes.end());
            at += 10s;
            check(a.size() == s.size() && (a.empty() || a[0] == s[0]) && (a.size() != 3 || a == s) && (a.size() < 5 || a[0] != 'm' || (a[3] == s[3] && a[4] == s[4])), "both boards answer alike");
            return a;
        };
        const std::vector<int32_t> text{11, 12, 13};
        both(run_frame(0, {text[0]}, 1, 1));
        if (which == 1) both(run_frame(0, {99}, 1, 200, 7));                   // the first token of some earlier text
        else { both({'X'}); both(step_frame(99, 0, 0)); }
        const std::string gap = "gap " + std::to_string(which);
        same(both(run_frame(1, {text[1]}, 1, 2)), error(9, 1), gap + " is closed: the text cannot go on");
        both(run_frame(0, {text[0]}, 1, 3, 2));                                // what the PC does after 09
        const Bytes got = both(run_frame(1, {text[1]}, 1, 4, 2));
        check(got.size() == 15 && (got[3] | got[4] << 8) == toy::next_token(std::span(text).first(2), kVocab), gap + ": sent again, the text is right");
    }
}

// ---- random bytes, against sim_board.cpp ----

// The toy model, with its memory open so that good guesses can be made.
class OpenToy final : public BoardModel {
public:
    void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override {
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::size_t at = static_cast<std::size_t>(position) + i;
            memory[at] = tokens[i];
            best[i] = toy::next_token(std::span(memory).first(at + 1), kVocab);
            logit[i] = best[i] * 1000 - 4'000'000;
        }
    }
    int vocab() const override { return kVocab; }
    int context() const override { return kContext; }
    std::vector<int32_t> memory = std::vector<int32_t>(static_cast<std::size_t>(kContext), 0);
};

uint32_t sim_cycles(int position, int count) { return static_cast<uint32_t>(std::lround(short_pass(position, count) * rtl::kPeriod / 20)); }

void test_differential(int streams) {
    std::mt19937_64 rng(11);
    const auto pick = [&](int low, int high) { return std::uniform_int_distribution<>(low, high)(rng); };
    uint64_t messages = 0, passes = 0;
    double worst = 0;
    std::map<int, int> kinds;
    for (int s = 0; s < streams && failures < 3; ++s) {
        OpenToy soft, hard;
        BoardRules rules;
        rules.max_count = kMaxCount;
        rules.cycles = sim_cycles;
        SimBoard sim(soft, rules);
        std::vector<std::pair<Time, uint8_t>> wire;     // start of each byte
        std::vector<SimBoard::Message> want;
        Time at = 1ms, busy{0};
        int next = 0, text = 1;                         // a guess at the board's next position, and the number of the text
        bool open = false;                              // whether an M frame may go on, as far as the replies tell
        const auto collect = [&] {
            for (auto& m : sim.take_messages()) {
                busy = m.start + static_cast<int64_t>(m.bytes.size()) * kByte;
                if (m.bytes[0] == 'm') next = -1;
                if (m.bytes[0] == 'E') next = m.bytes[2];
                open = m.bytes[0] == 'm' || (open && m.bytes[0] != 'x' && m.bytes[0] != 'R' && !(m.bytes[0] == 'E' && m.bytes[1] == 9));
                want.push_back(std::move(m));
            }
        };
        const auto put = [&](const Bytes& bytes) {
            for (uint8_t v : bytes) {
                if (v == 'S') v = 'R';                  // the simulated board has no flash
                // Stay clear of moments where a fraction of a bit decides. The controller's quiet time also counts from the start of a byte.
                for (;;) {
                    const Time end = at + kByte;
                    sim.advance(end - bits(4));
                    collect();
                    const auto timer = sim.next_timer();
                    if (end > busy - bits(3) && end < busy + bits(10)) at += bits(13);    // three clocks between reply bytes add up at 8 clocks per bit
                    else if (timer && end > *timer - bits(3) && end < *timer + bits(13)) at += bits(16);
                    else break;
                }
                wire.emplace_back(at, v);
                sim.receive(at + kByte, v);
                at += kByte;
                collect();
            }
        };
        const auto settle = [&](Time gap) {
            at += gap;
            sim.advance(at);
            collect();
        };
        for (int action = 0; action < 40; ++action) {
            const int kind = pick(0, 99);
            if (kind < 60) {
                const int count = pick(1, kMaxCount), given = pick(1, count);
                int position = next >= 0 ? next : pick(0, 30);
                if (pick(0, 9) == 0) position = pick(0, 3) ? pick(0, std::max(next, 0)) : pick(0, 255);
                if (!open && pick(0, 3)) position = 0;
                if (position == 0 && pick(0, 1)) text = pick(0, 2);
                std::vector<int32_t> seen(soft.memory.begin(), soft.memory.begin() + std::min(position, kContext)), tokens;
                for (int i = 0; i < count; ++i) {
                    int32_t t = i < given || pick(0, 9) < 2 ? pick(0, kVocab - 1) : toy::next_token(seen, kVocab);
                    if (i > given && pick(0, 5) == 0) t = toy::next_token(std::span(seen).first(seen.size() - 1), kVocab);   // the choice before a wrong guess, again
                    if (pick(0, 60) == 0) t = pick(kVocab, 65535);
                    tokens.push_back(t);
                    seen.push_back(t);
                }
                Bytes f = run_frame(position, tokens, given, pick(0, 255), pick(0, 14) ? text : pick(0, 2));
                switch (pick(0, 19)) {
                    case 0: f[static_cast<std::size_t>(pick(0, static_cast<int>(f.size()) - 1))] ^= static_cast<uint8_t>(1 << pick(0, 7)); break;
                    case 1: f.resize(static_cast<std::size_t>(pick(1, static_cast<int>(f.size()) - 1))); break;
                    case 2: f.erase(f.begin(), f.begin() + pick(1, 3)); break;
                    case 3: f.insert(f.begin() + pick(0, static_cast<int>(f.size())), static_cast<uint8_t>(pick(0, 255))); break;
                    default: break;
                }
                const std::size_t before = want.size();
                put(f);
                if (want.size() > before && want.back().bytes[0] == 'm' && want.back().bytes.size() == 15) next = position + given + want.back().bytes[2];
            } else if (kind < 72) put(step_frame(pick(0, kVocab - 1), pick(0, 3) ? std::max(next, 0) : pick(0, 200), 0));
            else if (kind < 78) { put({'X'}); next = 0; }
            else if (kind < 82) put({'V'});
            else if (kind < 86) put({'I'});
            else { Bytes junk(static_cast<std::size_t>(pick(1, 20))); for (auto& v : junk) v = static_cast<uint8_t>(pick(0, 255)); put(junk); }
            const int gap = pick(0, 99);
            settle(gap < 15 ? 0ns : gap < 55 ? Time{std::chrono::microseconds(pick(20, 5000))} : gap < 94 ? Time{std::chrono::microseconds(pick(11'000, 25'000))}
                   : gap < 97 ? Time{std::chrono::milliseconds(pick(300, 334))} : Time{std::chrono::milliseconds(pick(346, 380))});
        }
        settle(500ms);

        RtlBoard board(hard, short_pass);
        const Time shift = board.now();
        for (const auto& [t, v] : wire) board.to_board.byte(t + shift, v);
        board.run_until(at + shift);
        auto got = board.messages.take();
        const std::string where = "stream " + std::to_string(s) + ", message ";
        if (!check(got.size() == want.size(), where + "count: " + std::to_string(got.size()) + " from the RTL, " + std::to_string(want.size()) + " from the simulated board") && got.size() < want.size())
            want.resize(got.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            Bytes w = want[i].bytes;
            if (w[0] == 'm' || w[0] == 'R') {           // the same time, counted by a clock of another speed
                const std::size_t p = w[0] == 'm' ? 5 : 3;
                const uint32_t slow = static_cast<uint32_t>(w[p] | w[p + 1] << 8 | w[p + 2] << 16 | w[p + 3] << 24);
                const uint32_t fast = static_cast<uint32_t>(std::lround(slow * 20 / rtl::kPeriod));
                for (std::size_t k = 0; k < 4; ++k) w[p + k] = static_cast<uint8_t>(fast >> 8 * k);
                if (w[0] == 'm') { w.resize(13); w = with_crc(w); }
                ++passes;
            }
            if (!check(got[i].bytes == w, where + std::to_string(i) + ": got " + hex(got[i].bytes) + "want " + hex(w))) {
                const Time to = std::max(got[i].start - shift, want[i].start), from = i > 1 ? want[i - 2].start : Time{0};
                std::printf("  the simulated board replied at %.3f ms, the RTL at %.3f ms. Before that, byte@ms:", static_cast<double>(want[i].start.count()) / 1e6, static_cast<double>((got[i].start - shift).count()) / 1e6);
                for (const auto& [t, v] : wire) if (t >= from && t <= to) std::printf(" %02x@%.3f", v, static_cast<double>(t.count()) / 1e6);
                std::printf("\n");
                break;
            }
            const double off = std::abs(static_cast<double>((got[i].start - shift - want[i].start).count())) / rtl::kBit;
            worst = std::max(worst, off);
            if (!check(off < 1.5, where + std::to_string(i) + " is " + std::to_string(off) + " bit times off")) break;
            ++kinds[w[0] == 'E' ? w[1] : 256 + w[0]];
        }
        check(hard.memory == soft.memory, where + "memory: both boards hold the same tokens");
        for (const auto& p : board.decoder.problems) check(false, "decoder interface: " + p);
        messages += got.size();
    }
    std::printf("INFO differential streams=%d messages=%llu passes=%llu worst_offset_bits=%.2f errors:", streams, static_cast<unsigned long long>(messages), static_cast<unsigned long long>(passes), worst);
    for (const auto& [k, n] : kinds) if (k < 256) std::printf(" %02d=%d", k, n);
    std::printf("\n");
    if (streams >= 100 && !failures && kMaxCount == 4) for (int code : {1, 2, 3, 6, 7, 8, 9}) check(kinds[code] > 0, "the random streams reach error 0" + std::to_string(code));
}

// ---- T, S, V and X, against rtl/board/board_ctrl.sv ----

void test_original() {
    toy::Model a(kVocab, kContext), b(kVocab, kContext);
    RtlBoard now(a, short_pass);
    now.decoder.stream = true;
    rtl::OldBoard then(now.top(), b, short_pass);
    now.decoder.scribble = then.decoder.scribble = false;
    now.run_until(then.now());
    std::mt19937_64 rng(21);
    const auto pick = [&](int low, int high) { return std::uniform_int_distribution<>(low, high)(rng); };
    int next = 0, frames = 0;
    for (int i = 0; i < 220; ++i) {
        Bytes f;
        Time wait = 25ms;
        const int kind = pick(0, 19);
        if (i == 60 || i == 140) { now.decoder.stall_next = then.decoder.stall_next = true; f = step_frame(3, next, 0); wait = 5500ms; }
        else if (kind < 8) { f = step_frame(pick(0, kVocab - 1), next, pick(0, 3) ? pick(0, kVocab - 1) : 65535); }
        else if (kind == 8) f = step_frame(pick(0, 65535), pick(0, 255), 0);
        else if (kind == 9 && next) f = step_frame(pick(0, kVocab - 1), pick(0, next - 1), 1);
        else if (kind < 16) {
            const int send = pick(0, 8), get = pick(0, 8);
            f = {'S', static_cast<uint8_t>(send), static_cast<uint8_t>(get)};
            for (int k = 0; k < send; ++k) f.push_back(static_cast<uint8_t>(pick(0, 255)));
        } else if (kind == 16) f = pick(0, 1) ? Bytes{'S', 9, 1} : Bytes{'S', 1, 9};
        else if (kind == 17) f = {'X'};
        else if (kind == 18) f = {'V'};
        else { f = step_frame(1, next, 0); f.resize(static_cast<std::size_t>(pick(1, 5))); wait = 360ms; }
        const Time start = std::max(now.now(), then.now());
        now.run_until(start);
        while (then.now() < start) then.clock();
        Time at = start;
        for (uint8_t v : f) { now.to_board.byte(at, v); then.to_board.byte(at, v); at += kByte; }
        now.run_until(at + wait);
        while (then.now() < at + wait) then.clock();
        const auto n = now.messages.take(), o = then.messages.take();
        const std::string what = "frame " + std::to_string(i) + " " + hex(f);
        ++frames;
        if (!check(n.size() == o.size(), what + ": number of replies")) return;
        for (std::size_t k = 0; k < n.size(); ++k) {
            Bytes want = o[k].bytes;
            if (want[0] == 'v') want[1] = 3;            // the one intended difference
            same(n[k].bytes, want, what);
            const double off = std::abs(static_cast<double>((n[k].start - o[k].start).count())) / rtl::kPeriod;
            check(off < 8, what + ": the reply starts " + std::to_string(off) + " clocks apart");
        }
        if (!n.empty() && n[0].bytes[0] == 'R' && f[3] == next && next < kContext - 1) ++next;
        if (f[0] == 'X') next = 0;
        check(now.spi.log == then.spi.log, what + ": the flash pins move alike");
        now.spi.log.clear();
        then.spi.log.clear();
    }
    for (const auto& p : now.decoder.problems) check(false, "decoder interface: " + p);
    std::printf("INFO original frames=%d\n", frames);
}

// ---- whole texts, written by the PC's own code ----

struct Tally { int texts = 0, wrong = 0, stopped = 0, restarts = 0; uint64_t faults = 0, frames = 0, retries = 0, errors = 0, stale = 0, guessed = 0; std::string error; };

void add(Tally& t, RtlBoard& board, BoardClient& client, const RtlLink& link, const std::vector<int32_t>& expected, const std::vector<int32_t>& seen, const Generated* done, const std::string& error) {
    ++t.texts;
    if (done) t.wrong += done->text != expected || seen != expected;
    else {
        ++t.stopped;
        t.error = error;
        t.wrong += seen.size() > expected.size() || !std::equal(seen.begin(), seen.end(), expected.begin());      // what was shown is still right
    }
    if (done) { t.restarts += done->restarts; for (const Pass& p : done->passes) t.guessed += static_cast<uint64_t>(p.accepted); }
    t.faults += link.injected;
    t.frames += client.stats().frames;
    t.retries += client.stats().retries;
    t.errors += client.stats().board_errors;
    t.stale += client.stats().stale_replies;
    for (const auto& p : board.decoder.problems) check(false, "decoder interface: " + p);
}

void write_text(Tally& t, RtlBoard& board, const rtl::Faults& faults, uint64_t seed, const Drafter& drafter, const std::vector<int32_t>& prompt, const std::vector<int32_t>& expected, int limit, int per_pass) {
    RtlLink link(board, faults, seed);
    MeteredConnection metered(link);
    ClientOptions options;
    options.first_tag = static_cast<uint8_t>(seed * 37);
    options.first_text = static_cast<uint8_t>(seed * 101);
    BoardClient client(metered, options);
    std::vector<int32_t> seen = prompt;
    std::optional<Generated> done;
    std::string error;
    try {
        client.connect(kVocab);
        GenerateOptions g;
        g.tokens_per_pass = per_pass;
        g.limit = limit;
        done = generate(client, metered, &drafter, prompt, g, [&](std::span<const int32_t> s, int) { seen.insert(seen.end(), s.begin(), s.end()); });
    } catch (const LinkError& e) { error = e.what(); }
    add(t, board, client, link, expected, seen, done ? &*done : nullptr, error);
}

// Mostly a few milliseconds, sometimes as long as a real pass, so that late copies also meet a busy board.
uint32_t mixed_pass(int position, int count) {
    const uint64_t dice = toy::mix(static_cast<uint64_t>(position) * 16 + static_cast<uint64_t>(count), 5);
    return static_cast<uint32_t>(rtl::kClockHz / 1000 * static_cast<int>(dice % 20 ? 1 + dice / 32 % 6 : 200 + dice / 32 % 200));
}

Tally campaign(int texts, const rtl::Faults& faults, uint64_t seed, int per_pass = 4) {
    Tally t;
    std::mt19937_64 rng(seed);
    const toy::Drafter drafter(kVocab);
    for (int i = 0; i < texts && failures < 3; ++i) {
        std::vector<int32_t> prompt{1};
        for (int n = static_cast<int>(rng() % 12); n > 0; --n) prompt.push_back(3 + static_cast<int32_t>(rng() % static_cast<uint64_t>(kVocab - 3)));
        const int limit = 40 + static_cast<int>(rng() % static_cast<uint64_t>(kContext - 39));
        toy::Model model(kVocab, kContext);
        RtlBoard board(model, mixed_pass);
        write_text(t, board, faults, seed * 1000 + static_cast<uint64_t>(i), drafter, prompt, toy::greedy(prompt, kVocab, limit), limit, per_pass);
    }
    return t;
}

void print(const char* name, const Tally& t) {
    std::printf("CAMPAIGN name=\"%s\" texts=%d frames=%llu faults=%llu retries=%llu board_errors=%llu stale=%llu rereads=%d stopped=%d wrong=%d\n", name, t.texts,
                static_cast<unsigned long long>(t.frames), static_cast<unsigned long long>(t.faults), static_cast<unsigned long long>(t.retries),
                static_cast<unsigned long long>(t.errors), static_cast<unsigned long long>(t.stale), t.restarts, t.stopped, t.wrong);
    std::fflush(stdout);
}

void test_clean(int texts) {
    for (int per_pass = 1; per_pass <= kMaxCount; ++per_pass) {
        const Tally t = campaign(texts, {}, 3, per_pass);
        print(("no faults, " + std::to_string(per_pass) + " per pass").c_str(), t);
        check(t.wrong == 0 && t.stopped == 0 && t.retries == 0, "clean line: right text, no retries " + t.error);
        check(per_pass == 1 || t.guessed > t.frames / 4, "clean line: guesses are used");
    }
}

void test_faults(int texts) {
    const std::pair<const char*, double rtl::Faults::*> kinds[] = {
        {"flipped bits", &rtl::Faults::flipped_bits}, {"damaged bursts", &rtl::Faults::burst}, {"cut off", &rtl::Faults::cut_off},
        {"one byte lost", &rtl::Faults::lost_byte}, {"one byte too many", &rtl::Faults::extra_byte}, {"missing", &rtl::Faults::missing},
        {"repeated", &rtl::Faults::duplicated}, {"late", &rtl::Faults::late}, {"noise on the wire", &rtl::Faults::noise},
        {"line held low", &rtl::Faults::line_break}, {"bad stop bit", &rtl::Faults::bad_stop}, {"board reset", &rtl::Faults::board_reset},
        {"pass never ends", &rtl::Faults::pass_stalls}};
    uint64_t seed = 100;
    for (const auto& [name, member] : kinds) {
        rtl::Faults f;
        f.*member = member == &rtl::Faults::board_reset ? 0.01 : member == &rtl::Faults::pass_stalls ? 0.03 : 0.08;
        const Tally t = campaign(texts, f, ++seed);
        print(name, t);
        check(t.wrong == 0, std::string(name) + ": a wrong text");
        check(t.faults > static_cast<uint64_t>(texts) / 4 || failures, std::string(name) + ": faults were injected");
        check(t.stopped <= t.texts / 10, std::string(name) + ": nearly every text recovers, but " + std::to_string(t.stopped) + " stopped: " + t.error);
        if (failures) return;
    }
    const Tally mild = campaign(4 * texts, rtl::Faults::all(0.01), 500), severe = campaign(texts, rtl::Faults::all(0.04), 501);
    print("everything, 1% each", mild);
    print("everything, 4% each", severe);
    check(mild.wrong == 0 && severe.wrong == 0, "a mix of faults gave a wrong text");
}

// Short texts one after the other on the same line and board, so that late frames of one text meet the next.
void test_texts_in_a_row(int runs) {
    Tally t;
    const toy::Drafter drafter(kVocab);
    std::mt19937_64 rng(31);
    for (int i = 0; i < runs; ++i) {
        toy::Model model(kVocab, kContext);
        RtlBoard board(model, mixed_pass);
        rtl::Faults f;
        f.duplicated = f.late = 0.12;
        RtlLink link(board, f, static_cast<uint64_t>(3000 + i));
        MeteredConnection metered(link);
        ClientOptions options;
        options.first_text = static_cast<uint8_t>(253 + i);     // the number goes through 255 to 0
        BoardClient client(metered, options);
        client.connect(kVocab);
        for (int k = 0; k < 6; ++k) {
            std::vector<int32_t> prompt{1};
            for (int n = static_cast<int>(rng() % 6); n > 0; --n) prompt.push_back(3 + static_cast<int32_t>(rng() % static_cast<uint64_t>(kVocab - 3)));
            GenerateOptions g;
            g.limit = static_cast<int>(prompt.size() + 1 + rng() % 12);
            ++t.texts;
            try {
                const Generated out = generate(client, metered, &drafter, prompt, g);
                t.wrong += out.text != toy::greedy(prompt, kVocab, g.limit);
                t.restarts += out.restarts;
            } catch (const LinkError& e) { ++t.stopped; t.error = e.what(); }
        }
        t.faults += link.injected;
        t.frames += client.stats().frames;
        t.retries += client.stats().retries;
        t.errors += client.stats().board_errors;
        t.stale += client.stats().stale_replies;
        for (const auto& p : board.decoder.problems) check(false, "decoder interface: " + p);
    }
    print("short texts in a row, late frames", t);
    check(t.wrong == 0, "a late frame changed the next text");
    check(t.faults > static_cast<uint64_t>(runs), "frames were late");
}

// ---- the real model, through the C++ engine ----

// Knows the text, and is wrong now and then.
class TextDrafter final : public Drafter {
public:
    explicit TextDrafter(std::vector<int32_t> text) : text_(std::move(text)) {}
    int propose(std::span<const int32_t> seen, std::span<Guess> out) const override {
        int n = 0;
        for (auto& g : out) {
            const std::size_t at = seen.size() + static_cast<std::size_t>(n);
            if (at >= text_.size()) break;
            g = {at % 5 == 3 ? (text_[at] + 1) % kVocab : text_[at], 0.8};
            ++n;
        }
        return n;
    }

private:
    std::vector<int32_t> text_;
};

void test_engine(const std::string& bundle, int texts) {
    const auto model = std::make_shared<const Model>(load_model(bundle));
    if (static_cast<int>(model->p.vocab) != kVocab || static_cast<int>(model->p.max_seq) != kContext) throw std::runtime_error("the bundle does not match this build");
    Tally clean, bad;
    std::mt19937_64 rng(9);
    for (int i = 0; i < texts; ++i) {
        std::vector<int32_t> prompt{1};
        for (int n = 1 + static_cast<int>(rng() % 6); n > 0; --n) prompt.push_back(259 + static_cast<int32_t>(rng() % static_cast<uint64_t>(kVocab - 259)));
        // ordinary decoding: one token at a time
        Engine plain(model);
        std::vector<int32_t> expected = prompt;
        for (int32_t t : prompt) plain.forward({&t, 1});
        while (static_cast<int>(expected.size()) < kContext && !ends_text(plain.argmax())) {
            const int32_t t = plain.argmax();
            expected.push_back(t);
            if (static_cast<int>(expected.size()) < kContext) plain.forward({&t, 1});
        }
        const TextDrafter drafter(expected);
        for (const bool faulty : {false, true}) {
            Engine engine(model);
            EngineModel stand_in(engine);
            RtlBoard board(stand_in, mixed_pass);
            write_text(faulty ? bad : clean, board, faulty ? rtl::Faults::all(0.02) : rtl::Faults{}, static_cast<uint64_t>(700 + i), drafter, prompt, expected, kContext, 1 + i % kMaxCount);
        }
    }
    print("engine, no faults", clean);
    print("engine, everything 2% each", bad);
    check(clean.wrong == 0 && clean.stopped == 0 && clean.retries == 0, "engine: clean line " + clean.error);
    check(bad.wrong == 0, "engine: a wrong text on a bad line");
}

// ---- the real clock ----

// 50 MHz and 434 clocks per bit, with every time limit at its real length. Few cases, because a second is 50 million clocks.
void test_real_time() {
    {
        Bench b;
        const Time end = b.board.now() + 2 * kByte;
        same(b.ask({0x4D, 0x00}, 15ms), error(6, 0), "06 at 50 MHz");
        const Time took = b.board.reply_start - end;
        check(took > 10ms - bits(1) && took < 10ms + bits(1), "10 ms at 50 MHz");
        const Bytes f = run_frame(0, {b.text[0]}, 1, 7);
        for (const auto& [gap, size] : {std::pair{338ms, 15u}, std::pair{342ms, 0u}}) {
            b.board.send({f.begin(), f.begin() + 5});
            b.board.run_for(5 * kByte + gap);
            check(b.ask({f.begin() + 5, f.end()}, 12ms).size() == size, "0.34 s at 50 MHz");
        }
    }
    Tally clean, bad;
    const std::vector<int32_t> prompt{1, 50, 60, 70, 80};
    const auto expected = toy::greedy(prompt, kVocab, 40);
    const toy::Drafter drafter(kVocab);
    for (int i = 0; i < 4; ++i) {
        toy::Model model(kVocab, kContext);
        RtlBoard board(model, [](int, int) { return 50'000u; });
        rtl::Faults f;
        f.flipped_bits = f.burst = f.cut_off = f.lost_byte = f.extra_byte = f.noise = f.bad_stop = f.duplicated = 0.02;
        write_text(i ? bad : clean, board, i ? f : rtl::Faults{}, static_cast<uint64_t>(900 + i), drafter, prompt, expected, 40, 4);
    }
    {   // One pass that never ends, then one lost frame: the board's 5.4 s against the PC's 6 s.
        toy::Model model(kVocab, kContext);
        RtlBoard board(model, [](int, int) { return 50'000u; });
        board.decoder.stall_next = true;
        write_text(bad, board, {}, 1, drafter, prompt, expected, 40, 4);
        check(bad.errors > 0, "error 04 arrives before the PC gives up waiting");
    }
    print("50 MHz, no faults", clean);
    print("50 MHz, bad line", bad);
    check(clean.wrong == 0 && clean.stopped == 0 && clean.retries == 0, "50 MHz: clean line " + clean.error);
    check(bad.wrong == 0 && bad.stopped == 0, "50 MHz: bad line " + bad.error);
}

}  // namespace

int main(int argc, char** argv) try {
    Verilated::commandArgs(argc, argv);
    if (argc < 2) throw std::invalid_argument("usage: board2-test GROUP[,GROUP...] [--document FILE] [--texts N] [--streams N] [--bundle FILE]");
    std::string document = "docs/SERIAL_BATCH_PROTOCOL.md", bundle;
    int texts = 20, streams = 60;
    for (int i = 2; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--document") document = argv[++i];
        else if (a == "--texts") texts = std::atoi(argv[++i]);
        else if (a == "--streams") streams = std::atoi(argv[++i]);
        else if (a == "--bundle") bundle = argv[++i];
    }
    const std::pair<const char*, std::function<void()>> groups[] = {
        {"examples", [&] { test_examples(document); }}, {"commands", test_commands}, {"guesses", test_guess_checking}, {"errors", test_errors},
        {"quiet", test_quiet}, {"timeouts", test_timeouts}, {"positions", test_positions}, {"old_frames", test_old_frames}, {"busy", test_busy},
        {"known_gaps", test_known_gaps}, {"texts", test_text_numbers}, {"scale_error", test_scale_error}, {"in_a_row", [&] { test_texts_in_a_row(texts); }},
        {"differential", [&] { test_differential(streams); }}, {"original", test_original},
        {"clean", [&] { test_clean(texts); }}, {"faults", [&] { test_faults(texts); }}, {"engine", [&] { test_engine(bundle, texts); }}, {"real_time", test_real_time}};
    std::stringstream wanted(argv[1]);
    bool ok = true;
    for (std::string name; std::getline(wanted, name, ',');) {
        const auto g = std::find_if(std::begin(groups), std::end(groups), [&](const auto& x) { return name == x.first; });
        if (g == std::end(groups)) throw std::invalid_argument("no test group called " + name);
        checks = failures = 0;
        const auto began = std::chrono::steady_clock::now();
        const uint64_t clocks = RtlBoard::total_clocks;
        g->second();
        std::printf("TIME %s %.1f s, %llu million clocks\n", name.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(),
                    static_cast<unsigned long long>((RtlBoard::total_clocks - clocks) / 1'000'000));
        std::printf("GROUP %s checks=%d failures=%d\n", name.c_str(), checks, failures);
        std::fflush(stdout);
        ok = ok && !failures;
    }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "board2-test: %s\n", e.what());
    return 2;
}
