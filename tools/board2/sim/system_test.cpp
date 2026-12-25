// system-test GROUP[,GROUP...] --bundle model.utpu [--texts N] [--limit N] [--seed N] [--vocab FILE --ngram FILE] [+join=F]
// The whole system: the PC's own code (board_client.cpp, speculative.cpp) talks bit by bit to the joined RTL (rtl/board2/joined_core.sv),
// whose decoder reads its weights through the flash reader from the flash model. Every text must equal the C++ engine's, which writes it
// one token at a time. Built and run by tools/board2/system.py. Exit status: 0 pass, 1 fail, 2 error.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "Vsystem_tb.h"
#include "board_client.hpp"
#include "drafter.hpp"
#include "engine.hpp"
#include "protocol.hpp"
#include "serial_line.hpp"
#include "speculative.hpp"
#include "verilated.h"
#include "vocabulary.hpp"

using namespace utpu;
using namespace std::chrono_literals;
using rtl::Bytes;

namespace {
constexpr int kMost = TB_TOKENS;
int checks = 0, failures = 0;
int g_argc = 0;
char** g_argv = nullptr;

bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 5) { std::printf("FAIL %s\n", what.c_str()); std::fflush(stdout); }
    return ok;
}

// The joined design and the flash chip, clock by clock.
class SystemBoard {
public:
    explicit SystemBoard(uint64_t seed) : rng_(seed) {
        context_.commandArgs(g_argc, g_argv);
        top_ = std::make_unique<Vsystem_tb>(&context_);
        top_->rxd = 1;
        top_->rst = 1;
        top_->clk = 0;
        top_->eval();
        reset_ = 4;
        for (int i = 0; i < 40; ++i) clock();
    }
    ~SystemBoard() { top_->final(); }

    Time now() const { return rtl::ns(static_cast<double>(cycle_) * rtl::kPeriod); }
    // The reset also reaches the flash reader, which may be in the middle of a byte. The flash model takes that for a mistake, because during an
    // abort it is one. So the reset waits a few clocks for the end of the byte. The real board is only reset when the FPGA is configured.
    void reset() { reset_ = 4; ++resets; }
    void stall_next_pass() { stall_next_ = true; }
    void noise_towards_pc(Time start, Time length) { noise_from_ = static_cast<double>(start.count()); noise_to_ = noise_from_ + static_cast<double>(length.count()); }

    void clock() {
        auto& t = *top_;
        const double now = static_cast<double>(cycle_) * rtl::kPeriod;
        const bool txd = t.txd;
        if (t.started) {
            ++passes;
            started_ = cycle_;
            stall_now_ = std::exchange(stall_next_, false);
            if (stall_now_) { stall_at_ = cycle_ + rng_() % std::max<uint64_t>(last_pass, 1000); lose_ = rng_() % 2; }
        }
        if (t.finished) { last_pass = cycle_ - started_; pass_clocks += last_pass; stall_now_ = false; }
        if (t.aborted) { if (!abort_before_) ++aborts; stall_now_ = false; }
        abort_before_ = t.aborted;
        t.clk = 1;
        half();
        ++cycle_;
        ++total_clocks;
        t.rst = reset_ > 0 && (t.rst || cycle_ < 40 || t.between_bytes);
        if (t.rst) { --reset_; stall_now_ = false; }
        t.hold = stall_now_ && cycle_ >= stall_at_;
        t.lose = lose_;
        t.rxd = to_board.level(now + rtl::kPeriod);
        t.clk = 0;
        half();
        if (context_.gotFinish()) throw std::runtime_error("the simulation stopped itself");
        if (receiver_.sample(txd ^ (now >= noise_from_ && now < noise_to_), now)) {
            ++bytes_to_pc;
            messages.add(receiver_.got);
            if (on_byte) on_byte(receiver_.got);
        }
        if (messages.pending() && receiver_.idle()) messages.tick(rtl::ns(now));
    }

    // Sends the bytes and returns everything that comes back until the line has been quiet for `wait`.
    Bytes ask(const Bytes& bytes, Time wait) {
        while (messages.pending()) clock();       // the end of the last reply
        messages.take();
        Time at = now();
        for (uint8_t b : bytes) { to_board.byte(at, b); at += rtl::kByte; }
        Bytes out;
        for (Time last = at; now() < last + wait;) {
            clock();
            if (messages.pending()) last = now();
            for (auto& m : messages.take()) out.insert(out.end(), m.bytes.begin(), m.bytes.end());
        }
        return out;
    }

    static inline uint64_t total_clocks = 0;
    uint64_t passes = 0, aborts = 0, resets = 0, last_pass = 0, pass_clocks = 0, bytes_to_pc = 0;
    rtl::Sender to_board;
    rtl::Grouper messages;
    std::function<void(const rtl::Receiver::Got&)> on_byte;

private:
    // Half a clock is 1 ns. The flash model changes its pins in the middle of it.
    void half() {
        top_->eval();
        const uint64_t end = time_ + 1000;
        while (top_->eventsPending() && top_->nextTimeSlot() < end) {
            context_.time(top_->nextTimeSlot());
            top_->eval();
        }
        time_ = end;
        context_.time(time_);
    }
    VerilatedContext context_;
    std::unique_ptr<Vsystem_tb> top_;
    std::mt19937_64 rng_;
    rtl::Receiver receiver_;
    uint64_t cycle_ = 0, time_ = 0, started_ = 0, stall_at_ = 0;
    int reset_ = 0;
    bool stall_next_ = false, stall_now_ = false, lose_ = false, abort_before_ = false;
    double noise_from_ = 0, noise_to_ = 0;
};
using Link = rtl::RtlLink<SystemBoard>;

// Knows the text, and guesses wrong at about a quarter of the positions. Which ones depends on the seed.
class Guesser final : public Drafter {
public:
    Guesser(std::vector<int32_t> text, int vocab, uint64_t seed) : text_(std::move(text)), vocab_(vocab), seed_(seed) {}
    int propose(std::span<const int32_t> seen, std::span<Guess> out) const override {
        int n = 0;
        for (auto& g : out) {
            const std::size_t at = seen.size() + static_cast<std::size_t>(n);
            const uint64_t dice = std::mt19937_64(seed_ * 1000 + at)();
            const int32_t right = at < text_.size() ? text_[at] : 5;
            g = {dice % 4 ? right : static_cast<int32_t>((static_cast<uint64_t>(right) + 1 + dice / 4 % static_cast<uint64_t>(vocab_ - 1)) % static_cast<uint64_t>(vocab_)), 0.8};
            ++n;
        }
        return n;
    }

private:
    std::vector<int32_t> text_;
    int vocab_;
    uint64_t seed_;
};

struct Tally {
    int texts = 0, wrong = 0, stopped = 0, restarts = 0;
    uint64_t frames = 0, faults = 0, retries = 0, errors = 0, passes = 0, aborts = 0, resets = 0, right = 0, rejected = 0;
    std::string error;
};
void print(const std::string& name, const Tally& t) {
    std::printf("CAMPAIGN name=\"%s\" texts=%d frames=%llu faults=%llu retries=%llu board_errors=%llu passes=%llu aborts=%llu resets=%llu right_guesses=%llu wrong_guesses=%llu rereads=%d stopped=%d wrong=%d\n",
                name.c_str(), t.texts, static_cast<unsigned long long>(t.frames), static_cast<unsigned long long>(t.faults), static_cast<unsigned long long>(t.retries),
                static_cast<unsigned long long>(t.errors), static_cast<unsigned long long>(t.passes), static_cast<unsigned long long>(t.aborts), static_cast<unsigned long long>(t.resets),
                static_cast<unsigned long long>(t.right), static_cast<unsigned long long>(t.rejected), t.restarts, t.stopped, t.wrong);
    std::fflush(stdout);
}

struct Bench {
    std::shared_ptr<const Model> model;
    int texts = 4, limit = 0;
    uint64_t seed = 1;
    std::string vocab_file, ngram_file;

    int vocab() const { return static_cast<int>(model->p.vocab); }
    int context() const { return static_cast<int>(model->p.max_seq); }

    std::vector<int32_t> greedy(const std::vector<int32_t>& prompt, int length) const {
        Engine engine(model);
        std::vector<int32_t> text = prompt;
        for (std::size_t at = 0;; ++at) {
            engine.forward(std::span(text).subspan(at, 1));
            if (at + 1 < text.size()) continue;
            const int32_t next = engine.argmax();
            if (ends_text(next)) return text;
            text.push_back(next);
            if (static_cast<int>(text.size()) >= length) return text;
        }
    }
    std::vector<int32_t> prompt(std::mt19937_64& rng, int most = 9) const {
        std::vector<int32_t> p{1};
        const int first = vocab() > 600 ? 259 : 259 % vocab();
        for (int n = static_cast<int>(rng() % static_cast<uint64_t>(most)); n > 0; --n) p.push_back(first + static_cast<int32_t>(rng() % static_cast<uint64_t>(vocab() - first)));
        return p;
    }
};

ClientOptions numbered(uint64_t seed) {
    ClientOptions o;
    o.first_tag = static_cast<uint8_t>(seed * 37);
    o.first_text = static_cast<uint8_t>(seed * 101);
    return o;
}

// Writes one text through the client and compares it with the engine's. False if the client gave up.
bool write(Tally& t, const Bench& b, BoardClient& client, MeteredConnection& metered, const Drafter& drafter, const std::vector<int32_t>& prompt,
           const std::vector<int32_t>& expected, int length, int per_pass, double min_chance = 0) {
    std::vector<int32_t> seen = prompt;
    GenerateOptions g;
    g.limit = length;
    g.tokens_per_pass = per_pass;
    g.min_chance = min_chance;
    ++t.texts;
    (void)b;
    try {
        const Generated out = generate(client, metered, &drafter, prompt, g, [&](std::span<const int32_t> s, int) { seen.insert(seen.end(), s.begin(), s.end()); });
        t.wrong += out.text != expected || seen != expected;
        t.restarts += out.restarts;
        for (const Pass& p : out.passes) { t.right += static_cast<uint64_t>(p.accepted); t.rejected += static_cast<uint64_t>(p.guesses - p.accepted); }
        return true;
    } catch (const LinkError& e) {
        ++t.stopped;
        t.error = e.what();
        t.wrong += seen.size() > expected.size() || !std::equal(seen.begin(), seen.end(), expected.begin());      // what was shown must still be right
        return false;
    }
}
void add(Tally& t, const SystemBoard& board, const BoardClient& client, const Link& link) {
    t.frames += client.stats().frames;
    t.faults += link.injected;
    t.retries += client.stats().retries;
    t.errors += client.stats().board_errors;
    t.passes += board.passes;
    t.aborts += board.aborts;
    t.resets += board.resets;
}

// One text per board for each number of tokens per pass, up to the full context.
void test_clean(const Bench& b) {
    std::mt19937_64 rng(b.seed);
    for (int per_pass = 1; per_pass <= kMost; ++per_pass) {
        Tally t;
        for (int i = 0; i < b.texts; ++i) {
            const int length = i == 0 ? b.context() : 24 + static_cast<int>(rng() % 24);
            const auto prompt = b.prompt(rng);
            const auto expected = b.greedy(prompt, length);
            SystemBoard board(rng());
            Link link(board);
            MeteredConnection metered(link);
            BoardClient client(metered, numbered(b.seed + static_cast<uint64_t>(i)));
            client.connect(b.vocab());
            write(t, b, client, metered, Guesser(expected, b.vocab(), rng()), prompt, expected, length, per_pass);
            add(t, board, client, link);
        }
        print("no faults, " + std::to_string(per_pass) + " per pass", t);
        check(t.wrong == 0 && t.stopped == 0 && t.retries == 0 && t.aborts == 0, "clean line, " + std::to_string(per_pass) + " per pass: " + std::to_string(t.wrong) + " wrong, " + t.error);
        if (per_pass > 1) check(t.right > 0 && t.rejected > 0, "both right and wrong guesses were made");
    }
}

// Several texts on one board without a reset, and between them the commands that close a text: X, a flash register read, a T frame.
void test_in_a_row(const Bench& b) {
    std::mt19937_64 rng(b.seed + 50);
    Tally t;
    SystemBoard board(rng());
    Link link(board);
    MeteredConnection metered(link);
    BoardClient client(metered, numbered(253));         // the text number goes through 255 to 0
    client.connect(b.vocab());
    for (int i = 0; i < 2 * b.texts; ++i) {
        const int length = 12 + static_cast<int>(rng() % 20);
        const auto prompt = b.prompt(rng);
        const auto expected = b.greedy(prompt, length);
        write(t, b, client, metered, Guesser(expected, b.vocab(), rng()), prompt, expected, length, 1 + (i + 3) % kMost);
        if (i % 2) continue;
        check(board.ask({0x58}, 2ms) == Bytes{0x78, 0x01}, "X is answered");
        check(board.ask({0x53, 0x01, 0x03, 0x9F}, 2ms) == Bytes{0x73, 0x03, 0x01, 0x20, 0x18}, "the flash chip's identity comes back through the pins");
        // T frames: each asks for one logit. The first token is at position 0, the second sees it.
        Engine engine(b.model);
        for (int p = 0; p < 2; ++p) {
            const int32_t token = p ? static_cast<int32_t>(5 + rng() % 200) : 1;
            const auto logits = engine.forward({&token, 1});
            const int index = static_cast<int>(rng() % static_cast<uint64_t>(b.vocab()));
            const Bytes got = board.ask({0x54, static_cast<uint8_t>(token), static_cast<uint8_t>(token >> 8), static_cast<uint8_t>(p), static_cast<uint8_t>(index), static_cast<uint8_t>(index >> 8)}, 5000ms);
            const auto word = [&](std::size_t at) { int32_t v = 0; for (std::size_t k = 0; k < 4; ++k) v |= static_cast<int32_t>(static_cast<uint32_t>(got[at + k]) << 8 * k); return v; };
            check(got.size() == 11 && got[0] == 0x52 && (got[1] | got[2] << 8) == engine.argmax() && word(7) == logits[static_cast<std::size_t>(index)], "a T frame returns the engine's choice and logit");
        }
    }
    add(t, board, client, link);
    print("texts in a row on one board", t);
    check(t.wrong == 0 && t.stopped == 0 && t.retries == 0, "texts in a row: " + std::to_string(t.wrong) + " wrong, " + t.error);
}

void campaign(const Bench& b, const std::string& name, const rtl::Faults& faults, uint64_t seed, bool aborts) {
    std::mt19937_64 rng(b.seed * 100 + seed);
    Tally t;
    for (int i = 0; i < b.texts; ++i) {
        SystemBoard board(rng());
        Link link(board, faults, rng());
        MeteredConnection metered(link);
        BoardClient client(metered, numbered(rng() % 256));
        try { client.connect(b.vocab()); }
        catch (const LinkError& e) { ++t.texts; ++t.stopped; t.error = e.what(); add(t, board, client, link); continue; }
        for (int k = 0; k < 2; ++k) {
            const int length = 16 + static_cast<int>(rng() % 24);
            const auto prompt = b.prompt(rng);
            const auto expected = b.greedy(prompt, length);
            write(t, b, client, metered, Guesser(expected, b.vocab(), rng()), prompt, expected, length, 1 + (i + k + 3) % kMost);
        }
        add(t, board, client, link);
    }
    print(name, t);
    check(t.wrong == 0, name + ": " + std::to_string(t.wrong) + " wrong texts");
    check(t.faults > 0, name + ": faults were injected");
    check(t.stopped < t.texts, name + ": every text stopped with an error: " + t.error);
    if (aborts) check(t.aborts > 0 && t.resets > 0, name + ": passes were aborted and the board was reset");
}

// Damage on the line. The board is reset at any moment too, in the middle of a pass as well.
void test_faults(const Bench& b) { campaign(b, "every line fault, 2% each", rtl::Faults::all(0.02), 1, false); }

// The weight stream stops at a random moment of the pass, the controller's time limit ends it, and the PC sends the frame again.
void test_aborts(const Bench& b) {
    rtl::Faults f;
    f.pass_stalls = 0.15;
    f.board_reset = 0.05;
    campaign(b, "aborted passes and resets", f, 2, true);
}

// For a build whose KV scales have too few bits: the client must stop with that message, and never show a wrong token.
void test_scale(const Bench& b) {
    std::mt19937_64 rng(b.seed + 70);
    Tally t;
    int told = 0;
    for (int i = 0; i < b.texts; ++i) {
        const auto prompt = b.prompt(rng);
        const auto expected = b.greedy(prompt, 30);
        SystemBoard board(rng());
        Link link(board);
        MeteredConnection metered(link);
        BoardClient client(metered, numbered(b.seed));
        client.connect(b.vocab());
        if (!write(t, b, client, metered, Guesser(expected, b.vocab(), rng()), prompt, expected, 30, kMost)) told += t.error.find("KV scale") != std::string::npos;
        add(t, board, client, link);
    }
    print("KV scales with too few bits", t);
    check(t.wrong == 0, "a wrong token was shown although a KV scale did not fit");
    check(told > 0 && told == t.stopped, "the client says that a KV scale did not fit: " + t.error);
}

// Real prompts, the real guess table and the real clock. Prints where the time of each text goes.
void test_stories(const Bench& b) {
    const Vocabulary words(b.vocab_file);
    const NgramDrafter drafter(b.ngram_file);
    const char* prompts[] = {"Once upon a time", "The robot wanted to learn how to paint", "Lily and Ben went to the park", "Two astronauts landed on the moon and"};
    for (int i = 0; i < b.texts; ++i) {
        const int per_pass = kMost;
        const auto prompt = words.encode(prompts[i % 4]);
        const int length = b.limit ? b.limit : b.context();
        const auto expected = b.greedy(prompt, length);
        SystemBoard board(1);
        Link link(board);
        MeteredConnection metered(link);
        BoardClient client(metered, numbered(b.seed));
        client.connect(b.vocab());
        Tally t;
        const Time begin = board.now();
        const uint64_t clocks = board.pass_clocks;
        write(t, b, client, metered, drafter, prompt, expected, length, per_pass, drafter.min_chance(per_pass));
        const double all = static_cast<double>((board.now() - begin).count()) / 1e6, decoder = static_cast<double>(board.pass_clocks - clocks) * rtl::kPeriod / 1e6;
        add(t, board, client, link);
        std::printf("STORY prompt=\"%s\" tokens=%d new=%d passes=%llu right_guesses=%llu wrong_guesses=%llu total_ms=%.3f decoder_ms=%.3f\n", prompts[i % 4], static_cast<int>(expected.size()),
                    static_cast<int>(expected.size() - prompt.size()), static_cast<unsigned long long>(board.passes), static_cast<unsigned long long>(t.right), static_cast<unsigned long long>(t.rejected), all, decoder);
        std::printf("TEXT %s\n", words.decode(expected).c_str());
        check(t.wrong == 0 && t.stopped == 0 && t.retries == 0, std::string("story \"") + prompts[i % 4] + "\" " + t.error);
        std::fflush(stdout);
    }
}
}  // namespace

int main(int argc, char** argv) try {
    g_argc = argc;
    g_argv = argv;
    if (argc < 2) throw std::invalid_argument("usage: system-test GROUP[,GROUP...] --bundle FILE [--texts N] [--limit N] [--seed N] [--vocab FILE --ngram FILE]");
    Bench b;
    std::string bundle;
    for (int i = 2; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bundle") bundle = argv[++i];
        else if (a == "--texts") b.texts = std::atoi(argv[++i]);
        else if (a == "--limit") b.limit = std::atoi(argv[++i]);
        else if (a == "--seed") b.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--vocab") b.vocab_file = argv[++i];
        else if (a == "--ngram") b.ngram_file = argv[++i];
    }
    b.model = std::make_shared<const Model>(load_model(bundle));
    const std::pair<const char*, void (*)(const Bench&)> groups[] = {{"clean", test_clean}, {"in_a_row", test_in_a_row}, {"faults", test_faults},
        {"aborts", test_aborts}, {"scale", test_scale}, {"stories", test_stories}};
    std::stringstream wanted(argv[1]);
    bool ok = true;
    for (std::string name; std::getline(wanted, name, ',');) {
        const auto g = std::find_if(std::begin(groups), std::end(groups), [&](const auto& x) { return name == x.first; });
        if (g == std::end(groups)) throw std::invalid_argument("no test group called " + name);
        checks = failures = 0;
        const uint64_t clocks = SystemBoard::total_clocks;
        g->second(b);
        std::printf("CLOCKS %s %llu million\nGROUP %s checks=%d failures=%d\n", name.c_str(), static_cast<unsigned long long>((SystemBoard::total_clocks - clocks) / 1'000'000), name.c_str(), checks, failures);
        std::fflush(stdout);
        ok = ok && !failures;
    }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "system-test: %s\n", e.what());
    return 2;
}
