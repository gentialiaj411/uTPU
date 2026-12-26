// host-test docs/SERIAL_BATCH_PROTOCOL.md
// The PC side against the document's examples and against a simulated board on a bad line. No model files needed.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>

#include "board_client.hpp"
#include "known_answers.hpp"
#include "protocol.hpp"
#include "sim_board.hpp"
#include "speculative.hpp"
#include "toy.hpp"

using namespace utpu;
using namespace std::chrono_literals;
using Bytes = std::vector<uint8_t>;

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

template <class Error, class F> std::string message_of(F&& f) {
    try { f(); } catch (const Error& e) { return e.what(); } catch (const std::exception& e) { return std::string("(other error) ") + e.what(); }
    return "(no error)";
}

// ---- the document's examples ----

struct Example { std::string what; Bytes bytes; };

// Reads the table under "## Examples": | description | `hex bytes` |
std::map<std::string, Bytes> read_examples(const char* path) {
    std::ifstream in(path);
    if (!in) { std::printf("cannot open %s\n", path); std::exit(EXIT_FAILURE); }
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

// Plays the board: expects each frame in turn and gives the reply next to it.
class Script final : public Connection {
public:
    explicit Script(std::deque<std::pair<Bytes, Bytes>> lines) : lines_(std::move(lines)) {}
    void write(std::span<const uint8_t> bytes) override {
        check(!lines_.empty(), "script: nothing more was expected");
        if (lines_.empty()) return;
        check(std::ranges::equal(bytes, lines_.front().first), "script: the client's frame equals the document's");
        input_ = lines_.front().second;
        lines_.pop_front();
    }
    std::size_t read(std::span<uint8_t> into, Time timeout) override {
        const std::size_t n = std::min(into.size(), input_.size());
        std::copy_n(input_.begin(), n, into.begin());
        input_.erase(input_.begin(), input_.begin() + static_cast<std::ptrdiff_t>(n));
        if (!n) now_ += timeout;
        return n;
    }
    void discard_input() override { input_.clear(); }
    Time now() override { return now_; }
    void sleep(Time d) override { now_ += d; }
    bool finished() const { return lines_.empty(); }

private:
    std::deque<std::pair<Bytes, Bytes>> lines_;
    Bytes input_;
    Time now_{0};
};

// Gives the answers the document's examples need.
class ExampleModel final : public BoardModel {
public:
    void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override {
        const std::map<int, std::pair<int32_t, int32_t>> after{{3, {512, 81234}}, {4, {300, 100}}, {5, {7000, 200}}, {6, {8191, -5}}, {7, {40, 9}}};
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto it = after.find(position + static_cast<int>(i));
            best[i] = it == after.end() ? 77 : it->second.first;
            logit[i] = it == after.end() ? 0 : it->second.second;
        }
    }
    int vocab() const override { return 8192; }
    int context() const override { return 128; }
};

void test_examples(const char* path) {
    const uint8_t digits[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(protocol::crc16(digits) == 0x29B1, "CRC of 123456789");
    const auto ex = read_examples(path);
    const auto get = [&](const std::string& name) {
        const auto it = ex.find(name);
        check(it != ex.end(), "the document has an example called \"" + name + "\"");
        return it == ex.end() ? Bytes{} : it->second;
    };
    const Bytes ask = get("Info request"), info = get("Info reply"), prompt = get("Prompt"), prompt_reply = get("Prompt reply"),
                guess = get("Guesses"), guess_reply = get("Guesses reply"), alone = get("One token"), mixed = get("Mixed"), damaged = get("Damaged frame"),
                refused = get("Damaged frame reply"),
                other = get("Other text"), other_reply = get("Other text reply");
    check(ex.size() == 12, "every example in the document is tested");
    const int32_t t1[] = {1, 403, 260, 29}, t2[] = {512, 300, 7000, 41}, t3[] = {8191}, t4[] = {300, 301, 302};

    // The client writes these frames and understands these replies. The script has no answer to the last two.
    const Bytes none;
    Script script({{ask, info}, {prompt, prompt_reply}, {guess, refused}, {guess, guess_reply}});
    BoardClient client(script);
    const BoardInfo got = client.connect(8192);
    check(got.max_count == 4 && got.context == 128 && got.vocab == 8192 && got.batches, "info reply");
    PassResult r = client.run(0, t1, 4);
    check(r.accepted == 0 && r.next == 512 && r.cycles == 17'000'000 && r.logit == 81234, "prompt reply");
    r = client.run(4, t2, 1);
    check(r.accepted == 2 && r.next == 8191 && r.cycles == 18'193'642 && r.logit == -5, "guesses reply");
    check(client.stats().board_errors == 1 && client.stats().retries == 1 && script.finished(), "a refused frame is sent again");
    Script tail({{ask, info}, {alone, none}, {mixed, none}});
    ClientOptions single;
    single.attempts = 1;
    single.first_tag = 2;
    single.first_text = 1;       // this client never sends a position 0, so it stays at text 1
    BoardClient last(tail, single);
    last.connect(8192);
    message_of<LinkError>([&] { last.run(7, t3, 1); });
    message_of<LinkError>([&] { last.run(10, t4, 2); });
    check(tail.finished(), "one token and mixed frames");

    // The board, which reads and builds frames with separate code, agrees.
    ExampleModel model;
    BoardRules rules;
    rules.cycles = [](int position, int) { return position == 0 ? 17'000'000u : 18'193'642u; };
    SimBoard board(model, rules);
    Time at{0};
    const auto answer = [&](const Bytes& frame) {
        for (uint8_t b : frame) board.receive(at += SimulatedLink::kByte, b);
        board.advance(at + 1s);
        Bytes out;
        for (const auto& m : board.take_messages()) out.insert(out.end(), m.bytes.begin(), m.bytes.end());
        at += 10s;
        return out;
    };
    check(answer(ask) == info, "board: info");
    check(answer(prompt) == prompt_reply, "board: prompt");
    check(answer(damaged) == refused, "board: damaged frame");
    check(answer(guess) == guess_reply, "board: guesses");
    check(answer(other) == other_reply, "board: a frame of another text");
    check(answer(alone).size() == protocol::kRunReplyBytes, "board: one token");
    check(answer(mixed) == Bytes({0x45, 3, 8}), "board: position 10 skips ahead of 8");
}

// ---- whole texts over a line ----

struct Outcome { bool wrong = false, stopped = false; std::string error; Generated result; LinkStats stats; };

std::vector<int32_t> random_prompt(std::mt19937_64& rng, int vocab) {
    std::vector<int32_t> prompt{1};
    for (int n = static_cast<int>(rng() % 20); n > 0; --n) prompt.push_back(3 + static_cast<int32_t>(rng() % static_cast<uint64_t>(vocab - 3)));
    return prompt;
}

Outcome write_text(Connection& link, std::span<const int32_t> prompt, int vocab, ClientOptions options = {}, int tokens_per_pass = 4) {
    Outcome out;
    const auto expected = toy::greedy({prompt.begin(), prompt.end()}, vocab, 128);
    std::vector<int32_t> seen(prompt.begin(), prompt.end());
    MeteredConnection metered(link);
    BoardClient client(metered, options);
    const toy::Drafter drafter(vocab);
    try {
        client.connect(vocab);
        GenerateOptions g;
        g.tokens_per_pass = tokens_per_pass;
        out.result = generate(client, metered, &drafter, prompt, g, [&](std::span<const int32_t> t, int) { seen.insert(seen.end(), t.begin(), t.end()); });
        out.wrong = out.result.text != expected || seen != expected;
    } catch (const LinkError& e) {
        out.stopped = true;
        out.error = e.what();
        out.wrong = seen.size() > expected.size() || !std::equal(seen.begin(), seen.end(), expected.begin());   // what was shown is still right
    }
    out.stats = client.stats();
    return out;
}

void test_clean_line() {
    std::mt19937_64 rng(1);
    int passes = 0, tokens = 0;
    for (int i = 0; i < 400; ++i) {
        const int vocab = i % 2 ? 8192 : 300;      // 300: some texts end by themselves
        toy::Model model(vocab, 128);
        SimBoard board(model);
        SimulatedLink link(board);
        const auto prompt = random_prompt(rng, vocab);
        const Outcome o = write_text(link, prompt, vocab, {}, 1 + i % 4);
        check(!o.wrong && !o.stopped && o.stats.retries == 0, "clean line " + o.error);
        if (i % 4 == 3) for (const Pass& p : o.result.passes) { passes += p.written > 0; tokens += p.written; }
    }
    check(tokens > passes * 3 / 2, "guesses are used");
}

// A board with other weights than the PC expects must be refused before it writes a text.
void test_known_answers() {
    const auto ask = [](BoardModel& model, const std::vector<KnownAnswer>* answers) {
        SimBoard board(model);
        SimulatedLink link(board);
        BoardClient client(link);
        client.connect(8192);
        if (answers) check_known_answers(client, *answers);
        const std::vector<int32_t> tokens{1, 100, 200, 300, 400, 500, 600, 700, 800, 900};
        return record_known_answers(client, tokens);
    };
    struct OtherLogit final : BoardModel {        // right choices, one unit more on the logit
        toy::Model right{8192, 128};
        void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override {
            right.run(position, tokens, best, logit);
            for (int32_t& l : logit) ++l;
        }
        int vocab() const override { return 8192; }
        int context() const override { return 128; }
    } other;
    toy::Model model(8192, 128);
    const auto answers = ask(model, nullptr);
    check(answers.size() == 10, "an answer for every token");
    try { ask(model, &answers); } catch (const std::exception& e) { check(false, std::string("the right weights are accepted: ") + e.what()); }
    bool refused = false;
    try { ask(other, &answers); } catch (const std::runtime_error& e) { refused = std::string(e.what()).find("wrong numbers") != std::string::npos; }
    check(refused, "wrong weights are noticed");
}

struct Tally { int texts = 0, wrong = 0, stopped = 0, restarts = 0; uint64_t faults = 0, frames = 0, stale = 0; std::string error; };

using Wrap = std::function<std::unique_ptr<Connection>(Connection&)>;

Tally campaign(int texts, Faults faults, bool first_draft = false, const Wrap& wrap = {}) {
    Tally t;
    std::mt19937_64 rng(7);
    for (int i = 0; i < texts; ++i) {
        const int vocab = i % 4 ? 8192 : 300;
        toy::Model model(vocab, 128);
        BoardRules rules;
        rules.first_draft = first_draft;
        SimBoard board(model, rules);
        SimulatedLink link(board, faults, static_cast<uint64_t>(i));
        const auto wrapped = wrap ? wrap(link) : nullptr;
        ClientOptions options;
        options.first_tag = static_cast<uint8_t>(i * 37);
        const Outcome o = write_text(wrapped ? *wrapped : link, random_prompt(rng, vocab), vocab, options);
        ++t.texts;
        t.wrong += o.wrong;
        t.stopped += o.stopped;
        t.restarts += o.result.restarts;
        t.faults += link.faults_injected();
        t.frames += o.stats.frames;
        t.stale += o.stats.stale_replies;
        if (o.stopped) t.error = o.error;
    }
    return t;
}

void print(const char* name, const Tally& t) {
    std::printf("  %-28s %5d texts %7llu frames %6llu faults: %d wrong, %d stopped with an error, %d re-read\n", name, t.texts,
                static_cast<unsigned long long>(t.frames), static_cast<unsigned long long>(t.faults), t.wrong, t.stopped, t.restarts);
}

// Makes every reply look like the answer to the latest frame, which is what a format without a tag amounts to.
class NoTag final : public Connection {
public:
    explicit NoTag(Connection& inner) : inner_(inner) {}
    void write(std::span<const uint8_t> b) override {
        if (b[0] == protocol::kRun) tag_ = b[3];
        inner_.write(b);
    }
    std::size_t read(std::span<uint8_t> into, Time timeout) override {
        // Collects a whole reply so its CRC can be redone. Good enough for a line that only delays and repeats.
        while (held_.empty()) {
            Bytes b(1);
            if (!inner_.read(b, timeout)) return 0;
            if (b[0] == protocol::kRunReply) {
                b.resize(protocol::kRunReplyBytes);
                for (std::size_t have = 1; have < b.size();) {
                    const std::size_t n = inner_.read(std::span(b).subspan(have), 100ms);
                    if (!n) { b.resize(have); break; }
                    have += n;
                }
                if (b.size() == protocol::kRunReplyBytes && protocol::crc16(std::span(b).first(13)) == (b[13] << 8 | b[14])) {
                    b[1] = tag_;
                    const uint16_t crc = protocol::crc16(std::span(b).first(13));
                    b[13] = static_cast<uint8_t>(crc >> 8);
                    b[14] = static_cast<uint8_t>(crc);
                }
            }
            held_ = b;
        }
        const std::size_t n = std::min(into.size(), held_.size());
        std::copy_n(held_.begin(), n, into.begin());
        held_.erase(held_.begin(), held_.begin() + static_cast<std::ptrdiff_t>(n));
        return n;
    }
    void discard_input() override { held_.clear(); inner_.discard_input(); }
    Time now() override { return inner_.now(); }
    void sleep(Time d) override { inner_.sleep(d); }

private:
    Connection& inner_;
    Bytes held_;
    uint8_t tag_ = 0;
};

void test_faults() {
    const std::pair<const char*, double Faults::*> kinds[] = {
        {"flipped bits", &Faults::flipped_bits}, {"damaged bursts", &Faults::burst}, {"cut off", &Faults::cut_off},
        {"one byte lost", &Faults::lost_byte}, {"one byte too many", &Faults::extra_byte}, {"missing", &Faults::missing},
        {"duplicated", &Faults::duplicated}, {"late", &Faults::late}, {"board reset", &Faults::board_reset}, {"pass aborted", &Faults::pass_stalls}};
    for (const auto& [name, member] : kinds) {
        Faults f;
        f.*member = member == &Faults::board_reset ? 0.01 : 0.08;     // a text needs up to 32 passes to be read again
        const Tally t = campaign(250, f);
        print(name, t);
        check(t.wrong == 0 && t.faults > 100, name);
        check(t.stopped < t.texts / 20, std::string(name) + ": nearly every text recovers");
    }
    const Tally mild = campaign(3000, Faults::all(0.01)), severe = campaign(1000, Faults::all(0.05));
    print("everything, 1% each", mild);
    print("everything, 5% each", severe);
    check(mild.wrong == 0 && severe.wrong == 0, "a mix of faults never changes the text");
    check(severe.stopped > 0 && severe.error.find("gave up at position") != std::string::npos, "giving up is reported: " + severe.error);
}

// The same line and client, but the board follows the first version of the document. If this found nothing, the test above
// would prove nothing.
void test_first_draft_fails() {
    Faults f;
    f.duplicated = f.late = 0.08;
    const Tally board = campaign(400, f, true);
    const Tally tag = campaign(400, f, false, [](Connection& c) { return std::make_unique<NoTag>(c); });
    print("first draft's board rules", board);
    print("no tag in the reply", tag);
    check(board.wrong > 0 && tag.wrong > 0, "the campaign detects the first draft's mistakes");
}

// Short texts one after the other on one line, so that a late frame meets the next text. Returns the number of wrong texts.
int texts_in_a_row(int runs, bool ignore_text, uint64_t& lost) {
    std::mt19937_64 rng(17);
    int wrong = 0;
    for (int i = 0; i < runs; ++i) {
        toy::Model model(8192, 128);
        BoardRules rules;
        rules.ignore_text = ignore_text;
        SimBoard board(model, rules);
        Faults f;
        f.duplicated = f.late = 0.15;
        SimulatedLink link(board, f, static_cast<uint64_t>(i));
        MeteredConnection metered(link);
        ClientOptions options;
        options.first_tag = static_cast<uint8_t>(i * 37);
        options.first_text = static_cast<uint8_t>(i * 101);             // some runs go through 255 to 0
        BoardClient client(metered, options);
        client.connect(8192);
        const toy::Drafter drafter(8192);
        for (int k = 0; k < 8; ++k) {
            const auto prompt = random_prompt(rng, 8192);
            GenerateOptions g;
            g.limit = static_cast<int>(prompt.size() + 1 + rng() % 16);
            try {
                const Generated out = generate(client, metered, &drafter, prompt, g);
                wrong += out.text != toy::greedy(prompt, 8192, g.limit);
                lost += static_cast<uint64_t>(out.restarts);
            } catch (const LinkError&) {}                               // giving up is allowed, a wrong text is not
        }
    }
    return wrong;
}

void test_texts_in_a_row() {
    uint64_t lost = 0, unused = 0;
    const int with = texts_in_a_row(500, false, lost), without = texts_in_a_row(500, true, unused);
    std::printf("  4000 short texts in a row: %d wrong, %llu re-read. Without the text number: %d wrong\n", with, static_cast<unsigned long long>(lost), without);
    check(with == 0, "a late frame never changes the next text");
    check(without > 0 && lost > 0, "the campaign would notice a missing text number");
}

// ---- single situations ----

struct Bench {
    explicit Bench(BoardRules rules = {}, ClientOptions options = {}) : model(8192, 128), board(model, rules), link(board), client(link, options) { client.connect(8192); }
    // Feeds the model's own text up to `count` tokens and returns it.
    std::vector<int32_t> fill(int count) {
        text = toy::greedy({1, 50, 60}, 8192, 128);
        for (int at = 0; at < count; ++at) client.run(at, std::span(text).subspan(static_cast<std::size_t>(at), 1), 1);
        return text;
    }
    int32_t next(int position) { return client.run(position, std::span(text).subspan(static_cast<std::size_t>(position), 1), 1).next; }
    toy::Model model;
    SimBoard board;
    SimulatedLink link;
    BoardClient client;
    std::vector<int32_t> text;
};

Bytes frame(int position, std::vector<int32_t> tokens, int given, uint8_t tag, uint8_t text = 1) {      // 1: the first text of a client
    Bytes b{0x4D, static_cast<uint8_t>(given << 4 | static_cast<int>(tokens.size())), static_cast<uint8_t>(position), tag, text};
    for (int32_t t : tokens) { b.push_back(static_cast<uint8_t>(t)); b.push_back(static_cast<uint8_t>(t >> 8)); }
    const uint16_t crc = protocol::crc16(b);
    b.push_back(static_cast<uint8_t>(crc >> 8));
    b.push_back(static_cast<uint8_t>(crc));
    return b;
}

void test_situations() {
    {   // An old frame arrives again after the text has moved on. Its rejected guess overwrites a token that counts.
        for (const bool draft : {false, true}) {
            BoardRules rules;
            rules.first_draft = draft;
            Bench b(rules);
            b.fill(41);
            b.link.resend(frame(39, {b.text[39], 5}, 1, 200), 0ns);      // the guess 5 lands on position 40
            b.link.sleep(2s);
            bool lost = false;
            int32_t next = -1;
            try { next = b.next(41); } catch (const TextLost&) { lost = true; }
            if (draft) check(!lost && next != b.text[42], "first draft: a repeated old frame corrupts the text unnoticed");
            else check(lost, "a repeated old frame is noticed");
        }
    }
    {   // A frame at position 84 ('T') loses its first two bytes, so the rest looks like a T frame for an earlier position.
        for (const bool draft : {false, true}) {
            BoardRules rules;
            rules.first_draft = draft;
            Bench b(rules);
            b.fill(84);
            Bytes rest = frame(84, {0x1E0A, 9, 9}, 1, 0x3C);
            rest.erase(rest.begin(), rest.begin() + 2);                  // 54 3C 01 0A 1E 09: token 013C at position 0A
            b.link.resend(rest, 0ns);
            b.link.sleep(2s);
            const int32_t next = b.next(84);
            check((next == b.text[85]) != draft, "leftover bytes run a T frame only under the first draft");
        }
    }
    {   // The answer to the previous frame arrives again, just after the next frame went out.
        Bench b;
        b.fill(20);
        Bytes stale{0x6D, 22, 0, 9, 0, 1, 0, 0, 0, 1, 0, 0, 0};           // tag 22 belongs to an earlier frame
        const uint16_t crc = protocol::crc16(stale);
        stale.push_back(static_cast<uint8_t>(crc >> 8));
        stale.push_back(static_cast<uint8_t>(crc));
        b.link.inject(stale, 5ms);
        check(b.next(20) == b.text[21] && b.client.stats().stale_replies == 1 && b.client.stats().retries == 0, "a stale reply is skipped without a retry");
    }
    {   // A lost reply costs one timeout, one pause and nothing else.
        Bench b;
        b.fill(5);
        const Time before = b.link.now();
        Faults f;
        f.missing = 1;
        b.link.set_faults(f);
        const std::string error = message_of<LinkError>([&] { b.next(5); });
        check(error == "gave up at position 5 after 6 attempts: no reply", "silence is reported: " + error);
        const auto seconds = std::chrono::duration<double>(b.link.now() - before).count();
        check(seconds > 37.9 && seconds < 38.2, "six timeouts of 6 s and five pauses of 0.4 s");
    }
    {   // The board aborts a pass, then forgets everything.
        Bench b;
        b.fill(30);
        b.board.stall_next_pass();
        check(b.next(30) == b.text[31] && b.client.stats().board_errors == 1, "an aborted pass is repeated");
        b.board.reset();
        const std::string error = message_of<TextLost>([&] { b.next(31); });
        check(error == "the board expected position 0, not 31", "a reset is noticed: " + error);
    }
    {   // A frame of an earlier text is delivered late and fits exactly into the next one. Without the text number nobody notices.
        for (const bool ignore : {false, true}) {
            BoardRules rules;
            rules.ignore_text = ignore;
            Bench b(rules);
            b.fill(3);                                                   // text 1
            const auto old = b.text[0] + 1;
            b.fill(1);                                                   // text 2 has got to position 1
            b.link.resend(frame(0, {old}, 1, 200, 1), 0ns);
            b.link.sleep(2s);
            bool lost = false;
            int32_t next = -1;
            try { next = b.next(1); } catch (const TextLost& e) { lost = std::string(e.what()).find("another text") != std::string::npos; }
            check(ignore ? !lost && next != b.text[2] : lost, "a late frame of another text is noticed only through its text number");
        }
    }
    {   // Stray bytes: an X, then a T frame for position 0. The board must not go on with the M text.
        for (const bool ignore : {false, true}) {
            BoardRules rules;
            rules.ignore_text = ignore;
            Bench b(rules);
            b.fill(1);
            b.link.resend(Bytes{'X'}, 0ns);
            b.link.resend(Bytes{'T', 99, 0, 0, 0, 0}, 5ms);
            b.link.sleep(2s);
            bool lost = false;
            int32_t next = -1;
            try { next = b.next(1); } catch (const TextLost&) { lost = true; }
            check(ignore ? !lost && next != b.text[2] : lost, "after X and T only position 0 goes on");
        }
    }
    {   // A KV scale that does not fit is an error, never a text. The next text works again.
        Bench b;
        b.fill(5);
        b.board.spoil_next_scale();
        const std::string error = message_of<LinkError>([&] { b.next(5); });
        check(error.find("error 10 (a KV scale") != std::string::npos, "error 0A is reported: " + error);
        b.fill(5);
        check(b.next(5) == b.text[6], "a new text after error 0A");
    }
    {   // Wrong or missing board.
        toy::Model model(300, 128);
        SimBoard board(model);
        SimulatedLink link(board);
        BoardClient client(link);
        std::string error = message_of<LinkError>([&] { client.connect(8192); });
        check(error.find("300 tokens") != std::string::npos, "wrong vocabulary: " + error);
        Faults f;
        f.missing = 1;
        link.set_faults(f);
        error = message_of<LinkError>([&] { client.connect(300); });
        check(error == "no uTPU board answered", "no board: " + error);
    }
    {   // An older build: refused, unless the caller describes it.
        std::mt19937_64 rng(3);
        toy::Model model(8192, 128);
        BoardRules rules;
        rules.old_build = true;
        SimBoard board(model, rules);
        SimulatedLink link(board);
        const auto prompt = random_prompt(rng, 8192);
        const Outcome refused = write_text(link, prompt, 8192);
        check(refused.stopped && refused.error.find("no error check") != std::string::npos, "old board refused: " + refused.error);
        ClientOptions options;
        options.old_board.vocab = 8192;
        options.old_board.context = 128;
        const Outcome allowed = write_text(link, prompt, 8192, options);
        check(!allowed.wrong && !allowed.stopped, "old board, one token per pass " + allowed.error);
        check(std::ranges::all_of(allowed.result.passes, [](const Pass& p) { return p.given + p.guesses == 1; }), "old board gets no guesses");
    }
}

// The board must reject every frame with up to three wrong bits, for every frame size.
void test_crc_distance() {
    for (int count = 1; count <= 4; ++count) {
        Bytes f = frame(17, std::vector<int32_t>(static_cast<std::size_t>(count), 4660), 1, 90);
        const int bits = static_cast<int>(f.size()) * 8;
        const auto valid = [&] { return protocol::crc16(std::span(f).first(f.size() - 2)) == (f[f.size() - 2] << 8 | f.back()); };
        const auto flip = [&](int i) { f[static_cast<std::size_t>(i / 8)] ^= static_cast<uint8_t>(1 << i % 8); };
        check(valid(), "undamaged frame");
        int missed = 0;
        for (int a = 0; a < bits; ++a) {
            flip(a);
            missed += valid();
            for (int b = 0; b < a; ++b) {
                flip(b);
                missed += valid();
                for (int c = 0; c < b; ++c) { flip(c); missed += valid(); flip(c); }
                flip(b);
            }
            flip(a);
        }
        check(missed == 0, "CRC finds up to three wrong bits");
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::printf("usage: host-test docs/SERIAL_BATCH_PROTOCOL.md\n"); return EXIT_FAILURE; }
    test_examples(argv[1]);
    test_crc_distance();
    test_clean_line();
    test_situations();
    test_known_answers();
    test_faults();
    test_first_draft_fails();
    test_texts_in_a_row();
    std::printf(failures ? "%d failures\n" : "all host tests pass\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
