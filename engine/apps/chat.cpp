// utpu-chat "Once upon a time" [options]
// Streams a story from the board, or from a simulated one, and shows how many tokens each pass gave.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <fcntl.h>
#include <io.h>
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

#include "known_answers.hpp"
#include "serial_port.hpp"
#include "sim_board.hpp"
#include "speculative.hpp"
#include "vocabulary.hpp"

using namespace utpu;

namespace {

constexpr const char* kUsage = R"(usage: utpu-chat PROMPT [options]
  --port NAME          real board, e.g. COM5 or /dev/ttyUSB1 (default: simulated board)
  --tokens N           length of prompt and story together (default: the board's context)
  --tokens-per-pass N  most tokens checked in one pass (default: 4; 1 turns guessing off)
  --min-chance P       stop guessing below this chance (default: the study's value, stored in the table)
  --table FILE         guess table         (default: build/engine/stories_8192.ngram)
  --vocab FILE         vocabulary          (default: build/engine/stories_8192.vocab)
  --model FILE         model for the simulated board (default: build/engine/specdec_15m_8192_kv4_ctx128.utpu)
  --answers FILE       known answers, compared before the first text on a real board (default: engine/data/stories_8192.answers)
  --no-check           leave that out
  --record FILE        write such a file for PROMPT from the simulated board, and stop
  --pace               simulated board: print at the speed estimated for the real one
  --faults P           simulated board: damage this share of messages, for example 0.1
  --no-color           do not mark accepted guesses in green
  --old-board CONTEXT  allow an older build without error checking, which must have this program's vocabulary)";

struct Arguments {
    std::string prompt, port, table = "build/engine/stories_8192.ngram", vocab = "build/engine/stories_8192.vocab",
                model = "build/engine/specdec_15m_8192_kv4_ctx128.utpu";
    int tokens = 0, tokens_per_pass = 4, old_board = 0;
    std::optional<double> min_chance;
    double faults = 0;
    std::string answers = "engine/data/stories_8192.answers", record;
    bool pace = false, color = true, check = true;
};

// Windows passes main() text in the system's old code page, which loses characters. The wide command line does not.
std::vector<std::string> utf8_arguments(int argc, char** argv) {
#ifdef _WIN32
    (void)argc, (void)argv;
    int n = 0;
    wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &n);
    std::vector<std::string> out;
    for (int i = 1; wide && i < n; ++i) {
        std::string s(static_cast<std::size_t>(WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr)), '\0');
        WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, s.data(), static_cast<int>(s.size()), nullptr, nullptr);
        s.pop_back();
        out.push_back(std::move(s));
    }
    LocalFree(wide);
    return out;
#else
    return {argv + 1, argv + argc};
#endif
}

std::filesystem::path file(const std::string& utf8) { return std::filesystem::path(std::u8string(utf8.begin(), utf8.end())); }

Arguments parse(const std::vector<std::string>& args) {
    Arguments a;
    bool have_prompt = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& s = args[i];
        const auto value = [&]() -> const std::string& { if (++i >= args.size()) throw std::invalid_argument(s + " needs a value"); return args[i]; };
        const auto number = [&](auto convert) {
            const std::string& v = value();
            std::size_t used = 0;
            const auto n = [&] { try { return convert(v, &used); } catch (const std::logic_error&) { throw std::invalid_argument(s + ": not a number: " + v); } }();
            if (used != v.size()) throw std::invalid_argument(s + ": not a number: " + v);
            return n;
        };
        const auto integer = [&] { return number([](const std::string& v, std::size_t* used) { return std::stoi(v, used); }); };
        const auto real = [&] { return number([](const std::string& v, std::size_t* used) { return std::stod(v, used); }); };
        if (s == "--port") a.port = value();
        else if (s == "--tokens") a.tokens = integer();
        else if (s == "--tokens-per-pass") a.tokens_per_pass = integer();
        else if (s == "--min-chance") a.min_chance = real();
        else if (s == "--table") a.table = value();
        else if (s == "--vocab") a.vocab = value();
        else if (s == "--model") a.model = value();
        else if (s == "--answers") a.answers = value();
        else if (s == "--no-check") a.check = false;
        else if (s == "--record") a.record = value();
        else if (s == "--pace") a.pace = true;
        else if (s == "--faults") a.faults = real();
        else if (s == "--no-color") a.color = false;
        else if (s == "--old-board") a.old_board = integer();
        else if (s.starts_with("--")) throw std::invalid_argument("unknown option " + s);
        else if (!have_prompt) { a.prompt = s; have_prompt = true; }
        else throw std::invalid_argument("put the prompt in quotes");
    }
    if (!have_prompt) throw std::invalid_argument(kUsage);
    if (a.tokens_per_pass < 1 || a.tokens < 0 || a.faults < 0 || a.faults > 1) throw std::invalid_argument("option out of range");
    return a;
}

// Prints token by token, but never half a character: colour codes in the middle of one would break it.
class Printer {
public:
    explicit Printer(bool color) : color_(color) {}
    void add(std::string_view bytes, bool guessed) {
        held_ += bytes;
        std::size_t whole = held_.size();
        for (std::size_t back = 1; back <= std::min<std::size_t>(3, held_.size()); ++back) {
            const auto b = static_cast<uint8_t>(held_[held_.size() - back]);
            if ((b & 0xC0) == 0x80) continue;                         // inside a character: look for its first byte
            const std::size_t length = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
            if (length > back) whole = held_.size() - back;
            break;
        }
        if (whole) print(whole, guessed);
    }
    void finish() { if (!held_.empty()) print(held_.size(), false); }

private:
    void print(std::size_t n, bool guessed) {
        if (color_ && guessed) std::fputs("\x1b[32m", stdout);
        std::fwrite(held_.data(), 1, n, stdout);
        if (color_ && guessed) std::fputs("\x1b[0m", stdout);
        held_.erase(0, n);
    }
    bool color_;
    std::string held_;
};

double seconds(Time t) { return std::chrono::duration<double>(t).count(); }

int run(int argc, char** argv) {
    const Arguments a = parse(utf8_arguments(argc, argv));
    bool color = a.color && isatty(fileno(stdout));
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    _setmode(_fileno(stdout), _O_BINARY);
    HANDLE console = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    color = color && GetConsoleMode(console, &mode) && SetConsoleMode(console, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#endif
    const Vocabulary vocabulary(file(a.vocab));
    std::optional<NgramDrafter> drafter;
    if (a.tokens_per_pass > 1) {
        drafter.emplace(file(a.table));
        if (drafter->vocab() != vocabulary.size()) throw std::runtime_error("the guess table and the vocabulary belong to different models");
    }
    const std::vector<int32_t> prompt = vocabulary.encode(a.prompt);

    // Either a real port, or model, board and line in software.
    std::optional<Engine> engine;
    std::optional<EngineModel> model;
    std::optional<SimBoard> board;
    std::unique_ptr<Connection> connection;
    if (!a.port.empty()) {
        connection = open_serial_port(a.port);
    } else {
        engine.emplace(std::make_shared<const Model>(load_model(file(a.model))));
        model.emplace(*engine);
        board.emplace(*model);
        connection = std::make_unique<SimulatedLink>(*board, Faults::all(a.faults / 10), static_cast<uint64_t>(std::time(nullptr)));
    }
    MeteredConnection link(*connection);
    ClientOptions client_options;
    const auto now = std::chrono::system_clock::now().time_since_epoch().count() / 1000;
    client_options.first_tag = static_cast<uint8_t>(now);
    client_options.first_text = static_cast<uint8_t>(now >> 8);
    if (a.old_board) {
        client_options.old_board.vocab = vocabulary.size();
        client_options.old_board.context = a.old_board;
    }
    BoardClient client(link, client_options);
    client.connect(vocabulary.size());
    if (!a.record.empty()) {
        if (!board) throw std::invalid_argument("--record takes its answers from the simulated board, not from a real one");
        std::ofstream out(file(a.record));
        for (const KnownAnswer& k : record_known_answers(client, prompt)) out << k.token << ' ' << k.next << ' ' << k.logit << '\n';
        out.close();
        if (!out) throw std::runtime_error("cannot write " + a.record);
        return EXIT_SUCCESS;
    }
    // An old board's replies do not carry the logit.
    if (!board && a.check && client.info().batches) check_known_answers(client, load_known_answers(file(a.answers)));

    GenerateOptions options;
    options.limit = a.tokens;
    options.tokens_per_pass = a.tokens_per_pass;
    options.min_chance = a.min_chance.value_or(drafter ? drafter->min_chance(a.tokens_per_pass) : 0);

    const auto real_start = std::chrono::steady_clock::now();
    const Time board_start = link.now();
    std::fputs(a.prompt.c_str(), stdout);
    std::fflush(stdout);
    Printer printer(color);
    const auto show = [&](std::span<const int32_t> tokens, int guessed) {
        if (a.pace && board) std::this_thread::sleep_until(real_start + (link.now() - board_start));
        for (int i = 0; i < static_cast<int>(tokens.size()); ++i) printer.add(vocabulary.bytes(tokens[i]), i < guessed);
        std::fflush(stdout);
    };
    const Generated g = generate(client, link, drafter ? &*drafter : nullptr, prompt, options, show);
    const double board_seconds = seconds(link.now() - board_start);
    printer.finish();
    std::fputs("\n", stdout);
    std::fflush(stdout);

    int writing = 0, by_size[protocol::kMaxCount + 1] = {};
    double cycles = 0;
    for (const Pass& p : g.passes) {
        cycles += p.board_cycles;
        if (p.written) { ++writing; ++by_size[p.written]; }
    }
    const int written = static_cast<int>(g.text.size() - prompt.size());
    std::fprintf(stderr, "\n%d tokens in %d passes: %.2f tokens per pass (", written, writing, writing ? static_cast<double>(written) / writing : 0.0);
    bool first = true;
    for (int n = 1; n <= protocol::kMaxCount; ++n)
        if (by_size[n]) { std::fprintf(stderr, "%s%d x %d", first ? "" : ", ", by_size[n], n); first = false; }
    std::fprintf(stderr, "), plus %d to read the prompt\n", static_cast<int>(g.passes.size()) - writing);
    std::fprintf(stderr, "%s: %.1f s, %.2f million cycles per pass%s\n", board ? "simulated board, estimated time" : "board", board_seconds,
                 g.passes.empty() ? 0.0 : cycles / static_cast<double>(g.passes.size()) / 1e6, g.ended ? "; the model ended the story" : "");
    const LinkStats& s = client.stats();
    if (s.retries || s.stale_replies || g.restarts)
        std::fprintf(stderr, "link trouble, all recovered: %llu retries, %llu stale replies skipped, %d times the text was sent again\n",
                     static_cast<unsigned long long>(s.retries), static_cast<unsigned long long>(s.stale_replies), g.restarts);
    return EXIT_SUCCESS;
}
}  // namespace

int main(int argc, char** argv) try {
    return run(argc, argv);
} catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "\nutpu-chat: %s\n", e.what());
    return EXIT_FAILURE;
}
