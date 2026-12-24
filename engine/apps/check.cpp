// utpu-check MODEL TABLE PROMPTS [--tokens-per-pass N] [--min-chance P] [--like-study] [--faults P] [--vocab FILE] [--threads N]
// PROMPTS has one prompt per line: the total length to stop at, then the prompt's token ids. For each one this writes the
// text twice, one token at a time with the engine alone and through the whole PC side with a simulated board, and compares.
// Prints one JSON object. tools/specdec/check_host.py runs it on the study's prompts.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "sim_board.hpp"
#include "speculative.hpp"
#include "vocabulary.hpp"

using namespace utpu;

namespace {
struct Task { int limit = 0; std::vector<int32_t> prompt; };
struct Result { std::vector<int32_t> text; std::string error; bool same = false; int written = 0, writing = 0, passes = 0, restarts = 0; uint64_t retries = 0; };

double percentile(std::vector<double>& v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5)];
}

// Counts the real time the engine spends standing in for the board.
class TimedModel final : public BoardModel {
public:
    explicit TimedModel(Engine& e) : inner_(e) {}
    void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override {
        const auto begin = std::chrono::steady_clock::now();
        inner_.run(position, tokens, best, logit);
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
    }
    int vocab() const override { return inner_.vocab(); }
    int context() const override { return inner_.context(); }
    std::vector<double> us;

private:
    EngineModel inner_;
};

std::vector<int32_t> greedy(Engine& engine, const Task& task) {
    engine.truncate(0);
    std::vector<int32_t> text = task.prompt;
    for (std::size_t at = 0;; ++at) {
        engine.forward(std::span(text).subspan(at, 1));
        if (at + 1 < text.size()) continue;
        const int32_t next = engine.argmax();
        if (ends_text(next)) return text;
        text.push_back(next);
        if (static_cast<int>(text.size()) >= task.limit) return text;
    }
}
}  // namespace

int main(int argc, char** argv) try {
    std::vector<std::string> files;
    std::string vocab_path;
    GenerateOptions options;
    std::optional<double> min_chance;
    double faults = 0;
    int threads = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&] { if (++i >= argc) throw std::invalid_argument(a + " needs a value"); return argv[i]; };
        if (a == "--tokens-per-pass") options.tokens_per_pass = std::atoi(value());
        else if (a == "--min-chance") min_chance = std::atof(value());
        else if (a == "--like-study") options.count_like_study = true;
        else if (a == "--faults") faults = std::atof(value());
        else if (a == "--vocab") vocab_path = value();
        else if (a == "--threads") threads = std::max(1, std::atoi(value()));
        else if (!a.starts_with("--")) files.push_back(a);
        else throw std::invalid_argument("unknown argument " + a);
    }
    if (files.size() != 3) throw std::invalid_argument("usage: utpu-check MODEL TABLE PROMPTS [--tokens-per-pass N] [--min-chance P] [--like-study] [--faults P] [--vocab FILE] [--threads N]");
    const auto model = std::make_shared<const Model>(load_model(files[0]));
    const auto load_begin = std::chrono::steady_clock::now();
    const NgramDrafter drafter(files[1]);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_begin).count();
    options.min_chance = min_chance.value_or(drafter.min_chance(options.tokens_per_pass));
    std::optional<Vocabulary> vocabulary;
    if (!vocab_path.empty()) vocabulary.emplace(vocab_path);

    std::vector<Task> tasks;
    std::ifstream in(files[2]);
    if (!in) throw std::runtime_error("cannot open " + files[2]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream words(line);
        Task t;
        words >> t.limit;
        for (int32_t id; words >> id;) t.prompt.push_back(id);
        tasks.push_back(std::move(t));
    }

    std::vector<Result> results(tasks.size());
    std::vector<std::vector<double>> host(threads), engine_us(threads);
    std::atomic<std::size_t> next{0};
    const auto work = [&](int worker) {
        Engine reference(model), engine(model);
        TimedModel board_model(engine);
        for (std::size_t i; (i = next++) < tasks.size();) {
            Result& r = results[i];
            try {
                const std::vector<int32_t> expected = greedy(reference, tasks[i]);
                SimBoard board(board_model);
                SimulatedLink line(board, Faults::all(faults / 10), i + 1);
                MeteredConnection link(line);
                BoardClient client(link);
                std::vector<int32_t> seen = tasks[i].prompt;
                std::string shown;
                try {
                    client.connect(static_cast<int>(model->p.vocab));
                    GenerateOptions o = options;
                    o.limit = tasks[i].limit;
                    const Generated g = generate(client, link, &drafter, tasks[i].prompt, o, [&](std::span<const int32_t> t, int) {
                        seen.insert(seen.end(), t.begin(), t.end());
                        if (vocabulary) for (int32_t id : t) shown += vocabulary->bytes(id);   // what the chat program does before printing
                    });
                    r.same = g.text == expected && seen == expected;
                    r.restarts = g.restarts;
                    r.passes = static_cast<int>(g.passes.size());
                    for (const Pass& p : g.passes) {
                        r.written += p.written;
                        r.writing += p.written > 0;
                        host[worker].push_back(std::chrono::duration<double, std::micro>(p.host).count());
                    }
                } catch (const LinkError& e) {
                    r.error = e.what();
                    r.same = seen.size() <= expected.size() && std::equal(seen.begin(), seen.end(), expected.begin());
                }
                r.retries = client.stats().retries;
                r.text = std::move(seen);
            } catch (const std::exception& e) {
                r.error = std::string("failed: ") + e.what();
            }
        }
        engine_us[worker] = std::move(board_model.us);
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& t : pool) t.join();

    std::vector<double> h, e;
    for (auto& v : host) h.insert(h.end(), v.begin(), v.end());
    for (auto& v : engine_us) e.insert(e.end(), v.begin(), v.end());
    std::printf("{\"tokens_per_pass_limit\": %d, \"min_chance\": %.17g, \"table_entries\": %zu, \"table_load_ms\": %.2f, \"passes_timed\": %zu, "
                "\"pc_us\": {\"p50\": %.2f, \"p99\": %.2f, \"max\": %.2f}, \"engine_as_board_us\": {\"p50\": %.1f, \"p99\": %.1f},\n \"results\": [\n",
                options.tokens_per_pass, options.min_chance, drafter.entries(), load_ms, h.size(), percentile(h, 0.5), percentile(h, 0.99), percentile(h, 1),
                percentile(e, 0.5), percentile(e, 0.99));
    bool all = true;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const Result& r = results[i];
        all = all && r.same;
        std::string text;
        for (int32_t t : r.text) text += (text.empty() ? "" : ", ") + std::to_string(t);
        std::string error;
        for (char c : r.error) { if (c == '"' || c == '\\') error += '\\'; error += c; }
        std::printf("  {\"same\": %s, \"error\": \"%s\", \"written\": %d, \"writing_passes\": %d, \"passes\": %d, \"retries\": %llu, \"restarts\": %d, \"tokens\": [%s]}%s\n",
                    r.same ? "true" : "false", error.c_str(), r.written, r.writing, r.passes, static_cast<unsigned long long>(r.retries), r.restarts, text.c_str(),
                    i + 1 < results.size() ? "," : "");
    }
    std::printf("]}\n");
    return all ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& e) {
    std::fprintf(stderr, "utpu-check: %s\n", e.what());
    return EXIT_FAILURE;
}
