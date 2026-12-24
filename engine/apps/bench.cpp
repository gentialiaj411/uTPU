// utpu-bench BUNDLE [--kernels NAME] [--threads N] [--batch N] [--tokens N] [--repeat N]
// Greedy decode when batch is 1; otherwise feeds fixed tokens `batch` at a time. Prints one JSON object.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"

int main(int argc, char** argv) try {
    std::string path, kernels = "auto";
    int threads = 1, batch = 1, tokens = 0, repeat = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&] { if (++i >= argc) throw std::invalid_argument(a + " needs a value"); return argv[i]; };
        if (a == "--kernels") kernels = value();
        else if (a == "--threads") threads = std::atoi(value());
        else if (a == "--batch") batch = std::atoi(value());
        else if (a == "--tokens") tokens = std::atoi(value());
        else if (a == "--repeat") repeat = std::atoi(value());
        else if (path.empty() && a[0] != '-') path = a;
        else throw std::invalid_argument("unknown argument " + a);
    }
    if (path.empty()) throw std::invalid_argument("usage: utpu-bench BUNDLE [--kernels NAME] [--threads N] [--batch N] [--tokens N] [--repeat N]");
    const utpu::Kernels* k = utpu::kernels_by_name(kernels.c_str());
    if (!k) throw std::invalid_argument("kernels not available: " + kernels);
    const auto model = std::make_shared<const utpu::Model>(utpu::load_model(path));
    utpu::Engine engine(model, {threads, k, batch});
    const int limit = static_cast<int>(model->p.max_seq);
    tokens = tokens > 0 ? std::min(tokens, limit) : limit;

    using Clock = std::chrono::steady_clock;
    std::vector<double> rates;
    std::vector<double> step_us;
    for (int r = 0; r <= repeat; ++r) {   // the first run warms caches and clocks and is dropped
        engine.truncate(0);
        int32_t next = 1;
        const auto begin = Clock::now();
        for (int at = 0; at < tokens;) {
            const int n = std::min(batch, tokens - at);
            std::vector<int32_t> in(n, next);
            const auto t0 = Clock::now();
            engine.forward(in);
            next = engine.argmax(n - 1);
            if (r) step_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            at += n;
        }
        if (r) rates.push_back(tokens / std::chrono::duration<double>(Clock::now() - begin).count());
    }
    std::sort(rates.begin(), rates.end());
    std::sort(step_us.begin(), step_us.end());
    const auto at = [&](double q) { return step_us[static_cast<std::size_t>(q * static_cast<double>(step_us.size() - 1))]; };
    std::printf("{\"kernels\": \"%s\", \"threads\": %d, \"batch\": %d, \"tokens\": %d, \"runs\": %d, \"tokens_per_second_median\": %.1f, "
                "\"tokens_per_second_min\": %.1f, \"tokens_per_second_max\": %.1f, \"step_us_p50\": %.1f, \"step_us_p99\": %.1f}\n",
                k->name, engine.threads(), batch, tokens, repeat, rates[rates.size() / 2], rates.front(), rates.back(), at(0.5), at(0.99));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "utpu-bench: %s\n", e.what());
    return 1;
}
