#include "utpu/capi.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

#include "drafter.hpp"
#include "engine.hpp"
#include "utpu/fixed.hpp"
#include "vocabulary.hpp"

struct utpu_engine {
    utpu::Engine engine;
};
struct utpu_drafter {
    utpu::NgramDrafter drafter;
};
struct utpu_vocabulary {
    utpu::Vocabulary vocabulary;
};

namespace {
thread_local std::string last_error;

template <class F> int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}
}  // namespace

extern "C" {

const char* utpu_last_error(void) { return last_error.c_str(); }

utpu_engine* utpu_open(const char* path, const char* kernels, int threads, int max_batch) {
    utpu_engine* out = nullptr;
    guarded([&] {
        const utpu::Kernels* k = utpu::kernels_by_name(kernels ? kernels : "auto");
        if (!k) throw std::invalid_argument(std::string("kernels not available on this machine: ") + kernels);
        auto model = std::make_shared<const utpu::Model>(utpu::load_model(path));
        out = new utpu_engine{utpu::Engine(std::move(model), {threads, k, max_batch})};
    });
    return out;
}

void utpu_close(utpu_engine* e) { delete e; }
int utpu_vocab(const utpu_engine* e) { return static_cast<int>(e->engine.model().p.vocab); }
int utpu_max_seq(const utpu_engine* e) { return static_cast<int>(e->engine.model().p.max_seq); }
int utpu_position(const utpu_engine* e) { return e->engine.position(); }
const char* utpu_kernels(const utpu_engine* e) { return e->engine.kernels().name; }

int utpu_forward(utpu_engine* e, const int32_t* tokens, int n, int32_t* argmax, int32_t* logits) {
    return guarded([&] {
        if (n < 1) throw std::invalid_argument("batch size out of range");
        const auto result = e->engine.forward({tokens, static_cast<std::size_t>(n)});
        for (int i = 0; argmax && i < n; ++i) argmax[i] = e->engine.argmax(i);
        if (logits) std::copy(result.begin(), result.end(), logits);
    });
}

int utpu_truncate(utpu_engine* e, int position) {
    return guarded([&] { e->engine.truncate(position); });
}

utpu_drafter* utpu_drafter_open(const char* path) {
    utpu_drafter* out = nullptr;
    guarded([&] { out = new utpu_drafter{utpu::NgramDrafter(path)}; });
    return out;
}

void utpu_drafter_close(utpu_drafter* d) { delete d; }
double utpu_drafter_min_chance(const utpu_drafter* d, int tokens_per_pass) { return d->drafter.min_chance(tokens_per_pass); }

int utpu_drafter_propose(const utpu_drafter* d, const int32_t* text, int n, int count, int32_t* tokens, double* chances) {
    int made = -1;
    guarded([&] {
        std::vector<utpu::Guess> out(static_cast<std::size_t>(count));
        const int got = d->drafter.propose({text, static_cast<std::size_t>(n)}, out);
        for (int i = 0; i < got; ++i) { tokens[i] = out[i].token; chances[i] = out[i].chance; }
        made = got;
    });
    return made;
}

utpu_vocabulary* utpu_vocabulary_open(const char* path) {
    utpu_vocabulary* out = nullptr;
    guarded([&] { out = new utpu_vocabulary{utpu::Vocabulary(path)}; });
    return out;
}

void utpu_vocabulary_close(utpu_vocabulary* v) { delete v; }

int utpu_vocabulary_encode(const utpu_vocabulary* v, const char* text, int32_t* tokens, int space) {
    int size = -1;
    guarded([&] {
        const auto ids = v->vocabulary.encode(text);
        std::copy_n(ids.begin(), std::min<std::size_t>(ids.size(), static_cast<std::size_t>(space)), tokens);
        size = static_cast<int>(ids.size());
    });
    return size;
}

int utpu_vocabulary_decode(const utpu_vocabulary* v, const int32_t* tokens, int n, char* text, int space) {
    int size = -1;
    guarded([&] {
        const std::string s = v->vocabulary.decode({tokens, static_cast<std::size_t>(n)});
        std::copy_n(s.begin(), std::min<std::size_t>(s.size(), static_cast<std::size_t>(space)), text);
        size = static_cast<int>(s.size());
    });
    return size;
}

int64_t utpu_rshift_rne(int64_t x, unsigned shift) { return utpu::fixed::rshift_rne(x, shift); }
int64_t utpu_div_rne(int64_t n, int64_t d) { return utpu::fixed::div_rne(n, d); }
int64_t utpu_div_const(int64_t v, uint32_t d) { return utpu::fixed::div_const(v, d); }
uint64_t utpu_isqrt_shifted(uint64_t v, unsigned s) { return utpu::fixed::isqrt(static_cast<unsigned __int128>(v) << s); }

}  // extern "C"
