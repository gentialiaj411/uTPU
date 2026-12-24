#include "utpu/capi.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

#include "engine.hpp"
#include "utpu/fixed.hpp"

struct utpu_engine {
    utpu::Engine engine;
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

int64_t utpu_rshift_rne(int64_t x, unsigned shift) { return utpu::fixed::rshift_rne(x, shift); }
int64_t utpu_div_rne(int64_t n, int64_t d) { return utpu::fixed::div_rne(n, d); }
int64_t utpu_div_const(int64_t v, uint32_t d) { return utpu::fixed::div_const(v, d); }
uint64_t utpu_isqrt_shifted(uint64_t v, unsigned s) { return utpu::fixed::isqrt(static_cast<unsigned __int128>(v) << s); }

}  // extern "C"
