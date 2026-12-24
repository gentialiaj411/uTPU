// Every vector kernel against the scalar reference, on random and extreme inputs. No model files needed.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "kernels.hpp"
#include "thread_pool.hpp"
#include "utpu/fixed.hpp"

using namespace utpu;

namespace {
std::mt19937_64 rng(1);
int failures = 0;

int64_t pick(int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); }

void check(bool ok, const char* kernels, const char* what) {
    if (ok) return;
    if (failures++ < 10) std::printf("FAIL %s: %s\n", kernels, what);
}

std::vector<int32_t> activations(int n, int64_t limit) {
    std::vector<int32_t> x(n);
    const int mode = static_cast<int>(pick(0, 3));
    for (auto& v : x) v = static_cast<int32_t>(mode == 0 ? 0 : mode == 1 ? (pick(0, 1) ? limit : -limit) : pick(-limit, limit));
    return x;
}

void test_matvec(const Kernels& k, bool int4) {
    enum { kRandom, kExtreme, kLargestProducts, kTinyShifts, kCases };
    for (int trial = 0; trial < 800; ++trial) {
        const int rows = static_cast<int>(pick(1, 40)), cols = 2 * static_cast<int>(pick(1, 200)), groups = (cols + 31) / 32;
        const int top = int4 ? 7 : 127, mode = trial % kCases;
        std::vector<int8_t> codes(static_cast<std::size_t>(rows) * cols);
        for (auto& c : codes)
            c = static_cast<int8_t>(mode == kLargestProducts ? top : mode == kExtreme ? (pick(0, 1) ? top : -top) : pick(-top, top));
        std::vector<uint32_t> mult(static_cast<std::size_t>(rows) * groups), shift(mult.size());
        const int low_shift = static_cast<int>(pick(0, 30));   // low shifts push results past 2^31, where only scalar is exact
        for (auto& m : mult) m = static_cast<uint32_t>(mode == kTinyShifts ? pick(0, 9) : mode == kRandom ? pick(0, 32767) : 32767);
        for (auto& s : shift) s = static_cast<uint32_t>(mode == kTinyShifts ? pick(0, 3) : mode == kLargestProducts ? pick(36, 40) : pick(low_shift, 40));
        const PackedMatrix w = pack_matrix(rows, cols, int4, codes, mult, shift);
        for (int i = 0; i < 20; ++i) {
            const int r = static_cast<int>(pick(0, rows - 1)), c = static_cast<int>(pick(0, cols - 1));
            check(w.code(r, c) == codes[static_cast<std::size_t>(r) * cols + c], "pack", "code round trip");
        }
        QuantizedVector a;
        a.resize(cols);
        auto x = activations(cols, mode == kTinyShifts ? pick(1, 50) : (int64_t{1} << pick(0, 31)) - 1);
        if (mode == kLargestProducts) std::fill(x.begin(), x.end(), pick(0, 1) ? INT32_MAX : -INT32_MAX);
        quantize_vector(k, x.data(), cols, a);
        for (int b = 0; b < w.blocks; ++b) {
            int32_t want[kBlockRows] = {}, got[kBlockRows] = {};
            bool want_throw = false, got_throw = false;
            try { scalar_kernels().matvec_block(w, b, a, want); } catch (const std::overflow_error&) { want_throw = true; }
            try { k.matvec_block(w, b, a, got); } catch (const std::overflow_error&) { got_throw = true; }
            check(want_throw == got_throw, k.name, "overflow detection");
            for (int i = 0; !want_throw && i < kBlockRows; ++i) check(want[i] == got[i], k.name, int4 ? "int4 matvec" : "int8 matvec");
        }
    }
}

void test_rest(const Kernels& k) {
    const Kernels& ref = scalar_kernels();
    for (int trial = 0; trial < 5000; ++trial) {
        const int n = static_cast<int>(pick(1, 64)), qmax = pick(0, 1) ? 127 : 7;
        const auto x = activations(n, int64_t{1} << pick(0, 30));
        const int32_t peak = ref.peak_abs(x.data(), n);
        check(peak == k.peak_abs(x.data(), n), k.name, "peak_abs");
        int8_t want[64], got[64];
        ref.quantize(x.data(), n, peak, qmax, want);
        k.quantize(x.data(), n, peak, qmax, got);
        for (int i = 0; i < n; ++i) check(want[i] == got[i], k.name, "quantize");
    }
    for (int trial = 0; trial < 1000; ++trial) {
        const bool extreme = pick(0, 1);
        const auto code = [&] { return static_cast<int8_t>(extreme ? (pick(0, 1) ? 127 : -127) : pick(-127, 127)); };
        const int stride = 32 * static_cast<int>(pick(1, 2)), tokens = static_cast<int>(pick(1, 20));
        std::vector<int8_t> q(stride), keys(static_cast<std::size_t>(stride) * tokens);
        for (auto& v : q) v = code();
        for (auto& v : keys) v = code();
        std::vector<int32_t> want(tokens), got(tokens);
        ref.key_dots(q.data(), keys.data(), stride, tokens, want.data());
        k.key_dots(q.data(), keys.data(), stride, tokens, got.data());
        check(want == got, k.name, "key_dots");

        const int hs = 2 * static_cast<int>(pick(1, 32));
        std::vector<int8_t> pairs(static_cast<std::size_t>(hs) * kValueGroup);
        for (auto& v : pairs) v = code();
        std::vector<int32_t> prob(kValueGroup);
        for (auto& v : prob) v = static_cast<int32_t>(extreme ? 32767 : pick(0, 32767));
        const int32_t peak = static_cast<int32_t>(pick(1, int64_t{1} << pick(0, 30)));
        std::vector<int64_t> sa(hs, 5), sb(hs, 5);
        ref.accumulate_values(prob.data(), pairs.data(), hs, peak, sa.data());
        k.accumulate_values(prob.data(), pairs.data(), hs, peak, sb.data());
        check(sa == sb, k.name, "accumulate_values");

        const auto x = activations(hs, int64_t{1} << pick(0, 30));
        std::vector<int16_t> cos(hs), sin(hs);
        for (auto& v : cos) v = static_cast<int16_t>(extreme ? (pick(0, 1) ? 32767 : -32767) : pick(-32767, 32767));
        for (auto& v : sin) v = static_cast<int16_t>(pick(-32767, 32767));
        auto ra = x, rb = x;
        ref.rotate(ra.data(), cos.data(), sin.data(), hs);
        k.rotate(rb.data(), cos.data(), sin.data(), hs);
        check(ra == rb, k.name, "rotate");
    }
    for (int trial = 0; trial < 4000; ++trial) {
        const int n = static_cast<int>(pick(1, 200));
        const auto x = activations(n, int64_t{1} << pick(0, 30)), y = activations(n, int64_t{1} << pick(0, 30));
        std::vector<int32_t> a(n), b(n);

        std::vector<int32_t> peaks(n);
        const int peak_bits = static_cast<int>(pick(0, 30));
        for (auto& v : a) v = static_cast<int32_t>(pick(-1032256, 1032256));
        for (auto& v : peaks) v = static_cast<int32_t>(pick(1, int64_t{1} << peak_bits));
        b = a;
        const int64_t scale = pick(0, int64_t{1} << pick(0, 45));
        const auto shift = static_cast<unsigned>(pick(1, 45));
        const int qmax = pick(0, 1) ? 127 : 7;
        int32_t best_a = 0, best_b = 0;
        bool throw_a = false, throw_b = false;
        try { best_a = ref.rescale_scores(a.data(), peaks.data(), n, scale, shift, qmax); } catch (const std::overflow_error&) { throw_a = true; }
        try { best_b = k.rescale_scores(b.data(), peaks.data(), n, scale, shift, qmax); } catch (const std::overflow_error&) { throw_b = true; }
        check(throw_a == throw_b && (throw_a || (a == b && best_a == best_b)), k.name, "rescale_scores");

        for (auto& v : a) v = static_cast<int32_t>(pick(0, 32767));
        b = a;
        const int64_t recip = pick(0, int64_t{1} << pick(1, 33));
        ref.normalize(a.data(), n, recip);
        k.normalize(b.data(), n, recip);
        check(a == b, k.name, "normalize");

        std::vector<uint16_t> gamma(n);
        for (auto& v : gamma) v = static_cast<uint16_t>(pick(0, 65535));
        const RmsScale rms{pick(1, int64_t{1} << pick(1, 40)), static_cast<unsigned>(pick(1, 14)), pick(0, INT32_MAX), static_cast<unsigned>(pick(1, 40))};
        ref.rms_scale(x.data(), gamma.data(), n, rms, a.data());
        k.rms_scale(x.data(), gamma.data(), n, rms, b.data());
        check(a == b, k.name, "rms_scale");

        std::vector<int32_t> gate(1027, 32767);
        for (int i = 0; i < 1026; ++i) gate[i] = i * 32;
        const SwigluScale sw{pick(0, INT32_MAX), static_cast<unsigned>(pick(1, 45)), pick(0, 32767), static_cast<unsigned>(pick(1, 40))};
        ref.swiglu(x.data(), y.data(), gate.data(), n, sw, a.data());
        k.swiglu(x.data(), y.data(), gate.data(), n, sw, b.data());
        check(a == b, k.name, "swiglu");
    }
}

void test_pool() {
    ThreadPool pool(4);
    for (int round = 0; round < 20000; ++round) {
        const int total = static_cast<int>(pick(1, 50));
        std::vector<std::atomic<int>> hits(total);
        pool.parallel_for(total, 1, [&](int b, int e) { for (int i = b; i < e; ++i) hits[i]++; });
        for (auto& h : hits) check(h == 1, "pool", "each index runs once");
    }
    bool caught = false;
    try {
        pool.parallel_for(100, 1, [](int b, int) { if (b == 37) throw std::runtime_error("x"); });
    } catch (const std::runtime_error&) { caught = true; }
    check(caught, "pool", "exceptions reach the caller");
    std::atomic<int> sum{0};
    pool.parallel_for(100, 3, [&](int b, int e) { sum += e - b; });
    check(sum == 100, "pool", "usable after an exception");
}
}  // namespace

int main() {
    std::vector<const Kernels*> all{&scalar_kernels()};
    if (avx2_kernels()) all.push_back(avx2_kernels());
    if (avxvnni_kernels()) all.push_back(avxvnni_kernels());
    for (const Kernels* k : all) {
        test_matvec(*k, false);
        test_matvec(*k, true);
        test_rest(*k);
        std::printf("checked %s\n", k->name);
    }
    test_pool();
    std::printf(failures ? "%d failures\n" : "all kernels agree\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
