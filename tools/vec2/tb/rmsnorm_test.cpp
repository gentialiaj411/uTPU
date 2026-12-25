//   rmsnorm_test SEED VECTORS      random and extreme vectors, both sides
//   rmsnorm_test cycles            last input to done, for a full vector fed one element per cycle
#include "common.hpp"

namespace {
struct Vector {
    std::vector<int32_t> x;
    std::vector<uint16_t> gamma;
    uint64_t recip;
    int gfb, shift;
    uint32_t mult;
    int64_t eps;
    int stall;                 // chance in percent that an input cycle stays empty
    bool keep;                 // reuse the previous vector's weights and offer other ones
    bool noise;                // offer inputs while the unit is not ready. They must be ignored
    int reset_after;           // cycles after the last input until a reset, 0 for none
    bool reset_in_capture;
};

struct Side {
    Vpair& top;
    int i;
    uint64_t cycles = 0;
    std::vector<int64_t> got;
    bool finished = false;
    void tick() {
        top.clk[i] = 0; top.eval(); top.clk[i] = 1; top.eval(); ++cycles;
        if (top.out_valid[i]) got.push_back(top.out[i]);
        if (top.done[i]) { finished = true; got.push_back((1ll << 40) + (top.in_ready[i] ? 1 : 0)); }
    }
    void reset(int n = 1) { top.rst[i] = 1; top.in_valid[i] = 0; for (int k = 0; k < n; ++k) tick(); top.rst[i] = 0; }
    uint64_t run(const Vector& v, Rng noise) {      // starts in the cycle that shows `done` of the previous vector
        finished = false;
        got.clear();
        top.recip_d[i] = v.recip; top.gfb[i] = v.gfb; top.gamma_keep[i] = v.keep; top.shift[i] = v.shift; top.mult[i] = v.mult; top.eps[i] = v.eps;
        if (!top.in_ready[i]) got.push_back(-2);
        for (std::size_t k = 0; k < v.x.size(); ++k) {
            while (v.stall && chance(noise, v.stall)) { top.in_valid[i] = 0; top.x_in[i] = nasty(noise); top.in_last[i] = 1; tick(); }
            top.in_valid[i] = 1; top.x_in[i] = v.x[k]; top.gamma_in[i] = v.gamma[k]; top.in_last[i] = k + 1 == v.x.size();
            tick();
            if (v.reset_in_capture && k == v.x.size() / 2) { reset(); got.clear(); return 0; }
        }
        top.in_valid[i] = 0;
        const uint64_t began = cycles;
        while (!finished) {
            if (v.reset_after && cycles - began == static_cast<uint64_t>(v.reset_after)) { reset(); got.clear(); break; }
            if (v.noise) { top.in_valid[i] = !top.in_ready[i]; top.x_in[i] = nasty(noise); top.in_last[i] = chance(noise, 50); }
            tick();
            if (cycles - began > 200'000) { got.push_back(-1); break; }
        }
        top.in_valid[i] = 0;
        return cycles - began;
    }
};

Vector make(Rng& rng, int max_d) {
    Vector v{};
    const int lengths[] = {1, 2, 3, 63, 64, max_d, max_d, max_d};
    const int d = std::min(max_d, chance(rng, 80) ? lengths[below(rng, 8)] : 1 + static_cast<int>(below(rng, static_cast<uint64_t>(max_d))));
    const int style = static_cast<int>(below(rng, 7)), width = 1 + static_cast<int>(below(rng, 30));
    const int32_t one = nasty(rng);
    for (int k = 0; k < d; ++k) {
        v.x.push_back(style == 0 ? nasty(rng) : style == 1 ? 0 : style == 2 ? one : style == 3 ? sized(rng, 17) : sized(rng, width));
        v.gamma.push_back(static_cast<uint16_t>(chance(rng, 10) ? 0xffff : rng()));
    }
    v.recip = chance(rng, 90) ? ((1ull << 32) + static_cast<uint64_t>(d) / 2) / static_cast<uint64_t>(d) : rng() & 0x1ffffffffull;
    v.gfb = chance(rng, 70) ? 12 : static_cast<int>(below(rng, 32));
    v.mult = chance(rng, 60) ? 828896808u : static_cast<uint32_t>(rng());
    const int shifts[] = {0, 1, 63, 64, 65, 127};
    v.shift = chance(rng, 75) ? 34 : shifts[below(rng, 6)];
    v.eps = chance(rng, 70) ? 1034 : static_cast<int64_t>(rng()) >> below(rng, 64);
    if (style == 5) {          // mean + eps = 2^32 makes the reciprocal a power of two, so products land on rounding ties
        long double sum = 0;
        for (auto x : v.x) sum += static_cast<long double>(x) * x;
        v.eps = (1ll << 32) - static_cast<int64_t>(sum / d + 0.5L);
    }
    v.stall = chance(rng, 50) ? static_cast<int>(below(rng, 80)) : 0;
    v.noise = chance(rng, 50);
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    auto top = std::make_unique<Vpair>();
    top->eval();
    Side side[2] = {{*top, 0}, {*top, 1}};
    for (auto& s : side) s.reset(8);
    const int max_d = static_cast<int>(top->p_max_d);
    if (argc > 1 && std::string(argv[1]) == "cycles") {
        Vector v{};
        v.x.assign(static_cast<std::size_t>(max_d), 1000); v.gamma.assign(v.x.size(), 4096);
        v.recip = (1ull << 32) / static_cast<uint64_t>(max_d); v.gfb = 12; v.mult = 828896808u; v.shift = 34; v.eps = 1034;
        uint64_t took[2];
        for (auto& s : side) took[s.i] = s.run(v, Rng(1));
        std::printf("CYCLES elements=%d original=%llu fast=%llu\n", max_d, static_cast<unsigned long long>(took[0]), static_cast<unsigned long long>(took[1]));
        return 0;
    }
    Rng rng(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1);
    const int vectors = argc > 2 ? std::atoi(argv[2]) : 200;
    std::vector<std::vector<int64_t>> results[2];
    std::size_t held = 0;          // weights the units hold for certain
    for (int n = 0; n < vectors; ++n) {
        Vector v = make(rng, max_d);
        v.keep = v.x.size() <= held && chance(rng, 50);
        const bool cut = chance(rng, 8);
        const int when = 1 + static_cast<int>(below(rng, 160 + 3 * static_cast<uint64_t>(max_d)));
        v.reset_in_capture = cut && chance(rng, 40);
        const uint64_t noise = rng();
        for (auto& s : side) {
            v.reset_after = cut ? when : 0;
            s.run(v, Rng(noise));
            results[s.i].push_back(cut ? std::vector<int64_t>{} : s.got);
        }
        if (cut) for (auto& s : side) s.reset(1);
        if (!v.keep) held = v.reset_in_capture ? 0 : v.x.size();
    }
    const long bad = compare("rmsnorm", results[0], results[1]);
    top->final();
    return bad ? 1 : 0;
}
