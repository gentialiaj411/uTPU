//   vec_alu_test SEED BATCHES      random and extreme inputs for all four operations, both sides
//   vec_alu_test cycles            latency and shortest interval of each operation
#include "common.hpp"

namespace {
enum { kRope, kSwiglu, kAdd, kMulShift };
struct Element { int32_t a, b; uint32_t m; int sh; };
struct Batch {
    int op;
    uint32_t silu_mult, swiglu_mult;
    int silu_shift, swiglu_shift, rope_base, rope_half;
    bool start;                    // pulse op_start first
    int pace;                      // 0: wait for each result, as top_decode does. 1: as fast as in_ready allows. 2: with random gaps
    bool noise;                    // offer rubbish while in_ready is low
    std::vector<Element> e;
    int reset_after;
};

struct Side {
    Vpair& top;
    int i;
    uint64_t cycles = 0;
    std::size_t results = 0;
    std::vector<int64_t> got;
    std::vector<uint64_t> when;
    void tick() {
        top.clk[i] = 0; top.eval(); top.clk[i] = 1; top.eval(); ++cycles;
        if (top.out_valid[i]) { ++results; got.push_back(top.out0[i]); got.push_back(top.out1[i]); when.push_back(cycles); }
    }
    void reset(int n = 1) { top.rst[i] = 1; top.in_valid[i] = 0; for (int k = 0; k < n; ++k) tick(); top.rst[i] = 0; }
    void offer(const Element& e) { top.a[i] = e.a; top.b[i] = e.b; top.m[i] = e.m; top.sh[i] = e.sh; }
    void run(const Batch& b, Rng noise) {
        got.clear(); when.clear(); results = 0;
        top.silu_mult[i] = b.silu_mult; top.silu_shift[i] = b.silu_shift; top.swiglu_mult[i] = b.swiglu_mult; top.swiglu_shift[i] = b.swiglu_shift;
        top.rope_base[i] = b.rope_base; top.rope_half[i] = b.rope_half; top.op[i] = b.op;
        if (b.start) { top.op_start[i] = 1; tick(); top.op_start[i] = 0; }
        std::size_t sent = 0;
        const uint64_t began = cycles;
        while (results < b.e.size()) {
            top.eval();
            const bool ready = top.in_ready[i];
            bool go = sent < b.e.size() && ready;
            if (b.pace == 0) go = go && results == sent;
            if (b.pace == 2) go = go && chance(noise, 40);
            top.in_valid[i] = go;
            if (go) offer(b.e[sent++]);
            else if (b.noise) { top.in_valid[i] = !ready; offer({nasty(noise), nasty(noise), static_cast<uint32_t>(noise()), 1}); }
            tick();
            if (b.reset_after && cycles - began == static_cast<uint64_t>(b.reset_after)) { reset(); got.clear(); break; }
            if (cycles - began > 200'000) { got.push_back(-1); break; }
        }
        top.in_valid[i] = 0;
    }
};

Batch make(Rng& rng, int depth, bool first) {
    Batch b{};
    b.op = first ? kRope : chance(rng, 50) ? kSwiglu : static_cast<int>(below(rng, 4));
    b.rope_half = depth == 3072 ? 24 : 4;
    b.rope_base = b.rope_half * static_cast<int>(below(rng, static_cast<uint64_t>(depth / b.rope_half)));
    b.start = first || chance(rng, 80);
    b.pace = static_cast<int>(below(rng, 3));
    b.noise = chance(rng, 50);
    const int style = static_cast<int>(below(rng, 5)), width = 1 + static_cast<int>(below(rng, 30));
    b.silu_mult = 884304146; b.silu_shift = 37; b.swiglu_mult = 742221392; b.swiglu_shift = 43;
    if (style == 0) { b.silu_mult = 1u << 30; b.silu_shift = 31; b.swiglu_mult = 1u << 16; b.swiglu_shift = 17; }   // exact ties
    if (style == 1) {
        const int shifts[] = {0, 1, 15, 16, 17, 63, 64, 65, 79, 80, 81, 127};
        b.silu_mult = static_cast<uint32_t>(rng()); b.swiglu_mult = static_cast<uint32_t>(rng());
        b.silu_shift = shifts[below(rng, 12)]; b.swiglu_shift = shifts[below(rng, 12)];
    }
    for (int n = 1 + static_cast<int>(below(rng, 40)); n > 0; --n) {
        Element e{};
        e.a = style == 2 ? nasty(rng) : style == 0 ? sized(rng, 11) : sized(rng, width);
        e.b = style == 2 ? nasty(rng) : sized(rng, style == 3 ? 17 : width);
        e.m = chance(rng, 50) ? static_cast<uint32_t>(rng()) : static_cast<uint32_t>(nasty(rng));
        const int shifts[] = {0, 1, 63, 64, 65, 127};
        e.sh = chance(rng, 80) ? 20 + static_cast<int>(below(rng, 25)) : shifts[below(rng, 6)];
        b.e.push_back(e);
    }
    return b;
}
}  // namespace

int main(int argc, char** argv) {
    auto top = std::make_unique<Vpair>();
    top->eval();
    Side side[2] = {{*top, 0}, {*top, 1}};
    for (auto& s : side) s.reset(4);
    const int depth = static_cast<int>(top->p_depth);
    Rng rng(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1);
    if (argc > 1 && std::string(argv[1]) == "cycles") {
        const char* names[] = {"rope", "swiglu", "add", "mulshift"};
        for (int op = 0; op < 4; ++op) {
            Batch b = make(rng, depth, true);
            b.op = op; b.pace = 1; b.noise = false; b.silu_shift = 37; b.swiglu_shift = 43;
            b.e.assign(16, {1000, 2000, 1u << 30, 30});
            uint64_t first[2], gap[2];
            for (auto& s : side) {
                b.start = false;
                const uint64_t began = s.cycles;
                s.run(b, Rng(1));
                first[s.i] = s.when[0] - began; gap[s.i] = s.when[8] - s.when[7];
            }
            std::printf("CYCLES op=%s original_latency=%llu original_interval=%llu fast_latency=%llu fast_interval=%llu\n", names[op],
                        static_cast<unsigned long long>(first[0]), static_cast<unsigned long long>(gap[0]), static_cast<unsigned long long>(first[1]),
                        static_cast<unsigned long long>(gap[1]));
        }
        return 0;
    }
    const int batches = argc > 2 ? std::atoi(argv[2]) : 500;
    std::vector<std::vector<int64_t>> results[2];
    bool after_cut = true;
    for (int n = 0; n < batches; ++n) {
        Batch b = make(rng, depth, after_cut);     // out1 keeps its last RoPE value, so a RoPE batch comes first
        const bool cut = !after_cut && chance(rng, 8);
        const int when = 1 + static_cast<int>(below(rng, 60));
        const uint64_t noise = rng();
        for (auto& s : side) {
            b.reset_after = cut ? when : 0;
            s.run(b, Rng(noise));
            results[s.i].push_back(cut ? std::vector<int64_t>{} : s.got);
        }
        if (cut) for (auto& s : side) s.reset(1);
        after_cut = cut;
    }
    const long bad = compare("vec_alu", results[0], results[1]);
    top->final();
    return bad ? 1 : 0;
}
