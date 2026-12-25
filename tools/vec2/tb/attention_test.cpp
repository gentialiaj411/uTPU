//   attention_test SEED OPERATIONS      random and extreme heads, both sides
//   attention_test cycles               start to done for every position
#include "common.hpp"

namespace {
struct Write { int layer, pos, head; bool v; uint32_t scale; std::vector<int8_t> codes; };
struct Head {
    std::vector<Write> before;         // KV entries written since the last head
    std::vector<Write> during;         // entries of another layer, written while this head runs
    int layer, pos, head, gap;         // gap: idle cycles before the start. 0 starts in the cycle that shows `done`
    std::vector<int8_t> q;
    uint32_t q_scale, mult;
    int shift;
    bool clear = false;                // a new text starts with this head: err_clear in the cycle of the start
    bool kv4, disturb;                 // disturb: change the inputs and pulse start while busy
    int reset_after;                   // cycles until a reset cuts this head short, 0 for none
};

struct Side {
    Vpair& top;
    int i;
    uint64_t cycles = 0;
    std::vector<int64_t> got;
    bool finished = false, flag = false;
    void tick() {
        top.clk[i] = 0; top.eval(); top.clk[i] = 1; top.eval(); ++cycles;
        if (top.out_valid[i]) got.push_back(top.out[i]);
        flag = top.kv_scale_err[i];
        if (top.done[i]) { finished = true; got.push_back((1ll << 40) + (top.busy[i] ? 1 : 0) + (top.out_valid[i] ? 2 : 0)); }
    }
    template <class T> static void put(T& port, const std::vector<int8_t>& codes) {
        for (int w = 0; w < 12; ++w) port[w] = 0;
        for (std::size_t j = 0; j < codes.size(); ++j) port[j / 4] |= static_cast<uint32_t>(static_cast<uint8_t>(codes[j])) << (8 * (j % 4));
    }
    void reset(int n = 1) { top.rst[i] = 1; for (int k = 0; k < n; ++k) tick(); top.rst[i] = 0; }
    void present(const Write& w) {
        top.kv_we[i] = 1; top.kv_is_v[i] = w.v; top.kv_layer[i] = w.layer; top.kv_pos[i] = w.pos; top.kv_head[i] = w.head;
        top.kv_scale[i] = w.scale; put(top.kv_codes[i], w.codes);
    }
    // Returns start-to-done cycles.
    uint64_t run(const Head& h, Rng noise) {
        finished = false;
        top.kv4[i] = h.kv4; top.score_mult[i] = h.mult; top.score_shift[i] = h.shift;
        for (std::size_t k = 0; k < h.before.size(); ++k) {          // the last write shares its cycle with nothing, the start follows
            present(h.before[k]); tick();
        }
        top.kv_we[i] = 0;
        for (int k = 0; k < h.gap; ++k) tick();
        got.clear();
        got.push_back((1ll << 41) + flag);
        top.err_clear[i] = h.clear;
        top.start[i] = 1; top.layer[i] = h.layer; top.pos[i] = h.pos; top.head[i] = h.head; top.q_scale[i] = h.q_scale; put(top.q_codes[i], h.q);
        const uint64_t began = cycles;
        tick();
        top.start[i] = 0; top.err_clear[i] = 0;
        got.push_back((1ll << 41) + flag);
        std::size_t w = 0;
        while (!finished) {
            if (h.reset_after && cycles - began == static_cast<uint64_t>(h.reset_after)) {
                while (w < h.during.size()) { present(h.during[w++]); tick(); }     // both sides must have stored the same entries
                top.kv_we[i] = 0;
                reset(); got.clear(); break;
            }
            if (h.disturb) {
                top.start[i] = chance(noise, 20) && cycles - began < 40; // far from done, where a start would be accepted
                top.layer[i] = 0; top.pos[i] = static_cast<uint8_t>(noise() % top.p_seq); top.q_scale[i] = static_cast<uint32_t>(noise());
                for (int k = 0; k < 12; ++k) top.q_codes[i][k] = static_cast<uint32_t>(noise());
            }
            top.kv_we[i] = 0;
            if (w < h.during.size()) present(h.during[w++]);
            tick();
            if (cycles - began > 2'000'000) { got.push_back(-1); break; }
        }
        top.start[i] = 0; top.kv_we[i] = 0;
        return cycles - began;
    }
};

struct Maker {
    Rng rng;
    int layers, seq, heads, hs, cb;
    int style = 0;
    std::vector<int8_t> codes(int low, int high) {
        std::vector<int8_t> c(static_cast<std::size_t>(hs));
        const int kind = static_cast<int>(below(rng, 8));
        const int8_t one = static_cast<int8_t>(low + static_cast<int>(below(rng, static_cast<uint64_t>(high - low + 1))));
        for (auto& x : c) {
            if (kind == 0) x = static_cast<int8_t>(high);
            else if (kind == 1) x = static_cast<int8_t>(low);
            else if (kind == 2) x = 0;
            else if (kind == 3) x = one;
            else if (kind == 4) x = static_cast<int8_t>(chance(rng, 50) ? high : low);
            else x = static_cast<int8_t>(low + static_cast<int>(below(rng, static_cast<uint64_t>(high - low + 1))));
        }
        if (kind == 2 && chance(rng, 70)) c[below(rng, c.size())] = one;
        return c;
    }
    uint32_t scale() {
        switch (style) {
            case 0: return 1 + bits(rng, 18);                                  // what real activations give
            case 1: return 1u << below(rng, 32);
            case 2: return chance(rng, 30) ? 0 : static_cast<uint32_t>(nasty(rng));
            case 3: return 100000;                                             // equal scales give equal scores
            case 4: return static_cast<uint32_t>((1ull << 27) + bits(rng, 26)); // rounds up to 128: the clamp
            default: return 1 + bits(rng, 1 + static_cast<int>(below(rng, 30)));
        }
    }
    Write write(int layer, int pos, int head, bool v) {
        const int limit = 1 << (cb - 1);
        const uint32_t s = scale();
        const int low = chance(rng, 20) ? -limit : -(limit - 1);
        return {layer, pos, head, v, s, codes(low, limit - 1)};
    }
    Head head(bool first) {
        Head h{};
        style = static_cast<int>(below(rng, 7));
        h.layer = static_cast<int>(below(rng, static_cast<uint64_t>(layers)));
        h.head = static_cast<int>(below(rng, static_cast<uint64_t>(heads)));
        const int edges[] = {0, 1, 14, 15, 16, 17, 31, 32, seq - 2, seq - 1};
        h.pos = chance(rng, 60) ? edges[below(rng, 10)] : static_cast<int>(below(rng, static_cast<uint64_t>(seq)));
        // Rewrite either everything this head reads or a few entries, so stale and fresh entries mix.
        const bool all = chance(rng, 50);
        for (int p = 0; p <= h.pos; ++p)
            if (all || chance(rng, 5)) for (bool v : {false, true}) h.before.push_back(write(h.layer, p, h.head, v));
        if (first) h.before.clear();
        for (int n = static_cast<int>(below(rng, 20)); n > 0; --n) {
            const int other = (h.layer + 1 + static_cast<int>(below(rng, static_cast<uint64_t>(layers - 1)))) % layers;
            const int p = static_cast<int>(below(rng, static_cast<uint64_t>(seq))), k = static_cast<int>(below(rng, static_cast<uint64_t>(heads)));
            h.during.push_back(write(other, p, k, chance(rng, 50)));
        }
        h.gap = chance(rng, 60) ? 0 : static_cast<int>(below(rng, 12));
        h.q = codes(-128, 127);
        h.q_scale = style <= 1 ? 1 + bits(rng, 18) : scale();
        h.mult = chance(rng, 70) ? 801779553u : static_cast<uint32_t>(rng());
        const int shifts[] = {0, 15, 16, 17, 24, 40, 46, 79, 80, 81, 127};
        h.shift = chance(rng, 70) ? 50 : shifts[below(rng, 11)];
        if (h.shift == 50 && hs == 8) h.shift = 46;
        h.kv4 = cb == 4 ? chance(rng, 90) : chance(rng, 40);
        h.disturb = chance(rng, 50);
        h.clear = chance(rng, 30);
        return h;
    }
};
}  // namespace

int main(int argc, char** argv) {
    auto top = std::make_unique<Vpair>();
    top->eval();
    Side side[2] = {{*top, 0}, {*top, 1}};
    Maker make{Rng(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1), static_cast<int>(top->p_layers), static_cast<int>(top->p_seq),
               static_cast<int>(top->p_heads), static_cast<int>(top->p_hs), static_cast<int>(top->p_cb)};
    const int limit = 1 << (make.cb - 1);

    // Fill both caches once, so that no head reads an entry nobody wrote.
    make.style = 0;
    std::vector<Write> fill;
    for (int l = 0; l < make.layers; ++l) for (int p = 0; p < make.seq; ++p) for (int h = 0; h < make.heads; ++h) for (bool v : {false, true})
        fill.push_back({l, p, h, v, 1 + bits(make.rng, 18), make.codes(-(limit - 1), limit - 1)});
    for (auto& s : side) {
        s.reset(12);
        for (const auto& w : fill) { s.present(w); s.tick(); }
        top->kv_we[s.i] = 0;
    }

    if (argc > 1 && std::string(argv[1]) == "cycles") {
        Head h{};
        h.q.assign(static_cast<std::size_t>(make.hs), 5); h.q_scale = 1000; h.mult = 801779553u; h.shift = 50; h.kv4 = make.cb == 4;
        for (int p = 0; p < make.seq; ++p) {
            h.pos = p;
            uint64_t took[2];
            for (auto& s : side) took[s.i] = s.run(h, Rng(1));
            std::printf("CYCLES position=%d original=%llu fast=%llu\n", p, static_cast<unsigned long long>(took[0]), static_cast<unsigned long long>(took[1]));
        }
        return 0;
    }

    const int operations = argc > 2 ? std::atoi(argv[2]) : 200;
    std::vector<std::vector<int64_t>> results[2];
    bool after_cut = false;
    for (int n = 0; n < operations; ++n) {
        Head h = make.head(n == 0);
        if (after_cut) { h.before.clear(); h.gap = 0; }        // start while cut-off work could still be in the pipelines
        // The two sides are at different points when a reset comes, so what it cuts off is dropped. The next head follows at once.
        const bool cut = !after_cut && chance(make.rng, 15);
        const uint64_t noise = make.rng();
        const int when = 1 + static_cast<int>(below(make.rng, static_cast<uint64_t>(60 + 30 * h.pos)));
        for (auto& s : side) {
            h.reset_after = cut ? when : 0;
            s.run(h, Rng(noise));
            results[s.i].push_back(cut ? std::vector<int64_t>{} : s.got);
        }
        after_cut = cut;
    }
    const long bad = compare("attention", results[0], results[1]);
    top->final();
    return bad ? 1 : 0;
}
