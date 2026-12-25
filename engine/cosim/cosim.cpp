// Runs the RTL decoder and the C++ engine side by side and compares every logit as the hardware emits it.
//   cosim BUNDLE [steps=N] [context=N] [tokens=T] [room=R] [plan=full|reject|mixed] [texts=K] [seed=S] [fill=0|1] [+fault=F] TOKEN [TOKEN...]
//
// First the engine writes the true text, one token per pass: the prompt, then its own greedy choices. Then the hardware is asked for
// the same text the way the PC would (docs/SERIAL_BATCH_PROTOCOL.md), with up to T tokens per pass (the design has room for R):
//   full     every pass is as large as possible and every guess is right
//   reject   every pass is as large as possible and every guess is wrong
//   mixed    random sizes, random wrong guesses. Some passes are sent twice, some are aborted by a reset and sent again, and some
//            get a second start signal while they run, which the decoder must ignore
// fill=1 starts with random values in every memory and register instead of zeros. +fault=F picks a planted fault, if the simulator
// was built with any (tools/engine/check_decode2.py).
// The next pass is built from the hardware's own results, so its text has to come out equal to the engine's.
//
// The reference handles one token per call and drops rejected tokens with truncate(). Whenever it is on the true text its logits must
// equal the first run's, which never saw a rejected token. So a mistake about several tokens cannot be in both sides at once.
//
// The weight stream comes from one of two places, chosen when tools/engine/cosim.py generates the module cosim_top:
//   ideal   this file serves one byte per cycle, not valid during a seek, like FLASH_IDEAL in run_decode_rtl.py
//   ddr     the real flash reader, pad registers and a timed model of the flash chip, all inside cosim_top (COSIM_DDR)
// Built and run by tools/engine/cosim.py. Exit status: 0 all equal, 1 mismatch, 2 error.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "Vcosim_top.h"
#include "engine.hpp"
#include "verilated.h"

namespace {

std::vector<uint8_t> read_image(const char* path, std::size_t bytes) {   // the bundle ends with the flash image
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> image(bytes);
    f.seekg(-static_cast<std::streamoff>(bytes), std::ios::end);
    if (!f.read(reinterpret_cast<char*>(image.data()), static_cast<std::streamsize>(bytes))) throw std::runtime_error("cannot read the image");
    return image;
}

class Hardware {
public:
    Hardware(std::vector<uint8_t> image, int argc, char** argv, bool fill, int seed) : image_(std::move(image)), limit_(20 * image_.size()) {   // a good token needs 1 to 3 cycles per byte
        context_.commandArgs(argc, argv);
        context_.randReset(fill ? 2 : 0);
        context_.randSeed(seed);
        top_ = std::make_unique<Vcosim_top>(&context_);
        top_->start = 0;
        top_->dec_abort = 0;
        top_->rst = 1;
        for (int i = 0; i < 4; ++i) tick();
        top_->rst = 0;
    }
    ~Hardware() { top_->final(); }

    // Runs one pass and returns its cycles, or 0 if it was aborted: after `abort_at` cycles the decoder is reset. The flash reader is
    // not: resetting it can raise chip select in the middle of a byte, which the flash model rejects. The next seek restarts it anyway.
    // A second start arrives after `poke_at` cycles, if that is not 0. on_logit(slot, index, value) and on_result(token, logit) are called in the order the hardware emits them.
    template <class F, class G>
    uint64_t pass(const std::vector<int32_t>& tokens, int count, int position, uint64_t abort_at, uint64_t poke_at, F&& on_logit, G&& on_result) {
        uint64_t packed = 0;
        for (std::size_t i = 0; i < tokens.size() && i < 4; ++i) packed |= static_cast<uint64_t>(static_cast<uint16_t>(tokens[i])) << (16 * i);
        top_->tokens = packed;
        top_->count = static_cast<uint8_t>(count);
        top_->pos = static_cast<std::remove_reference_t<decltype(top_->pos)>>(position);
        top_->start = 1;
        tick();
        top_->start = 0;
        top_->tokens = ~packed;            // the request must have been taken by now
        top_->count = static_cast<uint8_t>(~count & 7);
        top_->pos = static_cast<std::remove_reference_t<decltype(top_->pos)>>(~position & (position | 63));
        for (uint64_t cycles = 1; cycles <= limit_ * static_cast<uint64_t>(std::max(count, 1)); ++cycles) {
            if (cycles == abort_at) {
                top_->dec_abort = 1;
                for (int i = 0; i < 4; ++i) tick();
                top_->dec_abort = 0;
                return 0;
            }
            top_->start = cycles == poke_at;
            tick();
            if (context_.gotFinish()) throw std::runtime_error("the simulation stopped early");
            if (top_->logit_valid) on_logit(static_cast<int>(top_->logit_slot), static_cast<int>(top_->logit_idx), static_cast<int32_t>(top_->logit_val));
            if (top_->res_valid) on_result(static_cast<int>(top_->res_token), static_cast<int32_t>(top_->res_logit));
            if (top_->done) return cycles;
        }
        throw std::runtime_error("the hardware never finished the pass");
    }
    bool scale_error() const { return top_->kv_scale_err; }

private:
    void tick() {
        top_->clk = 0;
        drive();
        settle();
        const bool seek = top_->seek_req, taken = top_->st_valid && top_->st_ready;
        const uint32_t address = top_->seek_addr;
        top_->clk = 1;
        top_->eval();
        if (seek) at_ = address; else if (taken) ++at_;
        drive();
        settle();
    }
    // Half a clock period passes. The flash model changes its pins in the middle of it, as the real chip does.
    void settle() {
#ifdef COSIM_DDR
        const uint64_t end = now_ + 1000;   // 1 ns in steps of 1 ps: the flash model's times are scaled by ten, like FLASH_QSPI
        while (top_->eventsPending() && top_->nextTimeSlot() < end) {
            context_.time(top_->nextTimeSlot());
            top_->eval();
        }
        now_ = end;
        context_.time(now_);
#endif
    }
    void drive() {
        top_->st_data = at_ < image_.size() ? image_[at_] : 0;
        top_->eval();
        top_->st_valid = !top_->seek_req;
        top_->eval();
    }

    uint64_t now_ = 0;
    VerilatedContext context_;
    std::unique_ptr<Vcosim_top> top_;
    std::vector<uint8_t> image_;
    uint64_t limit_;
    std::size_t at_ = 0;
};

struct Text {
    std::vector<int32_t> tokens;                  // the true token at each position, and the one after the last
    std::vector<std::vector<int32_t>> logits;     // after each token
    int prompt = 0;
};

Text write_text(utpu::Engine& engine, const std::vector<int32_t>& prompt, int steps) {
    Text text;
    text.prompt = std::min(static_cast<int>(prompt.size()), steps);
    engine.truncate(0);
    int32_t token = prompt[0];
    for (int p = 0; p < steps; ++p) {
        if (p < text.prompt) token = prompt[static_cast<std::size_t>(p)];
        text.tokens.push_back(token);
        const auto logits = engine.forward({&token, 1});
        text.logits.emplace_back(logits.begin(), logits.end());
        token = engine.argmax();
    }
    text.tokens.push_back(token);
    return text;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) throw std::invalid_argument("usage: cosim BUNDLE [name=value...] TOKEN [TOKEN...]");
    std::map<std::string, std::string> option{{"steps", "1"}, {"context", "64"}, {"tokens", "1"}, {"room", "1"}, {"fill", "0"}, {"plan", "full"}, {"texts", "1"}, {"seed", "1"}};
    std::vector<int32_t> prompt;
    for (int i = 2; i < argc; ++i) {
        const std::string item = argv[i];
        if (item[0] == '+') continue;         // for the simulator itself
        const auto equal = item.find('=');
        if (equal == std::string::npos) prompt.push_back(std::atoi(argv[i]));
        else if (option.count(item.substr(0, equal))) option[item.substr(0, equal)] = item.substr(equal + 1);
        else throw std::invalid_argument("unknown option " + item);
    }
    const auto number = [&](const char* name) { return std::atoi(option[name].c_str()); };
    const int steps = number("steps"), context = number("context"), most = number("tokens"), room_for = number("room"), texts = number("texts");
    const std::string plan = option["plan"];
    const bool mixed = plan == "mixed", reject = plan == "reject";
    if (prompt.empty() || steps < 1 || steps > context || most < 1 || most > room_for || room_for > 4 || (!mixed && !reject && plan != "full")) throw std::invalid_argument("bad option");
    std::mt19937 random(static_cast<unsigned>(number("seed")));
    const auto below = [&](int n) { return static_cast<int>(random() % static_cast<unsigned>(n)); };

    const auto model = std::make_shared<const utpu::Model>(utpu::load_model(argv[1]));
    const int vocab = static_cast<int>(model->p.vocab);
    utpu::Engine writer(model), engine(model);
    Hardware hardware(read_image(argv[1], static_cast<std::size_t>(model->p.image_bytes)), argc, argv, number("fill") != 0, number("seed"));

    long mismatches = 0, passes = 0, compared = 0, rejected = 0, aborted = 0, repeated = 0, refused = 0;
    uint64_t total = 0, longest = 0, usual = 100000;
    const auto report = [&](int position, const std::string& what, long got, long want) {
        if (mismatches++ < 8) std::printf("MISMATCH position=%d %s: hardware %ld, engine %ld\n", position, what.c_str(), got, want);
    };

    // One pass, every output checked against the reference. Returns the hardware's choice after each token.
    const auto run = [&](const Text& text, const std::vector<int32_t>& tokens, int position, uint64_t abort_at, uint64_t& cycles) {
        const int count = static_cast<int>(tokens.size());
        std::vector<std::vector<int32_t>> expected;
        engine.truncate(position);
        bool on_text = true;
        for (int i = 0; i < count; ++i) {
            const auto logits = engine.forward({&tokens[static_cast<std::size_t>(i)], 1});
            expected.emplace_back(logits.begin(), logits.end());
            on_text = on_text && tokens[static_cast<std::size_t>(i)] == text.tokens[static_cast<std::size_t>(position + i)];
            if (on_text && expected.back() != text.logits[static_cast<std::size_t>(position + i)]) throw std::runtime_error("the engine disagrees with itself after a rejected token");
        }
        std::vector<int> emitted(static_cast<std::size_t>(count)), results;
        cycles = hardware.pass(tokens, count, position, abort_at, mixed && below(4) == 0 ? 2 + random() % usual : 0,
            [&](int slot, int index, int32_t value) {
                if (slot >= count) { report(position, "logit for token", slot, count - 1); return; }
                const auto s = static_cast<std::size_t>(slot);
                if (index != emitted[s]) report(position + slot, "logit index", index, emitted[s]);
                else if (index < vocab && value != expected[s][static_cast<std::size_t>(index)]) report(position + slot, "logit " + std::to_string(index), value, expected[s][static_cast<std::size_t>(index)]);
                ++emitted[s];
                ++compared;
            },
            [&](int token, int32_t logit) {
                const auto i = results.size();
                results.push_back(token);
                if (i >= expected.size()) return;
                const auto best = std::max_element(expected[i].begin(), expected[i].end());       // the first of equals, as in the RTL
                if (token != best - expected[i].begin()) report(position + static_cast<int>(i), "next token", token, static_cast<long>(best - expected[i].begin()));
                if (logit != *best) report(position + static_cast<int>(i), "logit of the next token", logit, *best);
            });
        if (cycles == 0) {
            if (!results.empty()) report(position, "results of an aborted pass", static_cast<long>(results.size()), 0);
            return results;
        }
        for (int i = 0; i < count; ++i) if (emitted[static_cast<std::size_t>(i)] != vocab) report(position + i, "logit count", emitted[static_cast<std::size_t>(i)], vocab);
        if (static_cast<int>(results.size()) != count) report(position, "results", static_cast<long>(results.size()), count);
        if (hardware.scale_error()) {
            ++mismatches;
            std::printf("FLAG position=%d: the hardware reports a KV scale that did not fit\n", position);
        }
        ++passes;
        return results;
    };

    // Requests the decoder must turn down: done without any output.
    const auto refuse = [&](int count, int position) {
#ifdef COSIM_PASSES
        long outputs = 0;
        const uint64_t cycles = hardware.pass({1, 1, 1, 1}, count, position, 0, 0, [&](int, int, int32_t) { ++outputs; }, [&](int, int32_t) { ++outputs; });
        if (outputs != 0 || cycles > 10) report(position, "outputs of a request for " + std::to_string(count) + " tokens", outputs, 0);
        ++refused;
#else
        (void)count; (void)position;
#endif
    };
    const auto refuse_all = [&] {
        refuse(0, 0);
        for (int count = room_for + 1; count < 8; ++count) refuse(count, 0);
        for (int count = 2; count <= room_for; ++count) refuse(count, context - count + 1);
    };

    if (mixed) refuse_all();      // the other plans do this last, so that their first pass starts at the same time after reset as in rtl/decode
    for (int t = 0; t < texts && mismatches == 0; ++t) {
        if (t > 0) {                          // a new text over the old one, without a reset
            prompt.resize(static_cast<std::size_t>(1 + below(9)));
            for (std::size_t i = 1; i < prompt.size(); ++i) prompt[i] = 3 + below(vocab - 3);
        }
        const Text text = write_text(writer, prompt, steps);
        int32_t next = prompt[0];
        for (int position = 0; position < steps && mismatches == 0;) {
            if (next != text.tokens[static_cast<std::size_t>(position)]) { report(position, "text", next, text.tokens[static_cast<std::size_t>(position)]); break; }
            const int room = std::min(most, steps - position), count = mixed ? 1 + below(room) : room;
            const int given = position < text.prompt ? std::min(count, text.prompt - position) : 1;
            std::vector<int32_t> tokens{next};
            for (int i = 1; i < count; ++i) {
                const int32_t right = text.tokens[static_cast<std::size_t>(position + i)];
                const bool wrong = i >= given && (reject || (mixed && below(3) == 0));
                tokens.push_back(wrong ? (right + 1 + below(vocab - 1)) % vocab : right);
            }
            uint64_t cycles = 0;
            if (mixed && below(8) == 0) {     // the watchdog fires in the middle of the pass, and the PC sends the frame again
                run(text, tokens, position, 2 + random() % usual, cycles);
                if (cycles == 0) ++aborted;
            }
            const auto results = run(text, tokens, position, 0, cycles);
            if (static_cast<int>(results.size()) != count) break;
            total += cycles;
            longest = usual = std::max(longest, cycles);
            if (mixed && below(8) == 0) {     // the reply got lost, and the PC sends the frame again
                uint64_t again = 0;
                run(text, tokens, position, 0, again);
                if (again != cycles) std::printf("NOTE position=%d: the repeated pass took %llu cycles instead of %llu\n", position, static_cast<unsigned long long>(again), static_cast<unsigned long long>(cycles));
                ++repeated;
            }
            if (mixed && below(16) == 0) refuse_all();
            int accepted = 0;
            while (given + accepted < count && tokens[static_cast<std::size_t>(given + accepted)] == results[static_cast<std::size_t>(given - 1 + accepted)]) ++accepted;
            std::printf("PASS position=%d count=%d given=%d accepted=%d cycles=%llu\n", position, count, given, accepted, static_cast<unsigned long long>(cycles));
            std::fflush(stdout);
            rejected += count - given - accepted;
            position += given + accepted;
            next = position < text.prompt ? text.tokens[static_cast<std::size_t>(position)] : results[static_cast<std::size_t>(given - 1 + accepted)];
        }
    }
    if (!mixed && mismatches == 0) refuse_all();
    std::printf("SUMMARY passes=%ld logits=%ld mismatches=%ld rejected=%ld aborted=%ld repeated=%ld refused=%ld cycles=%llu longest=%llu\n", passes, compared, mismatches,
                rejected, aborted, repeated, refused, static_cast<unsigned long long>(total), static_cast<unsigned long long>(longest));
    return mismatches ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "cosim: %s\n", e.what());
    return 2;
}
