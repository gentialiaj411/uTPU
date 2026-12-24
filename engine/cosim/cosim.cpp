// Runs rtl/decode/top_decode.sv and the C++ engine side by side and compares every logit as the hardware emits it.
//   cosim BUNDLE STEPS TOKEN [TOKEN...]     prompt tokens first, then the engine's own greedy choice
// The weight stream is ideal: one byte per cycle, not valid during a seek, like FLASH_IDEAL in run_decode_rtl.py.
// Built and run by tools/engine/cosim.py. Exit status: 0 all equal, 1 mismatch, 2 error.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "Vtop_decode.h"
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
    explicit Hardware(std::vector<uint8_t> image) : image_(std::move(image)) {
        top_->rst = 1;
        top_->start = 0;
        for (int i = 0; i < 4; ++i) tick();
        top_->rst = 0;
    }
    ~Hardware() { top_->final(); }

    // Runs one token. on_logit(index, value) is called for each logit in the order the hardware emits them.
    template <class F>
    uint64_t step(int token, int position, F&& on_logit) {
        top_->token = static_cast<uint16_t>(token);
        top_->pos = static_cast<std::remove_reference_t<decltype(top_->pos)>>(position);
        top_->start = 1;
        tick();
        top_->start = 0;
        for (uint64_t cycles = 1; cycles <= 200'000'000; ++cycles) {
            top_->eval();
            const bool valid = top_->logit_valid;
            const int index = top_->logit_idx;
            const auto value = static_cast<int32_t>(top_->logit_val);
            tick();
            if (valid) on_logit(index, value);
            if (top_->done) return cycles;
        }
        throw std::runtime_error("the hardware never finished the token");
    }
    int token_out() const { return top_->token_out; }

private:
    void tick() {
        top_->clk = 0;
        drive();
        const bool seek = top_->seek_req, taken = top_->st_valid && top_->st_ready;
        const uint32_t address = top_->seek_addr;
        top_->clk = 1;
        top_->eval();
        if (seek) at_ = address; else if (taken) ++at_;
        drive();
    }
    void drive() {
        top_->st_data = at_ < image_.size() ? image_[at_] : 0;
        top_->eval();
        top_->st_valid = !top_->seek_req;
        top_->eval();
    }

    std::unique_ptr<Vtop_decode> top_ = std::make_unique<Vtop_decode>();
    std::vector<uint8_t> image_;
    std::size_t at_ = 0;
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 4) throw std::invalid_argument("usage: cosim BUNDLE STEPS TOKEN [TOKEN...]");
    const auto model = std::make_shared<const utpu::Model>(utpu::load_model(argv[1]));
    const int steps = std::atoi(argv[2]), vocab = static_cast<int>(model->p.vocab);
    utpu::Engine engine(model);
    Hardware hardware(read_image(argv[1], static_cast<std::size_t>(model->p.image_bytes)));

    long mismatches = 0;
    uint64_t total = 0, longest = 0;
    int32_t token = 0;
    for (int position = 0; position < steps; ++position) {
        if (position + 3 < argc) token = std::atoi(argv[position + 3]);
        const auto expected = engine.forward({&token, 1});
        int emitted = 0;
        const auto report = [&](const char* what, long got, long want) {
            if (mismatches++ < 8) std::printf("MISMATCH position=%d %s: hardware %ld, engine %ld\n", position, what, got, want);
        };
        const uint64_t cycles = hardware.step(token, position, [&](int index, int32_t value) {
            if (index != emitted) report("logit index", index, emitted);
            else if (index < vocab && value != expected[static_cast<std::size_t>(index)]) report(("logit " + std::to_string(index)).c_str(), value, expected[static_cast<std::size_t>(index)]);
            ++emitted;
        });
        if (emitted != vocab) report("logit count", emitted, vocab);
        if (hardware.token_out() != engine.argmax()) report("next token", hardware.token_out(), engine.argmax());
        total += cycles;
        longest = std::max(longest, cycles);
        std::printf("STEP position=%d token=%d next=%d cycles=%llu\n", position, token, engine.argmax(), static_cast<unsigned long long>(cycles));
        std::fflush(stdout);
        if (mismatches) break;   // the two have diverged, so later differences say nothing new
        token = engine.argmax();
    }
    std::printf("SUMMARY steps=%d mismatches=%ld cycles=%llu longest=%llu\n", steps, mismatches, static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(longest));
    return mismatches ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "cosim: %s\n", e.what());
    return 2;
}
