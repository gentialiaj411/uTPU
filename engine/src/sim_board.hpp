// A board made of software. SimBoard is the board's end of docs/SERIAL_BATCH_PROTOCOL.md, driven byte by byte with
// explicit times. SimulatedLink connects it to a BoardClient over a line that can damage messages. Time is simulated, so
// thousands of six-second timeouts run in moments, and the same seed always gives the same run.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "connection.hpp"
#include "engine.hpp"
#include "protocol.hpp"

namespace utpu {

// What the hardware computes: the model's choice after each token. Position p may be written again, and everything after
// the last token then holds leftovers, as in the board's memory.
class BoardModel {
public:
    virtual ~BoardModel() = default;
    virtual void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) = 0;
    virtual int vocab() const = 0;
    virtual int context() const = 0;
};

class EngineModel final : public BoardModel {
public:
    explicit EngineModel(Engine& engine) : engine_(engine) {}
    void run(int position, std::span<const int32_t> tokens, std::span<int32_t> best, std::span<int32_t> logit) override;
    int vocab() const override { return static_cast<int>(engine_.model().p.vocab); }
    int context() const override { return static_cast<int>(engine_.model().p.max_seq); }

private:
    Engine& engine_;
};

// Estimated clock cycles for a pass: today's design with several tokens per tile, 8,192-token vocabulary, 50 MHz.
// A fit to tools/specdec/cost.py, good to about 2%. It is not a measurement.
uint32_t estimated_cycles(int position, int count);

struct BoardRules {
    int max_count = 4;
    uint32_t (*cycles)(int position, int count) = estimated_cycles;
    // Answer like a build that only knows T frames.
    bool old_build = false;
    // Format 1: any M frame may continue any text, also after X or T. Only tests use it, to show what the text number is for.
    bool ignore_text = false;
    // The behaviour the first version of the document asked for. Only tests use it, to show why the rules changed.
    bool first_draft = false;
};

class SimBoard {
public:
    struct Message { Time start; std::vector<uint8_t> bytes; };

    SimBoard(BoardModel& model, BoardRules rules = {}) : model_(model), rules_(rules) {}
    void receive(Time at, uint8_t byte);        // the byte's stop bit ends at `at`. Times must not go backwards
    void advance(Time to);                      // lets timers up to `to` run out
    std::optional<Time> next_timer() const;
    std::vector<Message> take_messages() { return std::exchange(sent_, {}); }

    void reset();                               // the reset button: forgets the text
    void stall_next_pass() { stall_ = true; }   // the next pass hits the board's own time limit
    void spoil_next_scale() { spoil_ = true; }  // the next pass stores a KV scale that does not fit
    uint64_t passes() const { return passes_; }

private:
    enum class State { kIdle, kFrame, kQuiet };
    void command(Time at, uint8_t byte);
    void run_frame(Time at);
    void step_frame(Time at);
    void compute(int position, std::span<const int32_t> tokens);
    void refuse_when_quiet(uint8_t code) { state_ = State::kQuiet; code_ = code; }
    void refuse(Time at, uint8_t code) { send(at, {protocol::kError, code, static_cast<uint8_t>(next_)}); }
    void send(Time at, std::vector<uint8_t> bytes);

    BoardModel& model_;
    BoardRules rules_;
    State state_ = State::kIdle;
    std::vector<uint8_t> frame_;
    Time last_byte_{0}, busy_until_{0};
    uint8_t code_ = 0;                          // kQuiet: the error to report afterwards, 0 for none
    int next_ = 0;                              // next expected position
    bool text_open_ = false;                    // an M frame has started a text
    uint8_t text_ = 0;                          // its number
    bool stall_ = false, spoil_ = false;
    bool scale_error_ = false;                  // a KV entry of this text is damaged. Only a new text clears it
    uint64_t passes_ = 0;
    int32_t best_[protocol::kMaxCount] = {}, logit_[protocol::kMaxCount] = {};
    std::vector<Message> sent_;
};

// Chance of each kind of damage, per message and direction. At most one kind hits a message.
struct Faults {
    double flipped_bits = 0;                    // one to three bits
    double burst = 0;                           // two to six neighbouring bytes replaced
    double cut_off = 0;                         // the end is missing
    double lost_byte = 0, extra_byte = 0;
    double missing = 0;
    double duplicated = 0;                      // the copy arrives 0 to 12 s later
    double late = 0;                            // 0 to 12 s
    double board_reset = 0, pass_stalls = 0;    // per frame the PC sends
    static Faults all(double each) { return {each, each, each, each, each, each, each, each, each, each}; }
};

class SimulatedLink final : public Connection {
public:
    SimulatedLink(SimBoard& board, Faults faults = {}, uint64_t seed = 1) : board_(board), faults_(faults), rng_(seed) {}
    void write(std::span<const uint8_t> bytes) override;
    std::size_t read(std::span<uint8_t> into, Time timeout) override;
    void discard_input() override;
    Time now() override { return now_; }
    void sleep(Time duration) override;

    void set_faults(Faults faults) { faults_ = faults; }
    void inject(std::span<const uint8_t> bytes, Time delay) { put(to_pc_, now_ + delay, bytes); }   // bytes for the PC out of nowhere
    void resend(std::span<const uint8_t> bytes, Time delay) { put(to_board_, now_ + delay, bytes); }
    uint64_t faults_injected() const { return injected_; }

    static constexpr Time kByte{86806};         // ten bit times at 115,200 baud

private:
    using Line = std::multimap<Time, uint8_t>;  // arrival time of each byte
    static void put(Line& line, Time start, std::span<const uint8_t> bytes);
    void carry(Line& line, Time start, std::vector<uint8_t> bytes);
    void run_board(Time until);                 // everything that happens at the board's end by then
    bool chance(double p) { return p > 0 && std::uniform_real_distribution<>(0, 1)(rng_) < p; }
    int pick(int low, int high) { return std::uniform_int_distribution<>(low, high)(rng_); }

    SimBoard& board_;
    Faults faults_;
    std::mt19937_64 rng_;
    Time now_{0};
    Line to_board_, to_pc_;
    uint64_t injected_ = 0;
};

}  // namespace utpu
