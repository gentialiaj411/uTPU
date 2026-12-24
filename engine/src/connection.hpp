// A byte pipe to the board, with its own clock. The real serial port and the simulated board both implement it, so the
// code above cannot tell them apart. The clock belongs here because the simulated board does not run in real time: a
// six-second timeout then takes no time to test.
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace utpu {

using Time = std::chrono::nanoseconds;   // since some fixed start

// The connection itself broke: no such port, or the cable was pulled out.
struct ConnectionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Connection {
public:
    virtual ~Connection() = default;
    virtual void write(std::span<const uint8_t> bytes) = 0;
    // Waits for at least one byte, then returns what is there. Returns 0 only when `timeout` has passed.
    virtual std::size_t read(std::span<uint8_t> into, Time timeout) = 0;
    virtual void discard_input() = 0;
    virtual Time now() = 0;
    virtual void sleep(Time duration) = 0;
};

// Passes everything on and adds up the real time spent inside. What is left of a pass is the PC's own work.
class MeteredConnection final : public Connection {
public:
    explicit MeteredConnection(Connection& inner) : inner_(inner) {}
    void write(std::span<const uint8_t> bytes) override { Timer t(spent_); inner_.write(bytes); }
    std::size_t read(std::span<uint8_t> into, Time timeout) override { Timer t(spent_); return inner_.read(into, timeout); }
    void discard_input() override { Timer t(spent_); inner_.discard_input(); }
    Time now() override { Timer t(spent_); return inner_.now(); }
    void sleep(Time duration) override { Timer t(spent_); inner_.sleep(duration); }
    Time spent() const { return spent_; }

private:
    struct Timer {
        explicit Timer(Time& total) : total_(total) {}
        ~Timer() { total_ += std::chrono::duration_cast<Time>(std::chrono::steady_clock::now() - begin_); }
        Time& total_;
        std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
    };
    Connection& inner_;
    Time spent_{0};
};

}  // namespace utpu
