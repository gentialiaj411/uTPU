// The real serial port code. On Linux a pseudo-terminal takes the place of the cable, with the simulated board at the
// other end in real time. Windows has no built-in equivalent, so there only the errors are tested.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "serial_port.hpp"

#ifndef _WIN32
#include <atomic>
#include <poll.h>
#include <pty.h>
#include <thread>
#include <unistd.h>

#include "board_client.hpp"
#include "sim_board.hpp"
#include "speculative.hpp"
#include "toy.hpp"
#endif

using namespace utpu;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

#ifndef _WIN32
using namespace std::chrono_literals;

// Moves bytes between the terminal's far end and the simulated board. Loses the first byte of every `lose`-th read.
void serve(int fd, SimBoard& board, int lose, const std::atomic<bool>& stop) {
    const auto begin = std::chrono::steady_clock::now();
    const auto now = [&] { return std::chrono::duration_cast<Time>(std::chrono::steady_clock::now() - begin); };
    std::vector<SimBoard::Message> waiting;
    int reads = 0;
    while (!stop) {
        pollfd p{fd, POLLIN, 0};
        if (::poll(&p, 1, 1) > 0 && (p.revents & POLLIN)) {
            uint8_t bytes[64];
            const ssize_t n = ::read(fd, bytes, sizeof bytes);
            const Time at = now();
            for (ssize_t i = lose && ++reads % lose == 0 ? 1 : 0; i < n; ++i) board.receive(at, bytes[i]);
        }
        board.advance(now());
        for (auto& m : board.take_messages()) waiting.push_back(std::move(m));
        // A real line takes 87 us per byte, and the board listens again only after the last one.
        while (!waiting.empty() && waiting.front().start + static_cast<int64_t>(waiting.front().bytes.size()) * SimulatedLink::kByte < now()) {
            const auto& b = waiting.front().bytes;
            if (::write(fd, b.data(), b.size()) != static_cast<ssize_t>(b.size())) check(false, "write to the terminal");
            waiting.erase(waiting.begin());
        }
    }
}

void test_terminal() {
    for (const int lose : {0, 7}) {
        int far = -1, near = -1;
        char name[128];
        if (openpty(&far, &near, name, nullptr, nullptr)) { check(false, "openpty"); return; }
        toy::Model model(8192, 128);
        BoardRules rules;
        rules.cycles = [](int, int) { return 50'000u; };       // 1 ms
        SimBoard board(model, rules);
        std::atomic<bool> stop{false};
        std::thread server(serve, far, std::ref(board), lose, std::cref(stop));
        try {
            const auto port = open_serial_port(name);
            MeteredConnection metered(*port);
            ClientOptions options;
            options.reply_timeout = 200ms;                     // the real 6 s would only make the test slow
            BoardClient client(metered, options);
            client.connect(8192);
            const toy::Drafter drafter(8192);
            const std::vector<int32_t> prompt{1, 10, 13, 17, 19, 4, 3 + 0x11, 3 + 0x13};   // includes bytes a terminal would treat specially
            const Generated g = generate(client, metered, &drafter, prompt, {});
            check(g.text == toy::greedy(prompt, 8192, 128), "text over a terminal");
            check(client.stats().retries > 0 || !lose, "lost bytes cause retries");
            std::string second;
            try { open_serial_port(name); } catch (const ConnectionError& e) { second = e.what(); }
            // Root may open a locked port, and CI containers often run as root.
            check(!second.empty() || geteuid() == 0, "the port is locked against a second program");
        } catch (const std::exception& e) { check(false, std::string("terminal: ") + e.what()); }
        stop = true;
        server.join();
        ::close(near);
        ::close(far);
    }
}
#endif
}  // namespace

int main() {
#ifdef _WIN32
    const char* missing = "COM250";
    const char* other = "NUL";
#else
    const char* missing = "/dev/does-not-exist";
    const char* other = "/dev/null";
    test_terminal();
#endif
    for (const char* name : {missing, other}) {
        std::string error;
        try { open_serial_port(name); } catch (const ConnectionError& e) { error = e.what(); }
        check(error.find(name) != std::string::npos, std::string("opening ") + name + " is refused: " + error);
        std::printf("%s\n", error.c_str());
    }
    std::printf(failures ? "%d failures\n" : "serial port tests pass\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
