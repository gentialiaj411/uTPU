#include "serial_port.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace utpu {
namespace {

using std::chrono::ceil;
using std::chrono::milliseconds;
using std::chrono::steady_clock;

constexpr milliseconds kWriteTimeout{1000};   // a frame is about 1 ms long, so this only runs out when the port is stuck

// Real time, shared by both systems.
class RealTimeConnection : public Connection {
public:
    Time now() override { return std::chrono::duration_cast<Time>(steady_clock::now().time_since_epoch()); }
    void sleep(Time duration) override { std::this_thread::sleep_for(duration); }
};

#ifdef _WIN32

[[noreturn]] void fail(const std::string& what) {
    throw ConnectionError(what + " (Windows error " + std::to_string(GetLastError()) + ")");
}

class SerialPort final : public RealTimeConnection {
public:
    SerialPort(const std::string& name, int baud) : name_(name) {
        // The \\.\ prefix is required from COM10 up and harmless below.
        const std::string path = name.starts_with("\\\\") ? name : "\\\\.\\" + name;
        handle_ = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) fail("cannot open serial port " + name);
        try {
            DCB dcb{};
            dcb.DCBlength = sizeof dcb;
            if (!GetCommState(handle_, &dcb)) fail(name + " is not a serial port");
            dcb.BaudRate = static_cast<DWORD>(baud);
            dcb.ByteSize = 8;
            dcb.Parity = NOPARITY;
            dcb.StopBits = ONESTOPBIT;
            dcb.fBinary = TRUE;
            dcb.fParity = dcb.fNull = dcb.fErrorChar = dcb.fAbortOnError = FALSE;
            dcb.fOutxCtsFlow = dcb.fOutxDsrFlow = dcb.fDsrSensitivity = dcb.fOutX = dcb.fInX = FALSE;
            dcb.fDtrControl = DTR_CONTROL_ENABLE;
            dcb.fRtsControl = RTS_CONTROL_ENABLE;
            if (!SetCommState(handle_, &dcb)) fail("cannot set " + name + " to " + std::to_string(baud) + " baud");
            set_read_timeout(1);
            discard_input();
        } catch (...) {
            CloseHandle(handle_);
            throw;
        }
    }
    ~SerialPort() override { CloseHandle(handle_); }
    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    void write(std::span<const uint8_t> bytes) override {
        DWORD done = 0;
        if (!WriteFile(handle_, bytes.data(), static_cast<DWORD>(bytes.size()), &done, nullptr)) fail("cannot write to " + name_);
        if (done != bytes.size()) throw ConnectionError(name_ + " did not accept a frame within 1 s");
    }

    std::size_t read(std::span<uint8_t> into, Time timeout) override {
        const Time deadline = now() + timeout;
        for (;;) {
            const auto left = ceil<milliseconds>(deadline - now()).count();
            set_read_timeout(static_cast<DWORD>(std::clamp<int64_t>(left, 1, 60000)));
            DWORD got = 0;
            if (!ReadFile(handle_, into.data(), static_cast<DWORD>(into.size()), &got, nullptr)) fail("cannot read from " + name_);
            if (got || now() >= deadline) return got;
        }
    }

    void discard_input() override {
        if (!PurgeComm(handle_, PURGE_RXCLEAR)) fail("cannot clear " + name_);
    }

private:
    // These three values together mean: return at once with whatever has arrived, or wait up to `ms` for the first byte.
    void set_read_timeout(DWORD ms) {
        if (ms == read_timeout_) return;
        COMMTIMEOUTS t{};
        t.ReadIntervalTimeout = MAXDWORD;
        t.ReadTotalTimeoutMultiplier = MAXDWORD;
        t.ReadTotalTimeoutConstant = ms;
        t.WriteTotalTimeoutConstant = static_cast<DWORD>(kWriteTimeout.count());
        if (!SetCommTimeouts(handle_, &t)) fail("cannot set timeouts on " + name_);
        read_timeout_ = ms;
    }

    std::string name_;
    HANDLE handle_ = INVALID_HANDLE_VALUE;
    DWORD read_timeout_ = 0;
};

#else

[[noreturn]] void fail(const std::string& what) { throw ConnectionError(what + ": " + std::strerror(errno)); }

speed_t speed_code(int baud) {
    switch (baud) {
        case 9600: return B9600;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
        default: throw ConnectionError("unsupported baud rate " + std::to_string(baud));
    }
}

class SerialPort final : public RealTimeConnection {
public:
    SerialPort(const std::string& name, int baud) : name_(name) {
        const speed_t speed = speed_code(baud);
        fd_ = ::open(name.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) fail("cannot open serial port " + name);
        try {
            termios t{};
            if (tcgetattr(fd_, &t)) fail(name + " is not a serial port");
            if (ioctl(fd_, TIOCEXCL)) fail("cannot lock " + name);        // a second program would steal replies
            // Raw bytes, 8N1: no echo, no line editing, no newline translation, no flow control.
            t.c_iflag = 0;
            t.c_oflag = 0;
            t.c_lflag = 0;
            t.c_cflag = CS8 | CREAD | CLOCAL;
            t.c_cc[VMIN] = 0;
            t.c_cc[VTIME] = 0;
            cfsetispeed(&t, speed);
            cfsetospeed(&t, speed);
            if (tcsetattr(fd_, TCSANOW, &t)) fail("cannot set " + name + " to " + std::to_string(baud) + " baud");
            discard_input();
        } catch (...) {
            ::close(fd_);
            throw;
        }
    }
    ~SerialPort() override { ::close(fd_); }
    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    void write(std::span<const uint8_t> bytes) override {
        const Time deadline = now() + kWriteTimeout;
        while (!bytes.empty()) {
            const ssize_t n = ::write(fd_, bytes.data(), bytes.size());
            if (n > 0) { bytes = bytes.subspan(static_cast<std::size_t>(n)); continue; }
            if (n < 0 && errno != EAGAIN && errno != EINTR) fail("cannot write to " + name_);
            if (now() >= deadline) throw ConnectionError(name_ + " did not accept a frame within 1 s");
            wait(POLLOUT, deadline);
        }
    }

    std::size_t read(std::span<uint8_t> into, Time timeout) override {
        const Time deadline = now() + timeout;
        for (;;) {
            const bool ready = wait(POLLIN, deadline);
            const ssize_t n = ::read(fd_, into.data(), into.size());
            if (n > 0) return static_cast<std::size_t>(n);
            if (n < 0 && errno != EAGAIN && errno != EINTR) fail("cannot read from " + name_);
            if (n == 0 && ready) throw ConnectionError(name_ + " was disconnected");   // readable, but nothing to read
            if (now() >= deadline) return 0;
        }
    }

    void discard_input() override {
        if (tcflush(fd_, TCIFLUSH)) fail("cannot clear " + name_);
    }

private:
    bool wait(short event, Time deadline) {
        const auto left = ceil<milliseconds>(deadline - now()).count();
        pollfd p{fd_, event, 0};
        const int r = ::poll(&p, 1, static_cast<int>(std::clamp<int64_t>(left, 0, 60000)));
        if (r < 0 && errno != EINTR) fail("cannot wait for " + name_);
        return r > 0;
    }

    std::string name_;
    int fd_ = -1;
};

#endif

}  // namespace

std::unique_ptr<Connection> open_serial_port(const std::string& name, int baud) { return std::make_unique<SerialPort>(name, baud); }

}  // namespace utpu
