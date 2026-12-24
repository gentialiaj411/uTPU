// The board's USB serial port on Windows ("COM5") and Linux ("/dev/ttyUSB1"): 8 data bits, no parity, no flow control.
#pragma once
#include <memory>
#include <string>

#include "connection.hpp"

namespace utpu {

std::unique_ptr<Connection> open_serial_port(const std::string& name, int baud = 115200);

}  // namespace utpu
