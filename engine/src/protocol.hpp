// Constants of docs/SERIAL_BATCH_PROTOCOL.md, and its CRC. The PC side (board_client.cpp) and the simulated board
// (sim_board.cpp) build and read frames separately, so a mistake in one is not hidden by the same mistake in the other.
// tests/host_test.cpp checks both against the examples in the document.
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

#include "connection.hpp"

namespace utpu::protocol {

inline constexpr uint8_t kRun = 0x4D, kRunReply = 0x6D;         // M, m
inline constexpr uint8_t kInfo = 0x49, kInfoReply = 0x69;       // I, i
inline constexpr uint8_t kVersion = 0x56, kVersionReply = 0x76; // V, v
inline constexpr uint8_t kNewText = 0x58, kNewTextReply = 0x78; // X, x
inline constexpr uint8_t kStep = 0x54, kStepReply = 0x52;       // T, R: one token, no error check
inline constexpr uint8_t kSpi = 0x53;                           // S
inline constexpr uint8_t kError = 0x45;                         // E

inline constexpr uint8_t kFormat = 2, kBatchBuild = 3;          // in the I and V replies
inline constexpr int kMaxCount = 15;                            // `count` has four bits
inline constexpr std::size_t kRunHeader = 5, kCrcBytes = 2, kRunReplyBytes = 15, kInfoReplyBytes = 9, kStepReplyBytes = 11, kErrorBytes = 3;

enum Error : uint8_t { kBadToken = 1, kPastContext = 2, kPositionSkipped = 3, kPassTooLong = 4, kSpiTooLong = 5, kBadCount = 6, kBadCrc = 7, kTextOpen = 8, kOtherText = 9, kScaleTooLarge = 10 };

inline constexpr Time kReplyTimeout = std::chrono::seconds(6);            // the PC gives up on a reply
inline constexpr Time kRestOfReply = std::chrono::milliseconds(250);      // from a reply's first byte to its last
inline constexpr Time kRetryDelay = std::chrono::milliseconds(400);       // longer than the board keeps half a frame
inline constexpr Time kBoardFrameTimeout = std::chrono::milliseconds(340);
inline constexpr Time kBoardQuiet = std::chrono::milliseconds(10);
inline constexpr Time kBoardPassLimit = std::chrono::milliseconds(5400);

// CRC-16: polynomial 1021, starting value FFFF, no reflection, no final XOR.
constexpr uint16_t crc16(std::span<const uint8_t> bytes) {
    unsigned crc = 0xFFFF;
    for (uint8_t b : bytes) {
        crc ^= static_cast<unsigned>(b) << 8;
        for (int i = 0; i < 8; ++i) crc = (crc & 0x8000 ? crc << 1 ^ 0x1021 : crc << 1) & 0xFFFF;
    }
    return static_cast<uint16_t>(crc);
}

}  // namespace utpu::protocol
