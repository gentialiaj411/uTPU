// Guesses the next tokens from the text so far. A wrong guess costs a little time and never changes the text.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace utpu {

struct Guess {
    int32_t token;
    double chance;   // measured chance of being right, given that the guesses before it are right
};

class Drafter {
public:
    virtual ~Drafter() = default;
    // Fills `out` from the front and returns how many guesses it made.
    virtual int propose(std::span<const int32_t> text, std::span<Guess> out) const = 0;
};

// For the last one to four tokens: the token that most often came next in 20 MB of stories. The longest match wins.
//
// The rules are those of NgramTable and Calibrated in tools/specdec/drafters.py. tools/specdec/build_drafter.py writes the
// file and drops entries that can never change an answer. The file is the in-memory layout: loading is one read and one
// checksum. An entry is 64 bits, so a probe touches one cache line:
//     older context tokens (13 bits each, oldest highest) | next token (13) | chance class (4)
// The newest context token is not stored. It selects the range of entries to search, through `index`.
class NgramDrafter final : public Drafter {
public:
    static constexpr int kTokenBits = 13, kClassBits = 4, kMaxOrder = 5;

    explicit NgramDrafter(const std::filesystem::path& path);
    int propose(std::span<const int32_t> text, std::span<Guess> out) const override;

    int vocab() const { return vocab_; }
    std::size_t entries() const;
    // The study's limit for this many tokens per pass: stop guessing when the chance of getting that far is lower.
    double min_chance(int tokens_per_pass) const;

private:
    struct Level {                      // contexts of one length
        std::vector<uint32_t> index;    // entries whose newest context token is t: [index[t], index[t + 1])
        std::vector<uint64_t> entries;  // sorted within each range
    };
    const uint64_t* find(const Level& level, uint64_t older, int32_t newest) const;

    int vocab_ = 0, longest_ = 0;
    std::array<double, 1 << kClassBits> chance_{};
    std::array<double, 16> min_chance_{};
    std::array<Level, kMaxOrder - 1> levels_;
};

}  // namespace utpu
