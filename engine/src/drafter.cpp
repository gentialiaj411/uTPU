#include "drafter.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace utpu {
namespace {

static_assert(std::endian::native == std::endian::little, "the table file is read as it is in memory");

constexpr char kMagic[8] = {'U', 'T', 'P', 'U', 'N', 'G', 'R', '1'};

// Field order is the file format. Keep it in step with tools/specdec/build_drafter.py.
struct Header {
    char magic[8];
    uint64_t check[2];              // over everything after this field, as 64-bit words
    uint32_t vocab, order;
    uint32_t entries[4];            // per context length
    double chance[16], min_chance[16];
};

// Two running sums, as in Fletcher's checksum. Swapped words change the second one. Overflow wraps.
std::array<uint64_t, 2> checksum(std::span<const uint8_t> bytes) {
    uint64_t a = 0, b = 0;
    for (std::size_t i = 0; i + 8 <= bytes.size(); i += 8) {
        uint64_t word;
        std::memcpy(&word, bytes.data() + i, 8);
        a += word;
        b += a;
    }
    return {a, b};
}

}  // namespace

NgramDrafter::NgramDrafter(const std::filesystem::path& path) {
    const auto require = [&](bool ok, const char* what) {
        if (!ok) throw std::runtime_error("guess table " + path.string() + ": " + what);
    };
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(file), "cannot open");
    std::vector<uint8_t> bytes(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    require(static_cast<bool>(file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))), "cannot read");

    Header h;
    require(bytes.size() >= sizeof h && bytes.size() % 8 == 0, "wrong size");
    std::memcpy(&h, bytes.data(), sizeof h);
    require(std::memcmp(h.magic, kMagic, sizeof kMagic) == 0, "not a guess table");
    constexpr std::size_t covered = offsetof(Header, vocab);
    const auto sums = checksum(std::span(bytes).subspan(covered));
    require(sums[0] == h.check[0] && sums[1] == h.check[1], "damaged (checksum)");
    require(h.vocab >= 1 && h.vocab <= 1u << kTokenBits && h.order >= 2 && h.order <= kMaxOrder, "unsupported vocabulary or order");

    vocab_ = static_cast<int>(h.vocab);
    longest_ = static_cast<int>(h.order) - 1;
    std::copy(std::begin(h.chance), std::end(h.chance), chance_.begin());
    std::copy(std::begin(h.min_chance), std::end(h.min_chance), min_chance_.begin());
    std::size_t at = sizeof h;
    const std::size_t index_bytes = (vocab_ + 2) / 2 * 8;   // vocab + 1 offsets, padded to 8 bytes
    for (int n = 0; n < longest_; ++n) {
        Level& level = levels_[n];
        require(bytes.size() - at >= index_bytes && (bytes.size() - at - index_bytes) / 8 >= h.entries[n], "wrong size");
        level.index.resize(vocab_ + 1);
        std::memcpy(level.index.data(), bytes.data() + at, level.index.size() * 4);
        at += index_bytes;
        level.entries.resize(h.entries[n]);
        if (h.entries[n]) std::memcpy(level.entries.data(), bytes.data() + at, level.entries.size() * 8);
        at += level.entries.size() * 8;
        for (uint64_t e : level.entries) require((e >> kClassBits & ((1u << kTokenBits) - 1)) < h.vocab, "token outside the vocabulary");
        require(level.index.front() == 0 && level.index.back() == h.entries[n] && std::ranges::is_sorted(level.index), "bad index");
    }
    require(at == bytes.size(), "wrong size");
}

std::size_t NgramDrafter::entries() const {
    std::size_t n = 0;
    for (const Level& l : levels_) n += l.entries.size();
    return n;
}

double NgramDrafter::min_chance(int tokens_per_pass) const {
    return min_chance_[std::clamp<int>(tokens_per_pass, 0, static_cast<int>(min_chance_.size()) - 1)];
}

const uint64_t* NgramDrafter::find(const Level& level, uint64_t older, int32_t newest) const {
    constexpr int payload = kTokenBits + kClassBits;
    const uint64_t* begin = level.entries.data() + level.index[newest];
    const uint64_t* end = level.entries.data() + level.index[newest + 1];
    const uint64_t* hit = std::lower_bound(begin, end, older << payload);
    return hit != end && *hit >> payload == older ? hit : nullptr;
}

int NgramDrafter::propose(std::span<const int32_t> text, std::span<Guess> out) const {
    // The last tokens, newest in the low bits. Each guess is pushed in like any other token.
    constexpr uint64_t token_mask = (uint64_t{1} << kTokenBits) - 1;
    uint64_t recent = 0;
    int known = static_cast<int>(std::min<std::size_t>(text.size(), longest_));
    for (int32_t t : text.last(known)) {
        if (t < 0 || t >= vocab_) throw std::invalid_argument("token outside the guess table's vocabulary");
        recent = recent << kTokenBits | static_cast<uint64_t>(t);
    }
    int made = 0;
    while (made < static_cast<int>(out.size())) {
        const uint64_t* hit = nullptr;
        for (int n = known; n > 0 && !hit; --n) {
            const uint64_t older = recent >> kTokenBits & ((uint64_t{1} << kTokenBits * (n - 1)) - 1);
            hit = find(levels_[n - 1], older, static_cast<int32_t>(recent & token_mask));
        }
        if (!hit) break;
        const uint64_t token = *hit >> kClassBits & token_mask;
        out[made++] = {static_cast<int32_t>(token), chance_[*hit & ((1u << kClassBits) - 1)]};
        recent = recent << kTokenBits | token;
        known = std::min(known + 1, longest_);
    }
    return made;
}

}  // namespace utpu
