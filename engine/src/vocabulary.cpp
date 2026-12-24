#include "vocabulary.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace utpu {
namespace {

constexpr char kMagic[8] = {'U', 'T', 'P', 'U', 'V', 'O', 'C', '1'};
constexpr int32_t kFirstByte = 3;         // full ids 3 to 258 are the 256 single bytes

template <class T> T get(std::istream& in) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof v);
    if (!in) throw std::runtime_error("vocabulary file is truncated");
    return v;
}

std::string get_string(std::istream& in) {
    std::string s(get<uint16_t>(in), '\0');
    if (!in.read(s.data(), static_cast<std::streamsize>(s.size()))) throw std::runtime_error("vocabulary file is truncated");
    return s;
}

// Length of the UTF-8 character at the front of `s`, or 0 if it is not one.
std::size_t character(std::string_view s) {
    const auto at = [&](std::size_t i) { return static_cast<uint8_t>(s[i]); };
    const uint8_t b = at(0);
    const std::size_t n = b < 0x80 ? 1 : b >= 0xC2 && b < 0xE0 ? 2 : b >= 0xE0 && b < 0xF0 ? 3 : b >= 0xF0 && b < 0xF5 ? 4 : 0;
    if (n == 0 || s.size() < n) return 0;
    for (std::size_t i = 1; i < n; ++i)
        if ((at(i) & 0xC0) != 0x80) return 0;
    // overlong forms, surrogates, and code points above 10FFFF
    if ((b == 0xE0 && at(1) < 0xA0) || (b == 0xED && at(1) > 0x9F) || (b == 0xF0 && at(1) < 0x90) || (b == 0xF4 && at(1) > 0x8F)) return 0;
    return n;
}

}  // namespace

Vocabulary::Vocabulary(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    char magic[8];
    if (!in.read(magic, sizeof magic) || std::memcmp(magic, kMagic, sizeof kMagic) != 0) throw std::runtime_error("not a vocabulary file: " + path.string());
    const auto full = get<uint32_t>(in), reduced = get<uint32_t>(in);
    if (full < 259 || full > 65536 || reduced < 3 || reduced > full) throw std::runtime_error("bad vocabulary sizes");
    for (uint32_t i = 0; i < full; ++i) {
        scores_.push_back(get<float>(in));
        reduced_.push_back(get<int32_t>(in));
        pieces_.push_back(get_string(in));
        lookup_.insert_or_assign(pieces_.back(), static_cast<int32_t>(i));
        const bool needed = i >= kFirstByte && i < kFirstByte + 256;   // every dropped token is spelled with these
        if (reduced_.back() >= static_cast<int32_t>(reduced) || (needed && reduced_.back() < 0)) throw std::runtime_error("bad vocabulary mapping");
    }
    for (uint32_t i = 0; i < reduced; ++i) output_.push_back(get_string(in));
    if (!lookup_.contains(" ")) throw std::runtime_error("vocabulary has no space");
}

std::vector<int32_t> Vocabulary::encode(std::string_view text) const {
    std::vector<int32_t> ids;
    if (!text.empty()) ids.push_back(lookup_.find(" ")->second);
    while (!text.empty()) {
        const std::size_t n = character(text);
        if (!n) throw std::invalid_argument("the prompt is not valid UTF-8");
        if (const auto it = lookup_.find(text.substr(0, n)); it != lookup_.end()) ids.push_back(it->second);
        else for (char c : text.substr(0, n)) ids.push_back(static_cast<uint8_t>(c) + kFirstByte);
        text.remove_prefix(n);
    }
    // Quadratic, which is fine for a prompt: the board's context is 128 tokens.
    for (;;) {
        float best_score = -std::numeric_limits<float>::infinity();
        std::size_t best_at = 0;
        int32_t best = -1;
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto it = lookup_.find(pieces_[ids[i]] + pieces_[ids[i + 1]]);
            if (it != lookup_.end() && scores_[it->second] > best_score) {
                best_score = scores_[it->second];
                best = it->second;
                best_at = i;
            }
        }
        if (best < 0) break;
        ids[best_at] = best;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
    }
    std::vector<int32_t> out{kBeginText};
    for (int32_t id : ids) {
        if (reduced_[id] >= 0) out.push_back(reduced_[id]);
        else for (char c : pieces_[id]) out.push_back(reduced_[static_cast<uint8_t>(c) + kFirstByte]);
    }
    return out;
}

std::string Vocabulary::decode(std::span<const int32_t> tokens) const {
    std::string out;
    for (int32_t t : tokens) out += bytes(t);
    if (out.starts_with(' ')) out.erase(0, 1);
    return out;
}

}  // namespace utpu
