// Text to token ids and back, for a model with a reduced vocabulary. Written by tools/specdec/build_drafter.py.
#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace utpu {

inline constexpr int32_t kBeginText = 1, kEndText = 2;
// The model writes "begin" between stories, so either token ends the text.
constexpr bool ends_text(int32_t token) { return token == kBeginText || token == kEndText; }

class Vocabulary {
public:
    explicit Vocabulary(const std::filesystem::path& path);
    // "Begin", then the text. Same rule as llama2.c: start from single characters and keep joining the best-scoring
    // pair. A token the reduced vocabulary dropped is spelled out byte by byte. Throws if the text is not UTF-8.
    std::vector<int32_t> encode(std::string_view text) const;
    // The bytes a token stands for. One character can be split over several tokens.
    std::string_view bytes(int32_t token) const { return output_.at(static_cast<std::size_t>(token)); }
    // A whole text, without the space the tokenizer puts in front.
    std::string decode(std::span<const int32_t> tokens) const;
    int size() const { return static_cast<int>(output_.size()); }

private:
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    std::vector<std::string> pieces_;     // full vocabulary, as spelled in the tokenizer file
    std::vector<float> scores_;
    std::vector<int32_t> reduced_;        // full id to reduced id, -1 if dropped
    std::unordered_map<std::string, int32_t, Hash, std::equal_to<>> lookup_;
    std::vector<std::string> output_;     // reduced vocabulary
};

}  // namespace utpu
