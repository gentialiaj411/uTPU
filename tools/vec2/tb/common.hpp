// Shared by the three unit tests. Side 0 is the original unit, side 1 the fast one. Both get the same list of operations,
// each at its own speed, and must return the same results in the same order.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "Vpair.h"
#include "verilated.h"

using Rng = std::mt19937_64;
inline uint64_t below(Rng& r, uint64_t n) { return r() % n; }
inline bool chance(Rng& r, int percent) { return below(r, 100) < static_cast<uint64_t>(percent); }
inline uint32_t bits(Rng& r, int n) { return n >= 32 ? static_cast<uint32_t>(r()) : static_cast<uint32_t>(r() & ((1ull << n) - 1)); }

// 32-bit values that are likely to find mistakes: the ends of the range, small numbers, powers of two and their neighbours
inline int32_t nasty(Rng& r) {
    switch (below(r, 6)) {
        case 0: return INT32_MIN + static_cast<int32_t>(below(r, 2));
        case 1: return INT32_MAX - static_cast<int32_t>(below(r, 2));
        case 2: return static_cast<int32_t>(below(r, 5)) - 2;
        case 3: { const int64_t v = (1ll << below(r, 32)) + static_cast<int64_t>(below(r, 3)) - 1; return static_cast<int32_t>(chance(r, 50) ? v : -v); }
        default: return static_cast<int32_t>(r());
    }
}
inline int32_t sized(Rng& r, int width) {       // signed value of about `width` bits
    const int64_t half = 1ll << width;
    return static_cast<int32_t>(static_cast<int64_t>(below(r, static_cast<uint64_t>(2 * half))) - half);
}

inline long compare(const char* what, const std::vector<std::vector<int64_t>>& original, const std::vector<std::vector<int64_t>>& fast) {
    long bad = 0, values = 0;
    if (original.size() != fast.size()) { std::printf("MISMATCH %s: %zu operations against %zu\n", what, original.size(), fast.size()); ++bad; }
    for (std::size_t i = 0; i < std::min(original.size(), fast.size()); ++i) {
        values += static_cast<long>(original[i].size());
        if (original[i] == fast[i]) continue;
        if (bad++ < 5) {
            std::size_t k = 0;
            while (k < original[i].size() && k < fast[i].size() && original[i][k] == fast[i][k]) ++k;
            std::printf("MISMATCH %s operation %zu, value %zu of %zu/%zu: original %lld, fast %lld\n", what, i, k, original[i].size(), fast[i].size(),
                        k < original[i].size() ? static_cast<long long>(original[i][k]) : 0, k < fast[i].size() ? static_cast<long long>(fast[i][k]) : 0);
        }
    }
    std::printf("SUMMARY operations=%zu values=%ld mismatches=%ld\n", original.size(), values, bad);
    return bad;
}
