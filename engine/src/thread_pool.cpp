#include "thread_pool.hpp"

#include <algorithm>
#include <exception>
#include <utility>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace utpu {
namespace {
constexpr int kSpins = 20000;   // tens of microseconds, longer than the serial gap between two regions
inline void relax() {
#if defined(__x86_64__)
    _mm_pause();
#endif
}
}  // namespace

ThreadPool::ThreadPool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { loop(); });
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_relaxed);
    region_.fetch_add(1, std::memory_order_release);
    region_.notify_all();
    for (auto& w : workers_) w.join();
}

void ThreadPool::work() {
    try {
        for (;;) {
            const int begin = next_.fetch_add(grain_, std::memory_order_relaxed);
            if (begin >= total_) return;
            body_(ctx_, begin, std::min(begin + grain_, total_));
        }
    } catch (...) {
        if (!failed_.exchange(true)) error_ = std::current_exception();
        next_.store(total_, std::memory_order_relaxed);   // stop handing out chunks
    }
}

void ThreadPool::run(int total, int grain, Body body, void* ctx) {
    body_ = body;
    ctx_ = ctx;
    total_ = total;
    grain_ = grain;
    next_.store(0, std::memory_order_relaxed);
    const uint32_t region = region_.load(std::memory_order_relaxed) + 1;
    state_.store(uint64_t{region} << 32 | kOpen, std::memory_order_release);
    region_.store(region, std::memory_order_release);
    region_.notify_all();
    work();
    // Every chunk is claimed. Close the region, then wait for the workers still finishing theirs.
    uint64_t state = state_.fetch_and(~kOpen, std::memory_order_acq_rel) & ~kOpen;
    for (int spins = 0; static_cast<uint32_t>(state) != 0; ++spins, state = state_.load(std::memory_order_acquire)) {
        if (spins < kSpins) relax(); else std::this_thread::yield();
    }
    if (failed_.load(std::memory_order_relaxed)) {
        failed_.store(false, std::memory_order_relaxed);
        std::rethrow_exception(std::exchange(error_, nullptr));
    }
}

void ThreadPool::loop() {
    uint32_t seen = 0;
    for (;;) {
        for (int spins = 0; region_.load(std::memory_order_acquire) == seen && spins < kSpins; ++spins) relax();
        region_.wait(seen, std::memory_order_acquire);
        seen = region_.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_relaxed)) return;
        uint64_t state = state_.load(std::memory_order_relaxed);
        while ((state & kOpen) && !state_.compare_exchange_weak(state, state + 1, std::memory_order_acquire, std::memory_order_relaxed)) {}
        if (!(state & kOpen)) continue;   // too late for this one
        seen = static_cast<uint32_t>(state >> 32);
        work();
        state_.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace utpu
