// Fork-join pool for regions that last microseconds. Workers spin briefly between regions, then sleep.
//
// The caller waits only for workers that joined a region, not for every worker. If the OS has not scheduled one, the
// others finish without it. Waiting for all of them made 8 threads 50x slower than 4 on a laptop saving power.
#pragma once
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace utpu {

class ThreadPool {
public:
    explicit ThreadPool(int threads);   // total, including the caller
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls f(begin, end) until [0, total) is covered. Chunks are claimed dynamically because laptop CPUs mix fast and
    // slow cores. The first exception thrown by any chunk is rethrown here once every thread has stopped.
    template <class F>
    void parallel_for(int total, int grain, F&& f) {
        if (total <= 0) return;
        if (workers_.empty() || total <= grain) { f(0, total); return; }
        run(total, grain, [](void* ctx, int b, int e) { (*static_cast<std::remove_reference_t<F>*>(ctx))(b, e); }, &f);
    }

private:
    using Body = void (*)(void*, int, int);
    void run(int total, int grain, Body body, void* ctx);
    void work();
    void loop();

    std::vector<std::thread> workers_;
    // Written only while no region is open and no worker is inside one, published by the store to state_.
    Body body_ = nullptr;
    void* ctx_ = nullptr;
    int total_ = 0, grain_ = 1;
    std::exception_ptr error_;
    alignas(64) std::atomic<int> next_{0};
    // Region number in the high 32 bits, then kOpen, then how many workers are inside. A worker joins by adding one with
    // a compare-exchange that fails once the region has closed, so it can never touch a finished job.
    static constexpr uint64_t kOpen = uint64_t{1} << 31;
    alignas(64) std::atomic<uint64_t> state_{0};
    alignas(64) std::atomic<uint32_t> region_{0};   // same number again, 32 bits wide, to sleep on
    alignas(64) std::atomic<bool> failed_{false};
    std::atomic<bool> stop_{false};
};

}  // namespace utpu
