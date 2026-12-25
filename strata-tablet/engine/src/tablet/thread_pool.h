// thread_pool.h - parallel loops for a tablet chip whose cores have different speeds.
//
// Work is handed out in small chunks, so fast cores simply take more of them.  A loop never waits for a worker that has not
// started on it: if Android gives a core to somebody else for a moment, the others finish the loop without it.  Workers spin for a
// few ten microseconds between loops (a token is hundreds of short loops) and then sleep.
// MIT License - part of the Strata tablet port.
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace ink2::tab {

class ThreadPool {
public:
    // n = threads that compute, the calling thread included
    explicit ThreadPool(int n);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const noexcept { return size_; }
    // uses only the first n threads from now on (call it between loops)
    void set_active(int n) noexcept;
    int active() const noexcept { return limit_; }

    // calls fn(begin, end, worker) for chunks of [0, n); worker is in [0, size())
    template <class F>
    void run(int n, int grain, F&& fn) {
        using Fn = std::remove_reference_t<F>;
        if (n <= 0) return;
        if (n <= grain || limit_ == 1) {
            fn(0, n, 0);
            return;
        }
        dispatch(n, grain, [](void* c, int b, int e, int w) { (*static_cast<Fn*>(c))(b, e, w); }, const_cast<void*>(static_cast<const void*>(&fn)));
    }

private:
    using Thunk = void (*)(void*, int, int, int);
    void dispatch(int n, int grain, Thunk fn, void* ctx);
    void work(int worker) noexcept;
    void worker_main(int worker);

    static constexpr uint64_t kOpen = 1ull << 15;             // gate = generation << 16 | open | number of workers inside
    static constexpr uint64_t kCount = kOpen - 1;

    alignas(64) std::atomic<uint64_t> gate_{0};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<uint32_t> wake_{0};               // futex word
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    int n_ = 0, grain_ = 1;
    Thunk fn_ = nullptr;
    void* ctx_ = nullptr;
    int size_ = 1;
    std::atomic<int> limit_{1};
    std::vector<std::thread> threads_;
};

// How many threads to use when the user has not chosen: the cores that reach at least 60 % of the clock of the fastest one,
// minus one for the rest of the system when there are more than four.
int default_threads();
struct CpuCore { int id; long max_khz; };
std::vector<CpuCore> cpu_cores();

}  // namespace ink2::tab
