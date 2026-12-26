// thread_pool.cpp - see thread_pool.h
// MIT License - part of the Strata tablet port.
#include "thread_pool.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <string>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace ink2::tab {
namespace {

inline void cpu_relax() noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("isb" ::: "memory");
#else
    _mm_pause();
#endif
}
void futex_wait(std::atomic<uint32_t>* w, uint32_t seen) noexcept {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(w), FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) noexcept {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(w), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
constexpr int kSpin = 4000;      // roughly 50 .. 100 microseconds

long read_long(const std::string& path) {
    long v = 0;
    if (std::FILE* f = std::fopen(path.c_str(), "re")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = 0;
        std::fclose(f);
    }
    return v;
}

}  // namespace

ThreadPool::ThreadPool(int n) : size_(std::max(1, std::min(n, 64))) {
    limit_ = size_;
    for (int i = 1; i < size_; ++i) threads_.emplace_back([this, i] { worker_main(i); });
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_seq_cst);
    wake_.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&wake_);
    for (auto& t : threads_) t.join();
}

void ThreadPool::set_active(int n) noexcept { limit_.store(std::max(1, std::min(n, size_)), std::memory_order_seq_cst); }

void ThreadPool::work(int worker) noexcept {
    const int n = n_, grain = grain_;
    for (;;) {
        const int b = next_.fetch_add(grain, std::memory_order_relaxed);
        if (b >= n) return;
        fn_(ctx_, b, std::min(n, b + grain), worker);
    }
}

void ThreadPool::dispatch(int n, int grain, Thunk fn, void* ctx) {
    // nobody is inside and the gate is closed: the job fields are ours
    n_ = n;
    grain_ = std::max(1, grain);
    fn_ = fn;
    ctx_ = ctx;
    next_.store(0, std::memory_order_relaxed);
    const uint64_t gen = (gate_.load(std::memory_order_relaxed) >> 16) + 1;
    gate_.store(gen << 16 | kOpen, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        wake_.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&wake_);
    }
    work(0);
    // close the gate, then wait only for those who came in
    uint64_t g = gate_.fetch_and(~kOpen, std::memory_order_acq_rel);
    int spins = 0;
    while ((g & kCount) != 0) {
        if (++spins < 20000) cpu_relax();
        else { std::this_thread::yield(); spins = 19000; }
        g = gate_.load(std::memory_order_acquire);
    }
}

void ThreadPool::worker_main(int worker) {
    uint64_t done = 0;                         // generation this worker has already helped with
    int idle = 0;
    while (!stop_.load(std::memory_order_acquire)) {
        uint64_t g = gate_.load(std::memory_order_acquire);
        if ((g & kOpen) && (g >> 16) != done && worker < limit_.load(std::memory_order_relaxed)) {
            if (gate_.compare_exchange_weak(g, g + 1, std::memory_order_acq_rel)) {
                done = g >> 16;
                work(worker);
                gate_.fetch_sub(1, std::memory_order_acq_rel);
                idle = 0;
            }
            continue;
        }
        if (++idle < kSpin) {
            cpu_relax();
            continue;
        }
        // go to sleep: announce it first, then look once more, so that a loop opened in between is never missed
        sleepers_.fetch_add(1, std::memory_order_seq_cst);
        const uint32_t seen = wake_.load(std::memory_order_seq_cst);
        g = gate_.load(std::memory_order_seq_cst);
        const bool job = (g & kOpen) && (g >> 16) != done && worker < limit_.load(std::memory_order_seq_cst);
        if (!job && !stop_.load(std::memory_order_seq_cst)) futex_wait(&wake_, seen);
        sleepers_.fetch_sub(1, std::memory_order_seq_cst);
        idle = 0;
    }
}

std::vector<CpuCore> cpu_cores() {
    std::vector<CpuCore> v;
    const int n = static_cast<int>(std::max(1L, sysconf(_SC_NPROCESSORS_CONF)));
    for (int i = 0; i < n; ++i) v.push_back({i, read_long("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq")});
    return v;
}

int default_threads() {
    const auto cores = cpu_cores();
    long top = 0;
    for (const auto& c : cores) top = std::max(top, c.max_khz);
    int fast = 0;
    for (const auto& c : cores) if (top == 0 || c.max_khz * 10 >= top * 6) ++fast;
    return std::max(1, fast > 4 ? std::min(fast - 1, 8) : fast);
}

}  // namespace ink2::tab
