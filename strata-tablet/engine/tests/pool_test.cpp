// pool_test.cpp - every index exactly once, whatever the timing.
// MIT License - part of the Strata tablet port.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "../src/tablet/thread_pool.h"

using ink2::tab::ThreadPool;

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 40000;
    int bad = 0;
    for (int threads : {1, 2, 4, 7}) {
        ThreadPool pool(threads);
        constexpr int kMax = 3000;
        std::unique_ptr<std::atomic<int>[]> hits(new std::atomic<int>[kMax]);
        for (int i = 0; i < kMax; ++i) hits[i] = 0;
        std::vector<long> per_worker(64, 0);
        unsigned seed = 12345;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < rounds; ++r) {
            seed = seed * 1103515245u + 12345u;
            const int n = 1 + static_cast<int>((seed >> 8) % (r % 50 == 0 ? kMax : 64));
            const int grain = 1 + static_cast<int>((seed >> 4) % 7);
            if (r % 1000 == 999) std::this_thread::sleep_for(std::chrono::microseconds(300));    // lets the workers fall asleep
            if (r % 5000 == 4999) pool.set_active(1 + static_cast<int>(seed >> 9) % threads);
            pool.run(n, grain, [&](int b, int e, int w) {
                if (w < 0 || w >= threads || e > n || b >= e) hits[0] += 1000;
                for (int i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
            });
            for (int i = 0; i < n; ++i) if (hits[i].exchange(0, std::memory_order_relaxed) != 1) ++bad;
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / rounds;
        std::printf("%d threads: %d loops, %.2f us each, %d errors so far\n", threads, rounds, us, bad);
    }
    return bad ? 1 : 0;
}
