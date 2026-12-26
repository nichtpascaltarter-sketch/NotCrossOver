// expert_cache.h - the expert weights of a .strata file, streamed from storage into RAM on demand.
//
// The original engine copies experts into its own buffers.  On a tablet that is the wrong place: Android moves the memory of an
// app to compressed swap (or to the storage-backed virtual memory of "Memory Boost" / RAM Plus) when it gets tight, and reading a
// weight back from there costs more than reading it from the model file.  Here the experts are pages of the read-only mapped file:
// Android can drop them at any time without writing anything, a pointer into the file is always valid, and a wrong guess about
// what is in RAM costs time but never gives a wrong result.
//
// What this class does: reads experts ahead with several threads, keeps the most used ones, gives the least used ones back when the
// budget is spent, and adapts the budget to what Android really leaves us.
// MIT License - part of the Strata tablet port.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ink2::tab {

struct ExpertRange {
    uint64_t offset = 0;      // in the file
    uint32_t bytes = 0;
};

struct MemInfo {              // /proc/meminfo, in bytes
    int64_t total = 0, available = 0, free = 0, swap_total = 0, swap_free = 0, anon = 0;
};
MemInfo read_meminfo();

// Reads [offset, offset + bytes) of a mapped file into the page cache and maps the pages.  False if the storage failed.
bool load_file_range(int fd, const uint8_t* map, uint64_t offset, uint64_t bytes);

struct CacheStats {
    int resident = 0, total = 0;
    int64_t resident_bytes = 0, total_bytes = 0, budget_bytes = 0;
    bool automatic = true;
    uint64_t hits = 0, misses = 0;             // expert uses that found the weights in RAM / had to wait for storage
    uint64_t hint_reads = 0, hint_hits = 0;    // experts read because of a guess / those that were really used
    uint64_t read_bytes = 0;                   // from storage, for experts
    double read_seconds = 0;                   // summed over the reading threads
    double stall_seconds = 0;                  // time the computation waited for storage
    uint64_t kernel_evictions = 0;             // experts Android dropped behind our back
};

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache() { stop(); }
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // map = start of the mapped file; order = experts from most to least useful (used to fill the cache in the background)
    void start(int fd, const uint8_t* map, std::vector<ExpertRange> experts, const std::vector<uint16_t>& order, int io_threads);
    void stop();

    const uint8_t* body(int i) const noexcept { return map_ + ex_[i].offset; }
    bool resident(int i) const noexcept { return state_[i].load(std::memory_order_acquire) == kResident; }

    // every expert is in RAM
    bool complete() const noexcept { return complete_.load(std::memory_order_relaxed); }

    // The computation is about to use experts ids[0..n), each for weight[k] tokens.  Splits them into the ones in RAM and the ones to
    // wait for, and starts reading the latter at once.
    void begin_use(const int* ids, const int* weight, int n, std::vector<int>& ready, std::vector<int>& missing);
    // waits until at least one of `missing` has arrived and moves all arrived ones to `ready`
    void wait_some(std::vector<int>& missing, std::vector<int>& ready);
    // read these soon if there is room and nothing more urgent to do
    void hint(const int* ids, int n);

    // After a pause: finds out at once which experts Android has dropped in the meantime (normally that takes some seconds), so that
    // they are read in large pieces and not page by page.
    void recheck();
    // false while the app is not visible: experts are read only when they are needed
    void set_fill(bool on);

    // 0 = automatic (follow the free memory), otherwise a fixed number of bytes
    void set_budget(int64_t bytes);
    // memory that is not allocated yet but will be needed (the rest of the context); kept free by the automatic budget
    void set_reserved(int64_t bytes) { reserved_.store(bytes, std::memory_order_relaxed); }
    // bytes of other parts of the same file that must stay in RAM (attention matrices, output matrix)
    void set_pinned_file_bytes(int64_t bytes) { pinned_.store(bytes, std::memory_order_relaxed); }

    CacheStats stats() const;
    void reset_counters();

private:
    enum : uint8_t { kAbsent = 0, kQueued = 1, kLoading = 2, kResident = 3 };

    void io_main();
    void governor_main();
    void drop_locked(int i);
    void make_room_locked(int keep);
    int pick_fill_locked() const;
    bool lost_pages(int i, std::vector<unsigned char>& vec) const;
    int64_t automatic_budget(const MemInfo& mi) const;
    void check_kernel_evictions();

    int fd_ = -1;
    const uint8_t* map_ = nullptr;
    int64_t page_ = 4096;
    std::vector<ExpertRange> ex_;
    int64_t total_bytes_ = 0;

    std::vector<std::atomic<uint8_t>> state_;
    std::vector<float> score_;                        // how often an expert is used, fading over time
    std::vector<uint32_t> stamp_;                     // last use, in calls of begin_use

    mutable std::mutex mu_;
    std::condition_variable work_cv_, done_cv_, gov_cv_;
    std::deque<int> demand_, hints_;
    bool stop_ = false, fill_ = true;
    uint32_t clock_ = 0;
    int waiting_ = 0;
    int64_t resident_bytes_ = 0;
    int resident_count_ = 0;
    int64_t budget_ = 0;
    std::atomic<int64_t> manual_budget_{0};
    std::atomic<int64_t> reserved_{0}, pinned_{0};
    int64_t learned_cap_ = INT64_MAX;                 // the automatic budget after Android has taken pages away from us
    uint32_t scan_pos_ = 0;
    uint64_t misses_at_tick_ = 0;
    int calm_ticks_ = 0;

    std::atomic<bool> complete_{false};
    std::vector<uint8_t> hinted_;                     // read because of hint() and not used yet

    uint64_t hits_ = 0, misses_ = 0, read_bytes_ = 0, kernel_evictions_ = 0, hint_reads_ = 0, hint_hits_ = 0;
    double read_seconds_ = 0, stall_seconds_ = 0;
    std::vector<std::thread> threads_;
};

}  // namespace ink2::tab
