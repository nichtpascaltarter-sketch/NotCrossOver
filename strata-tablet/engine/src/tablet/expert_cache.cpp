// expert_cache.cpp - see expert_cache.h
// MIT License - part of the Strata tablet port.
#include "expert_cache.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace ink2::tab {
namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr int64_t kMiB = 1 << 20, kGiB = 1 << 30;
constexpr int64_t kMargin = 96 * kMiB;            // the background fill stops this far below the budget
constexpr uint64_t kPiece = 512 * 1024;          // one readahead request; the kernel cuts larger ones down to the size the storage likes

}  // namespace

MemInfo read_meminfo() {
    MemInfo m;
    std::FILE* f = std::fopen("/proc/meminfo", "re");
    if (!f) return m;
    char line[160];
    while (std::fgets(line, sizeof line, f)) {
        char key[48];
        long long kb = 0;
        if (std::sscanf(line, "%47[^:]: %lld", key, &kb) != 2) continue;
        const int64_t b = static_cast<int64_t>(kb) * 1024;
        if (!std::strcmp(key, "MemTotal")) m.total = b;
        else if (!std::strcmp(key, "MemFree")) m.free = b;
        else if (!std::strcmp(key, "MemAvailable")) m.available = b;
        else if (!std::strcmp(key, "SwapTotal")) m.swap_total = b;
        else if (!std::strcmp(key, "SwapFree")) m.swap_free = b;
        else if (!std::strcmp(key, "AnonPages")) m.anon = b;
    }
    std::fclose(f);
    return m;
}

void ExpertCache::start(int fd, const uint8_t* map, std::vector<ExpertRange> experts, const std::vector<uint16_t>& order, int io_threads) {
    stop();
    fd_ = fd;
    map_ = map;
    page_ = std::max(4096L, sysconf(_SC_PAGESIZE));
    ex_ = std::move(experts);
    state_ = std::vector<std::atomic<uint8_t>>(ex_.size());
    for (auto& s : state_) s.store(kAbsent, std::memory_order_relaxed);
    score_.assign(ex_.size(), 0.0f);
    // before anything is known, prefer what the file itself lists first
    for (size_t k = 0; k < order.size(); ++k)
        if (order[k] < ex_.size()) score_[order[k]] = 0.5f * (1.0f - static_cast<float>(k) / static_cast<float>(order.size()));
    stamp_.assign(ex_.size(), 0);
    hinted_.assign(ex_.size(), 0);
    complete_ = false;
    total_bytes_ = 0;
    for (const auto& e : ex_) total_bytes_ += e.bytes;
    resident_bytes_ = 0;
    resident_count_ = 0;
    learned_cap_ = INT64_MAX;
    stop_ = false;
    budget_ = manual_budget_ > 0 ? static_cast<int64_t>(manual_budget_) : automatic_budget(read_meminfo());
    for (int i = 0; i < std::max(1, io_threads); ++i) threads_.emplace_back([this] { io_main(); });
    threads_.emplace_back([this] { governor_main(); });
}

void ExpertCache::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    work_cv_.notify_all();
    gov_cv_.notify_all();
    done_cv_.notify_all();
    for (auto& t : threads_) t.join();
    threads_.clear();
}

bool load_file_range(int fd, const uint8_t* map, uint64_t offset, uint64_t bytes) {
    if (bytes == 0) return true;
    const uint64_t pg = static_cast<uint64_t>(std::max(4096L, sysconf(_SC_PAGESIZE)));
    const uint64_t a = offset / pg * pg, b = (offset + bytes + pg - 1) / pg * pg;
    // ask for everything first (the requests run in the storage at the same time), then wait for it
    for (uint64_t o = a; o < b; o += kPiece) (void)::readahead(fd, static_cast<off64_t>(o), static_cast<size_t>(std::min(kPiece, b - o)));
    auto* p = const_cast<uint8_t*>(map + a);
    const size_t len = static_cast<size_t>(offset + bytes - a);
    int r;
    do r = ::madvise(p, len, MADV_POPULATE_READ); while (r != 0 && errno == EINTR);
    if (r == 0) return true;
    if (errno != EINVAL) return false;               // EFAULT / EIO: the storage could not deliver
    unsigned sum = 0;                                // kernels before 5.14 do not know MADV_POPULATE_READ
    for (uint64_t o = a; o < offset + bytes; o += pg) sum += *static_cast<const volatile uint8_t*>(map + o);
    (void)sum;
    return true;
}

// ---- budget ----

int64_t ExpertCache::automatic_budget(const MemInfo& mi) const {
    if (mi.total <= 0) return 2 * kGiB;
    // MemAvailable already counts our own mapped pages as available, because Android could drop them.
    const int64_t keep_free = std::max<int64_t>(kGiB, mi.total / 12);
    int64_t extra = 0;
    // With plenty of free swap ("Memory Boost" / RAM Plus switched on) Android can move other apps out of the way.  That helps a
    // little: the model itself never goes to swap.
    if (mi.swap_total >= 4 * kGiB) extra = std::min({mi.swap_free / 4, mi.anon / 3, 2 * kGiB});
    const int64_t b = mi.available - keep_free + extra - pinned_.load(std::memory_order_relaxed) - reserved_.load(std::memory_order_relaxed);
    return std::clamp<int64_t>(std::min(b, learned_cap_), 512 * kMiB, std::max<int64_t>(total_bytes_, 512 * kMiB));
}

void ExpertCache::set_budget(int64_t bytes) {
    manual_budget_ = bytes;
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes > 0) budget_ = std::min(bytes, std::max<int64_t>(total_bytes_, 1));
    gov_cv_.notify_all();
    work_cv_.notify_all();
}

// ---- eviction ----

void ExpertCache::drop_locked(int i) {
    // whole pages inside the expert only: the first and the last page can belong to a neighbour as well
    const uint64_t pg = static_cast<uint64_t>(page_);
    const uint64_t a = (ex_[i].offset + pg - 1) / pg * pg, b = (ex_[i].offset + ex_[i].bytes) / pg * pg;
    state_[i].store(kAbsent, std::memory_order_release);
    resident_bytes_ -= ex_[i].bytes;
    --resident_count_;
    hinted_[i] = 0;
    complete_.store(false, std::memory_order_relaxed);
    if (b > a) {
        (void)::madvise(const_cast<uint8_t*>(map_ + a), static_cast<size_t>(b - a), MADV_DONTNEED);
        (void)::posix_fadvise(fd_, static_cast<off_t>(a), static_cast<off_t>(b - a), POSIX_FADV_DONTNEED);
    }
}

// gives back the least used experts until the budget is met; never one that the current or the previous step uses
void ExpertCache::make_room_locked(int keep) {
    while (resident_bytes_ > budget_) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(ex_.size()); ++i) {
            if (i == keep || state_[i].load(std::memory_order_relaxed) != kResident) continue;
            if (stamp_[i] != 0 && stamp_[i] + 1 >= clock_) continue;
            if (best < 0 || score_[i] < score_[best]) best = i;
        }
        if (best < 0) return;
        drop_locked(best);
    }
}

// the most useful expert that is not in RAM, if the budget has room for it.  The margin keeps this from reloading what an
// eviction has just given back.
int ExpertCache::pick_fill_locked() const {
    if (!fill_ || resident_bytes_ + kMargin > budget_) return -1;
    int best = -1;
    for (int i = 0; i < static_cast<int>(ex_.size()); ++i)
        if (state_[i].load(std::memory_order_relaxed) == kAbsent && (best < 0 || score_[i] > score_[best])) best = i;
    return best;
}

// ---- reading ----

void ExpertCache::io_main() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        int i = -1;
        bool demand = false, guess = false;
        while (!demand_.empty() && i < 0) {
            const int c = demand_.front();
            demand_.pop_front();
            if (state_[c].load(std::memory_order_relaxed) == kQueued) { i = c; demand = true; }
        }
        while (i < 0 && !hints_.empty()) {
            const int c = hints_.front();
            hints_.pop_front();
            if (state_[c].load(std::memory_order_relaxed) == kAbsent) { i = c; guess = true; }
        }
        if (i < 0 && waiting_ == 0) i = pick_fill_locked();
        if (i < 0) {
            work_cv_.wait(lk);
            continue;
        }
        state_[i].store(kLoading, std::memory_order_relaxed);
        lk.unlock();
        const auto t0 = Clock::now();
        load_file_range(fd_, map_, ex_[i].offset, ex_[i].bytes);   // if this fails the page faults of the computation try once more
        const double dt = seconds_since(t0);
        lk.lock();
        state_[i].store(kResident, std::memory_order_release);
        resident_bytes_ += ex_[i].bytes;
        ++resident_count_;
        if (resident_count_ == static_cast<int>(ex_.size())) complete_.store(true, std::memory_order_relaxed);
        if (guess) {
            ++hint_reads_;
            hinted_[i] = 1;
            stamp_[i] = std::max(stamp_[i], clock_ + 1);              // keep it for the next two steps, whatever its score
        }
        read_bytes_ += ex_[i].bytes;
        read_seconds_ += dt;
        if (waiting_ > 0) done_cv_.notify_all();
        if (resident_bytes_ > budget_) make_room_locked(demand ? i : -1);
    }
}

void ExpertCache::begin_use(const int* ids, const int* weight, int n, std::vector<int>& ready, std::vector<int>& missing) {
    ready.clear();
    missing.clear();
    bool wake = false;
    std::lock_guard<std::mutex> lk(mu_);
    ++clock_;
    for (int k = 0; k < n; ++k) {
        const int i = ids[k];
        stamp_[i] = clock_;
        score_[i] += static_cast<float>(weight[k]);
        if (hinted_[i]) { ++hint_hits_; hinted_[i] = 0; }
        const uint8_t s = state_[i].load(std::memory_order_relaxed);
        if (s == kResident) {
            ready.push_back(i);
            ++hits_;
            continue;
        }
        ++misses_;
        missing.push_back(i);
        if (s == kAbsent) {
            state_[i].store(kQueued, std::memory_order_relaxed);
            demand_.push_back(i);
            wake = true;
        }
    }
    if (wake) work_cv_.notify_all();
}

void ExpertCache::wait_some(std::vector<int>& missing, std::vector<int>& ready) {
    ready.clear();
    if (missing.empty()) return;
    const auto t0 = Clock::now();
    std::unique_lock<std::mutex> lk(mu_);
    ++waiting_;
    for (;;) {
        size_t w = 0;
        for (size_t k = 0; k < missing.size(); ++k) {
            if (state_[missing[k]].load(std::memory_order_acquire) == kResident) ready.push_back(missing[k]);
            else missing[w++] = missing[k];
        }
        missing.resize(w);
        if (!ready.empty() || stop_) break;
        done_cv_.wait(lk);
    }
    if (stop_) {                                       // shutting down: the mapping still delivers the right bytes
        ready.insert(ready.end(), missing.begin(), missing.end());
        missing.clear();
    }
    --waiting_;
    stall_seconds_ += seconds_since(t0);
}

void ExpertCache::hint(const int* ids, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    bool wake = false;
    hints_.clear();                                    // older guesses are no longer interesting
    for (int k = 0; k < n; ++k)
        if (state_[ids[k]].load(std::memory_order_relaxed) == kAbsent) { hints_.push_back(ids[k]); wake = true; }
    if (wake) work_cv_.notify_all();
}

// ---- watching what Android does ----

// an expert that has lost more than 1/32 of its pages counts as gone
bool ExpertCache::lost_pages(int i, std::vector<unsigned char>& vec) const {
    const uint64_t pg = static_cast<uint64_t>(page_), a = ex_[i].offset / pg * pg;
    const size_t len = static_cast<size_t>(ex_[i].offset + ex_[i].bytes - a), pages = (len + pg - 1) / pg;
    vec.assign(pages, 1);
    if (::mincore(const_cast<uint8_t*>(map_ + a), len, vec.data()) != 0) return false;
    const size_t out = static_cast<size_t>(std::count_if(vec.begin(), vec.end(), [](unsigned char c) { return (c & 1) == 0; }));
    return out * 32 > pages;
}

void ExpertCache::recheck() {
    std::vector<int> all;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < ex_.size(); ++i) if (state_[i].load(std::memory_order_relaxed) == kResident) all.push_back(static_cast<int>(i));
    }
    std::vector<unsigned char> vec;
    std::vector<int> gone;
    for (int i : all) if (lost_pages(i, vec)) gone.push_back(i);
    std::lock_guard<std::mutex> lk(mu_);
    for (int i : gone) {
        if (state_[i].load(std::memory_order_relaxed) != kResident) continue;
        drop_locked(i);
        ++kernel_evictions_;
    }
    if (!gone.empty()) {
        learned_cap_ = INT64_MAX;                     // that was other apps in the meantime: start again from the free memory
        work_cv_.notify_all();
    }
}

void ExpertCache::set_fill(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    fill_ = on;
    if (on) work_cv_.notify_all();
}

void ExpertCache::check_kernel_evictions() {
    // looks at 1/16 of the experts per call
    std::vector<int> sample;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = scan_pos_++ % 16; i < ex_.size(); i += 16)
            if (state_[i].load(std::memory_order_relaxed) == kResident) sample.push_back(static_cast<int>(i));
    }
    std::vector<unsigned char> vec;
    int gone = 0;
    for (int i : sample) {
        if (!lost_pages(i, vec)) continue;
        std::lock_guard<std::mutex> lk(mu_);
        if (state_[i].load(std::memory_order_relaxed) != kResident || stamp_[i] == clock_) continue;
        drop_locked(i);
        ++kernel_evictions_;
        ++gone;
    }
    if (sample.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (gone > 0) {
        // Android needs the memory: stay a little below what it lets us keep
        const double lost = static_cast<double>(gone) / static_cast<double>(sample.size());
        learned_cap_ = std::max<int64_t>(512 * kMiB, static_cast<int64_t>(static_cast<double>(std::min(resident_bytes_, budget_)) * (1.0 - std::min(0.5, lost)) * 0.97));
        calm_ticks_ = 0;
    } else if (++calm_ticks_ > 20 && learned_cap_ != INT64_MAX) {
        learned_cap_ = learned_cap_ > total_bytes_ ? INT64_MAX : learned_cap_ + 64 * kMiB;       // try a little more again
    }
}

void ExpertCache::governor_main() {
    std::unique_lock<std::mutex> lk(mu_);
    int tick = 0;
    while (!stop_) {
        gov_cv_.wait_for(lk, std::chrono::milliseconds(1000));
        if (stop_) break;
        lk.unlock();
        check_kernel_evictions();
        const MemInfo mi = read_meminfo();
        lk.lock();
        const int64_t manual = manual_budget_.load();
        if (manual > 0) {
            budget_ = std::min(manual, std::max<int64_t>(total_bytes_, 1));
        } else {
            // follow the free memory down at once, up only in steps that are worth it
            const int64_t want = automatic_budget(mi);
            if (want < budget_ || want > budget_ + kMargin || want >= total_bytes_) budget_ = want;
        }
        if (resident_bytes_ > budget_) make_room_locked(-1);
        if (resident_bytes_ + kMargin <= budget_ && resident_count_ < static_cast<int>(ex_.size())) work_cv_.notify_all();
        if (++tick % 10 == 0 && misses_ + hits_ != misses_at_tick_) {
            misses_at_tick_ = misses_ + hits_;
            for (auto& s : score_) s *= 0.95f;                                   // only while the model is in use
        }
    }
}

CacheStats ExpertCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    CacheStats s;
    s.resident = resident_count_;
    s.total = static_cast<int>(ex_.size());
    s.resident_bytes = resident_bytes_;
    s.total_bytes = total_bytes_;
    s.budget_bytes = budget_;
    s.automatic = manual_budget_ <= 0;
    s.hits = hits_;
    s.misses = misses_;
    s.hint_reads = hint_reads_;
    s.hint_hits = hint_hits_;
    s.read_bytes = read_bytes_;
    s.read_seconds = read_seconds_;
    s.stall_seconds = stall_seconds_;
    s.kernel_evictions = kernel_evictions_;
    return s;
}

void ExpertCache::reset_counters() {
    std::lock_guard<std::mutex> lk(mu_);
    hits_ = misses_ = read_bytes_ = kernel_evictions_ = hint_reads_ = hint_hits_ = 0;
    misses_at_tick_ = 0;
    read_seconds_ = stall_seconds_ = 0;
}

}  // namespace ink2::tab
