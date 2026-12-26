// session.h - everything the app needs in one object: the model, its tokenizer, the conversation, and the choice of the thread count.
// MIT License - part of the Strata tablet port.
#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chat.h"
#include "model.h"
#include "tokenizer.h"

namespace ink2::tab {

// Finds the thread count that writes fastest, while the model writes.  Reading weights from RAM is the limit, so more threads are not
// always better, and the right number depends on the chip.  The results of the model do not depend on it.
class ThreadTuner {
public:
    // start = first guess, known = result of an earlier session (0 = none)
    void reset(int start, int max_threads, int known);
    int threads() const noexcept { return now_; }             // for the next token
    bool settled() const noexcept { return settled_; }
    int best() const noexcept { return best_; }
    void sample(double compute_seconds, double stall_seconds);

private:
    void next();
    static constexpr int kSamples = 5;
    std::vector<int> todo_;                                   // still to be tried
    std::vector<std::pair<int, double>> tried_;               // threads, median seconds per token
    std::vector<double> samples_;
    int now_ = 1, best_ = 1, skip_ = 1;
    bool settled_ = false;
};

struct SessionOptions {
    EngineOptions engine;                                     // engine.threads is ignored
    int threads = 0;                                          // 0 = automatic
    int tuned_threads = 0;                                    // what an earlier session has found out, 0 = nothing
};

struct SessionStats {
    CacheStats cache;
    MemInfo memory;
    int threads = 0, tuned_threads = 0;                       // tuned_threads: 0 = not known yet
    int context = 0, max_context = 0;
    int64_t hot_bytes = 0;                                    // the part of the model that always stays in RAM
};

class Session {
public:
    static std::unique_ptr<Session> open(const SessionOptions& o, const uint8_t* vocab, size_t vocab_bytes, std::string& err,
                                         const std::function<void(double)>& progress = {});

    // see Chat; one call at a time
    ChatResult answer(const std::vector<ChatMessage>& history, int64_t answer_id, const ChatOptions& o, const ChatEvents& ev = {});
    void arm() noexcept { chat_->arm(); }
    void stop() noexcept { chat_->stop(); }
    void answer_now() noexcept { chat_->answer_now(); }

    void set_threads(int n) noexcept { threads_.store(n); }   // 0 = automatic; takes effect with the next answer
    void set_cache(int64_t bytes) { engine_->cache().set_budget(bytes); }
    void set_visible(bool on) { engine_->cache().set_fill(on); }
    SessionStats stats() const;

    Engine& engine() noexcept { return *engine_; }
    const Tokenizer& tokenizer() const noexcept { return tok_; }

private:
    Session() = default;
    Tokenizer tok_;
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<Chat> chat_;
    ThreadTuner tuner_;
    std::atomic<int> threads_{0}, tuned_{0}, context_{0}, in_use_{0};
    std::chrono::steady_clock::time_point used_{};
};

}  // namespace ink2::tab
