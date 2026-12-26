// session.cpp - see session.h
// MIT License - part of the Strata tablet port.
#include "session.h"

#include <algorithm>

#include "thread_pool.h"

namespace ink2::tab {

void ThreadTuner::reset(int start, int max_threads, int known) {
    start = std::clamp(start, 1, std::max(1, max_threads));
    todo_.clear();
    tried_.clear();
    samples_.clear();
    skip_ = 1;
    settled_ = known > 0 && known <= max_threads;
    now_ = best_ = settled_ ? known : start;
    if (settled_) return;
    // the first guess, one more, then fewer and fewer (tried from the back)
    for (int n = std::max(1, start / 3); n < start; ++n) todo_.push_back(n);
    if (start < max_threads) todo_.push_back(start + 1);
    if (todo_.empty()) settled_ = true;
}

void ThreadTuner::next() {
    std::nth_element(samples_.begin(), samples_.begin() + kSamples / 2, samples_.end());
    tried_.emplace_back(now_, samples_[kSamples / 2]);
    samples_.clear();
    skip_ = 1;                                                // the first token with another thread count does not count
    double top = tried_[0].second;
    for (const auto& t : tried_) top = std::min(top, t.second);
    // stop looking when the last two were clearly slower than the best
    const size_t n = tried_.size();
    const bool enough = n >= 3 && tried_[n - 1].second > top * 1.06 && tried_[n - 2].second > top * 1.03 && tried_[n - 1].first < tried_[n - 2].first;
    if (!todo_.empty() && !enough) {
        now_ = todo_.back();
        todo_.pop_back();
        return;
    }
    // of the ones that are practically as fast as the best, the one with the fewest threads: it keeps the tablet cooler
    best_ = 0;
    for (const auto& t : tried_) if (t.second <= top * 1.02 && (best_ == 0 || t.first < best_)) best_ = t.first;
    now_ = best_;
    settled_ = true;
}

void ThreadTuner::sample(double compute, double stall) {
    if (settled_ || compute <= 0) return;
    if (stall > 0.03 * compute) return;                       // the storage was busy: says nothing about the threads
    if (skip_ > 0) { --skip_; return; }
    samples_.push_back(compute);
    if (static_cast<int>(samples_.size()) == kSamples) next();
}

std::unique_ptr<Session> Session::open(const SessionOptions& o, const uint8_t* vocab, size_t vocab_bytes, std::string& err, const std::function<void(double)>& progress) {
    std::unique_ptr<Session> s(new Session());
    if (!s->tok_.load(vocab, vocab_bytes, err)) return nullptr;
    EngineOptions e = o.engine;
    e.threads = 0;
    s->engine_ = Engine::open(e, err, progress);
    if (!s->engine_) return nullptr;
    if (s->engine_->vocab() != special::last + 1) { err = "this model needs another tokenizer"; return nullptr; }
    s->chat_ = std::make_unique<Chat>(*s->engine_, s->tok_);
    s->threads_ = o.threads;
    const int most = s->engine_->max_threads();
    s->tuner_.reset(default_threads(), most, o.tuned_threads);
    s->tuned_ = s->tuner_.settled() ? s->tuner_.best() : 0;
    s->in_use_ = s->engine_->threads();
    return s;
}

ChatResult Session::answer(const std::vector<ChatMessage>& history, int64_t answer_id, const ChatOptions& o, const ChatEvents& ev) {
    const int most = engine_->max_threads(), fixed = std::clamp(threads_.load(), 0, most);
    auto use = [&](int n) {
        engine_->set_threads(n);
        in_use_.store(n, std::memory_order_relaxed);
    };
    use(fixed ? fixed : default_threads());                   // reading the prompt is mostly computing: as many threads as make sense
    if (std::chrono::steady_clock::now() - used_ > std::chrono::seconds(3)) {
        ChatResult r;
        if (!engine_->refresh(r.error)) {
            r.end = engine_->stop_requested() ? ChatResult::End::Stopped : ChatResult::End::Failed;
            return r;
        }
    }
    PhaseTimes last;
    bool first = true;
    ChatEvents e = ev;
    e.reading = [&](int done, int total) {
        context_.store(engine_->length(), std::memory_order_relaxed);
        if (ev.reading) ev.reading(done, total);
    };
    e.token = [&](int n) {
        const PhaseTimes t = engine_->times();
        if (!first && !fixed) tuner_.sample(t.total() - t.stall - (last.total() - last.stall), t.stall - last.stall);
        first = false;
        last = t;
        if (!fixed && engine_->threads() != tuner_.threads()) use(tuner_.threads());
        if (tuner_.settled()) tuned_.store(tuner_.best(), std::memory_order_relaxed);
        context_.store(engine_->length(), std::memory_order_relaxed);
        if (ev.token) ev.token(n);
    };
    ChatResult r = chat_->answer(history, answer_id, o, e);
    context_.store(engine_->length(), std::memory_order_relaxed);
    used_ = std::chrono::steady_clock::now();
    return r;
}

SessionStats Session::stats() const {
    SessionStats s;
    s.cache = engine_->cache().stats();
    s.memory = read_meminfo();
    s.threads = in_use_.load(std::memory_order_relaxed);
    s.tuned_threads = tuned_.load(std::memory_order_relaxed);
    s.context = context_.load(std::memory_order_relaxed);
    s.max_context = engine_->max_context();
    s.hot_bytes = engine_->hot_bytes();
    return s;
}

}  // namespace ink2::tab
