// chat.cpp - see chat.h
// MIT License - part of the Strata tablet port.
#include "chat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace ink2::tab {
namespace {

constexpr int kMarkTurn = 256;                // a last message up to this length is read again for "regenerate", so that it can also be edited
constexpr int kMaxCandidates = 128;
constexpr size_t kRemembered = 400;           // answers

// what Strata writes when the thinking budget is spent
constexpr std::string_view kWrapUp = "\n\nI have thought about this long enough; time to give my answer.";

double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

}  // namespace

std::string Chat::effort_text(double e) {
    if (!(e > 0)) return "0";
    e = std::min(e, 0.99);
    char b[32];
    for (int p = 1; p <= 17; ++p) {                                      // the shortest text that means the same number, like Python prints it
        std::snprintf(b, sizeof b, "%.*g", p, e);
        if (std::strtod(b, nullptr) == e) break;
    }
    return b;
}

void Chat::turn(const ChatMessage& m, bool plain, std::vector<int32_t>& out) const {
    using R = ChatMessage::Role;
    if (m.role == R::Assistant && !plain) {
        const auto it = answers_.find(m.id);
        if (it != answers_.end() && it->second.text == m.text) {
            out.insert(out.end(), it->second.tokens.begin(), it->second.tokens.end());
            return;
        }
    }
    out.push_back(m.role == R::System ? special::message_system : m.role == R::User ? special::message_user : special::message_model);
    out.push_back(special::content_text);
    tok_.encode(m.text, out);
    out.push_back(special::end_message);
    if (m.role == R::Assistant) out.push_back(special::end_sampling);
}

std::vector<int32_t> Chat::prompt(const std::vector<ChatMessage>& h, const ChatOptions& o, size_t& last_turn, int& dropped, std::string& err) {
    using R = ChatMessage::Role;
    dropped = 0;
    last_turn = 0;
    size_t first = 0;                                                    // system messages come first, then the thinking level
    std::vector<int32_t> head;
    while (first < h.size() && h[first].role == R::System) turn(h[first++], true, head);
    head.push_back(special::message_system);
    head.push_back(special::content_text);
    tok_.encode("Thinking effort level: " + effort_text(o.effort), head);
    head.push_back(special::end_message);
    if (first == h.size()) { err = "there is no message to answer"; return {}; }

    const size_t opener = o.effort > 0 ? 1 : 2, n = h.size();
    const size_t room = static_cast<size_t>(model_.max_context());
    const size_t reserve = std::min<size_t>(1024, room / 4);              // for the answer
    std::vector<std::vector<int32_t>> turns(n);
    size_t begin = first;                                                 // [begin, n) is kept
    if (first_kept_ != 0) {
        const auto it = std::find_if(h.begin() + static_cast<ptrdiff_t>(first), h.end(), [&](const ChatMessage& m) { return m.id == first_kept_; });
        if (it != h.end()) begin = static_cast<size_t>(it - h.begin());
        else first_kept_ = plain_until_ = 0;                              // another conversation
    }
    size_t total = head.size() + opener;
    for (size_t i = begin; i < n; ++i) {
        turn(h[i], first_kept_ != 0 && h[i].id <= plain_until_, turns[i]);
        total += turns[i].size();
    }
    if (total + reserve > room) {
        // Too long.  Leave out the thinking of earlier answers and then the oldest messages until half of the context is free again:
        // the shortened conversation has to be read from the start, which should not happen with every message.
        const size_t want = std::max(room / 2, head.size() + opener + turns[n - 1].size());
        total = head.size() + opener;
        for (size_t i = begin; i < n; ++i) {
            turns[i].clear();
            turn(h[i], true, turns[i]);
            total += turns[i].size();
        }
        while (begin + 1 < n && total > want) total -= turns[begin++].size();
        while (begin + 1 < n && h[begin].role == R::Assistant) total -= turns[begin++].size();        // start with a question
        if (total + reserve > room) {
            err = "This message is too long: " + std::to_string(turns[n - 1].size()) + " tokens, at most " +
                  std::to_string(room - std::min(room, reserve + head.size() + opener)) + " fit into the context.";
            return {};
        }
        first_kept_ = h[begin].id;
        plain_until_ = h[n - 1].id;
    }
    dropped = static_cast<int>(begin - first);
    std::vector<int32_t> out = std::move(head);
    for (size_t i = begin; i < n; ++i) {
        if (i == n - 1) last_turn = out.size();
        out.insert(out.end(), turns[i].begin(), turns[i].end());
    }
    out.push_back(special::message_model);                                // with thinking the model chooses how to go on
    if (opener == 2) out.push_back(special::content_text);
    return out;
}

void Chat::remember(int64_t id, Answer a) {
    if (id == 0) return;
    if (answers_.insert_or_assign(id, std::move(a)).second) answer_order_.push_back(id);
    if (answer_order_.size() > kRemembered) {
        answers_.erase(answer_order_.front());
        answer_order_.erase(answer_order_.begin());
    }
}

// Draws one token from the ordinary tokens (if allowed) and the extra ones; the same rules as Strata's ink_sample_top.
int32_t Chat::pick(const float* lg, bool ordinary, const int32_t* extra, int n_extra, const ChatOptions& o) {
    float v[kMaxCandidates];
    int32_t id[kMaxCandidates];
    const int k = o.temperature > 0 ? std::clamp(o.top_k > 0 ? o.top_k : kMaxCandidates, 1, kMaxCandidates) : 1;
    int n = 0;
    auto offer = [&](int32_t t) {
        const float x = lg[t];
        if (n == k && !(x > v[k - 1])) return;
        int j = n < k ? n++ : k - 1;
        for (; j > 0 && x > v[j - 1]; --j) { v[j] = v[j - 1]; id[j] = id[j - 1]; }
        v[j] = x;
        id[j] = t;
    };
    if (ordinary) for (int32_t t = 0; t < special::first; ++t) offer(t);
    for (int i = 0; i < n_extra; ++i) offer(extra[i]);
    if (n == 0 || !std::isfinite(v[0])) return -1;
    if (n == 1) return id[0];
    double p[kMaxCandidates], sum = 0;
    for (int i = 0; i < n; ++i) sum += p[i] = std::exp((static_cast<double>(v[i]) - v[0]) / o.temperature);
    int keep = n;
    if (o.min_p > 0) {
        keep = 1;
        while (keep < n && p[keep] >= static_cast<double>(o.min_p) * p[0]) ++keep;
    }
    if (o.top_p < 1) {
        double c = 0;
        int m = 0;
        while (m < keep) {
            c += p[m++] / sum;
            if (c >= static_cast<double>(o.top_p)) break;
        }
        keep = m;
    }
    double z = 0;
    for (int i = 0; i < keep; ++i) z += p[i];
    const double r = std::uniform_real_distribution<double>(0.0, z)(rng_);
    double c = 0;
    for (int i = 0; i < keep; ++i) if (r <= (c += p[i])) return id[i];
    return id[keep - 1];
}

ChatResult Chat::answer(const std::vector<ChatMessage>& history, int64_t answer_id, const ChatOptions& o, const ChatEvents& ev) {
    using End = ChatResult::End;
    ChatResult r;
    size_t last_turn = 0;
    const std::vector<int32_t> p = prompt(history, o, last_turn, r.dropped_messages, r.error);
    if (p.empty()) return r;
    if (o.seed) rng_.seed(o.seed);
    std::vector<float> logits(static_cast<size_t>(model_.vocab()));
    const int n = static_cast<int>(p.size());

    // ---- read the prompt, starting from what the model still knows ----
    size_t common = 0;
    while (common < context_.size() && common + 1 < p.size() && context_[common] == p[common]) ++common;
    if (common < context_.size()) {
        const int m = model_.marked();
        if (m > 0 && static_cast<size_t>(m) <= common && model_.rewind()) {
            context_.resize(static_cast<size_t>(m));
        } else {
            model_.clear();
            context_.clear();
        }
    }
    r.prompt_tokens = n;
    r.reused_tokens = static_cast<int>(context_.size());
    // where "regenerate" will come back to
    const int turn_at = static_cast<int>(last_turn), have = r.reused_tokens;
    int mark_at = n - turn_at <= kMarkTurn && turn_at > 0 ? turn_at : n - 1;
    if (mark_at < have) mark_at = model_.marked() == mark_at ? -1 : n - 1;
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    auto read = [&](int from, int to, float* lg) {
        const bool ok = from == to || model_.feed(p.data() + from, to - from, lg, err, [&](int done) {
            if (ev.reading) ev.reading(from + done - have, n - have);
            return true;
        });
        context_.assign(p.begin(), p.begin() + model_.length());
        return ok;
    };
    if (ev.reading) ev.reading(0, n - have);
    bool ok = true;
    if (mark_at >= have) {
        ok = read(have, mark_at, nullptr);
        if (ok) model_.mark();
    }
    ok = ok && read(static_cast<int>(context_.size()), n, logits.data());
    r.prompt_seconds = seconds_since(t0);

    // ---- write the answer ----
    enum class Expect { Turn, Kind, Thinking, Text } at = o.effort > 0 ? Expect::Kind : Expect::Text;
    Answer a;
    a.tokens.assign(p.begin() + n - (o.effort > 0 ? 1 : 2), p.end());
    Utf8Joiner join;
    std::string piece;
    bool may_think = o.effort > 0;
    std::vector<int32_t> next;                                            // chosen, but not read by the model yet
    const auto t1 = std::chrono::steady_clock::now();
    auto show = [&](std::string_view bytes, bool end) {
        piece.clear();
        if (end) join.flush(piece); else join.push(bytes, piece);
        if (piece.empty()) return;
        (at == Expect::Thinking ? r.thinking : r.text) += piece;
        const auto& f = at == Expect::Thinking ? ev.thinking : ev.text;
        if (f) f(piece);
    };
    auto add = [&](int32_t id) { next.push_back(id); a.tokens.push_back(id); };
    if (!ok) r.end = model_.stop_requested() ? End::Stopped : End::Failed;
    while (ok) {
        int32_t id = -1;
        next.clear();
        if (at == Expect::Kind) {
            const int32_t kinds[2] = {special::content_text, special::content_thinking};
            id = pick(logits.data(), false, kinds, may_think && !now_.load() ? 2 : 1, o);
        } else if (at == Expect::Turn) {
            const int32_t turns[2] = {special::end_sampling, special::message_model};
            id = pick(logits.data(), false, turns, 2, o);
        } else {
            const int32_t ends[2] = {special::end_message, special::end_sampling};
            id = pick(logits.data(), true, ends, at == Expect::Text ? 2 : 1, o);
        }
        if (id < 0) {
            r.end = End::Failed;
            err = "the model computed an invalid result; the model file may be damaged";
            break;
        }
        add(id);
        ++r.new_tokens;
        if (id == special::end_sampling) {
            if (at == Expect::Text) {                                     // ended without closing the message: close it for the next turn
                show({}, true);
                a.tokens.insert(a.tokens.end() - 1, special::end_message);
            }
            r.end = End::Finished;
            break;
        }
        switch (at) {
            case Expect::Kind:
                at = id == special::content_thinking ? Expect::Thinking : Expect::Text;
                if (at == Expect::Text && !r.text.empty()) show("\n\n", false);
                break;
            case Expect::Turn:
                at = Expect::Kind;
                may_think = false;
                break;
            case Expect::Thinking:
            case Expect::Text: {
                const bool thinking = at == Expect::Thinking;
                if (thinking) ++r.thinking_tokens;
                bool closed = id == special::end_message;
                if (closed) show({}, true); else show(tok_.bytes(id), false);
                if (thinking && !closed && (now_.load() || (o.thinking_limit > 0 && r.thinking_tokens >= o.thinking_limit))) {
                    show({}, true);
                    std::vector<int32_t> wrap;
                    tok_.encode(kWrapUp, wrap);
                    for (int32_t t : wrap) add(t);
                    add(special::end_message);
                    closed = true;
                }
                if (closed && thinking) {                                 // after the thinking comes the answer: no need to ask the model
                    add(special::message_model);
                    add(special::content_text);
                    at = Expect::Text;
                } else if (closed) {
                    at = Expect::Turn;
                }
                break;
            }
        }
        if (o.max_new > 0 && r.new_tokens >= o.max_new) { r.end = End::Limit; break; }
        if (model_.length() + static_cast<int>(next.size()) > model_.max_context()) { r.end = End::ContextFull; break; }
        const int before = model_.length();
        ok = model_.feed(next.data(), static_cast<int>(next.size()), logits.data(), err);
        context_.insert(context_.end(), next.begin(), next.begin() + (model_.length() - before));
        if (!ok) r.end = model_.stop_requested() ? End::Stopped : End::Failed;
        else if (ev.token) ev.token(r.new_tokens);
    }
    r.answer_seconds = seconds_since(t1);
    if (r.end == End::Failed) r.error = err;
    if (r.end != End::Finished) {                                         // close the unfinished answer the way the template would
        if (at == Expect::Thinking || at == Expect::Text) {
            show({}, true);
            a.tokens.push_back(special::end_message);
        } else if (at == Expect::Kind) {
            a.tokens.pop_back();                                          // an opened turn without content
        }
        a.tokens.push_back(special::end_sampling);
    }
    a.text = r.text;
    remember(answer_id, std::move(a));
    return r;
}

}  // namespace ink2::tab
