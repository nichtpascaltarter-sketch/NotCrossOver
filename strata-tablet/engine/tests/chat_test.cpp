// chat_test.cpp - the conversation code with a stand-in for the model.
//   chat_test inkling2.vocab PROMPTS [seed] [rounds]
// PROMPTS (tools/make_prompt_vectors.py): conversations and their token ids according to the model's own chat template.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#include "chat.h"

using namespace ink2::tab;
using Role = ChatMessage::Role;

namespace {

// A "model" whose output depends on every token it has read, so any mistake in the reuse of the context changes the answers.
struct FakeModel final : TokenModel {
    std::vector<int32_t> ctx;
    int limit, mark_len = -1, stop_after = -1;                 // stop_after: number of tokens until somebody presses "stop"
    bool stop = false, chatty = false;                         // chatty: hardly ever ends a message
    size_t fed = 0;
    explicit FakeModel(int n) : limit(n) {}

    int vocab() const noexcept override { return 200058; }
    int length() const noexcept override { return static_cast<int>(ctx.size()); }
    int max_context() const noexcept override { return limit; }
    void clear() override { ctx.clear(); mark_len = -1; }
    void mark() override { mark_len = length(); }
    int marked() const noexcept override { return mark_len; }
    bool rewind() override {
        if (mark_len < 0 || length() < mark_len) return false;
        ctx.resize(static_cast<size_t>(mark_len));
        return true;
    }
    void request_stop() noexcept override { stop = true; }
    void clear_stop() noexcept override { stop = false; }
    bool stop_requested() const noexcept override { return stop; }

    static uint64_t mix(uint64_t h) { h ^= h >> 31; h *= 0x9E3779B97F4A7C15ull; return h ^ h >> 29; }
    void logits_of(const std::vector<int32_t>& c, float* lg) const {
        uint64_t h = 1;
        for (int32_t t : c) h = mix(h + static_cast<uint64_t>(t) + 1);
        for (int i = 0; i < 200058; ++i) lg[i] = -20.0f;
        auto value = [&](int k) { return static_cast<float>(mix(h + static_cast<uint64_t>(k)) % 1000) / 100.0f; };       // 0..10
        for (int k = 0; k < 6; ++k) lg[mix(h ^ static_cast<uint64_t>(k) << 40) % 199998] = value(k);
        for (int32_t s = 199998; s < 200058; ++s) lg[s] = 9.5f + value(s) / 5;                                           // always tempting: 9.5..11.5
        lg[special::end_message] = value(1000) * (chatty ? 0.6f : 0.96f);
        lg[special::end_sampling] = value(1001) * (chatty ? 0.5f : 0.9f);
    }
    bool feed(const int32_t* t, int n, float* lg, std::string& err, const std::function<bool(int)>& progress) override {
        if (length() + n > limit) { err = "the context is full"; return false; }
        for (int i = 0; i < n; ++i) {
            if (stop_after >= 0 && stop_after-- == 0) stop = true;
            if (stop) { err = "stopped"; return false; }
            ctx.push_back(t[i]);
            ++fed;
            if (progress && (i % 7 == 6 || i == n - 1)) progress(i + 1);
        }
        if (lg) logits_of(ctx, lg);
        return true;
    }
};

int bad = 0;
#define CHECK(x, ...) do { if (!(x)) { if (++bad <= 10) { std::printf("%s:%d: %s: ", __FILE__, __LINE__, #x); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

std::vector<char> read_file(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

int prompts(const Tokenizer& tok, const std::vector<char>& v) {
    size_t at = 0;
    int cases = 0;
    auto get = [&](auto& x) { std::memcpy(&x, v.data() + at, sizeof x); at += sizeof x; };
    while (at < v.size()) {
        uint32_t n, role, bytes, ids;
        ChatOptions o;
        std::vector<ChatMessage> h;
        get(o.effort);
        get(n);
        for (uint32_t i = 0; i < n; ++i) {
            get(role);
            get(bytes);
            h.push_back({static_cast<Role>(role), 0, std::string(v.data() + at, bytes)});
            at += bytes;
        }
        get(ids);
        std::vector<int32_t> want(ids);
        std::memcpy(want.data(), v.data() + at, want.size() * 4);
        at += want.size() * 4;
        want.push_back(special::message_model);
        if (!(o.effort > 0)) want.push_back(special::content_text);
        FakeModel m(1 << 20);
        Chat c(m, tok);
        size_t turn;
        int dropped;
        std::string err;
        const auto got = c.prompt(h, o, turn, dropped, err);
        ++cases;
        CHECK(got == want, "prompt %d: %zu tokens instead of %zu", cases, got.size(), want.size());
    }
    return cases;
}

struct Conversation { std::vector<ChatMessage> h; };

void random_use(const Tokenizer& tok, uint64_t seed, int rounds) {
    std::mt19937_64 r(seed);
    auto below = [&](int n) { return static_cast<int>(r() % static_cast<uint64_t>(n)); };
    int64_t next_id = 1;
    int answers = 0, continued = 0, regenerated = 0, stopped = 0, shortened = 0, finished = 0, thought = 0, wrapped = 0, too_long = 0, full = 0;
    for (int round = 0; round < rounds; ++round) {
        FakeModel m(below(3) == 0 ? 600 : 4000);
        m.chatty = below(4) == 0;
        Chat chat(m, tok);
        std::vector<Conversation> all(static_cast<size_t>(1 + below(3)));
        auto words = [&](int n) {
            std::string s;
            for (int i = 0; i < n; ++i) s += std::string(i ? " " : "") + (below(9) == 0 ? "<|end_message|>" : below(5) == 0 ? "Zürich" : "word") + std::to_string(below(1000));
            return s;
        };
        for (int step = 0; step < 25; ++step) {
            Conversation& c = all[static_cast<size_t>(below(static_cast<int>(all.size())))];
            const int action = below(10);
            bool again = false;
            if (!c.h.empty() && c.h.back().role == Role::Assistant && action < 3) {
                c.h.pop_back();                                                     // regenerate, or edit the question
                again = action > 0;
                if (!again) c.h.back() = {Role::User, next_id++, words(1 + below(20))};
            } else {
                if (c.h.empty() && below(2)) c.h.push_back({Role::System, next_id++, words(10)});
                c.h.push_back({Role::User, next_id++, words(below(12) == 0 ? 150 + below(150) : 1 + below(20))});
            }
            ChatOptions o;
            o.effort = below(2) ? 0.2 : 0;
            if (all.size() == 1) o.effort = 0.2;
            o.temperature = below(2) ? 1.0f : 0.0f;
            o.seed = r();
            o.thinking_limit = below(4) == 0 ? 5 : 0;
            const std::vector<int32_t> before = m.ctx;
            const int marked = m.mark_len;
            Chat probe(m, tok);                                                     // (not used for answers; prompt() must not depend on the model)
            size_t turn;
            int dropped;
            std::string err;
            const std::vector<int32_t> p = chat.prompt(c.h, o, turn, dropped, err);
            const size_t fed0 = m.fed;
            chat.arm();
            m.stop_after = below(5) == 0 ? below(120) : -1;
            std::string text, thinking;
            int last_done = 0, last_total = 0;
            ChatEvents ev;
            ev.text = [&](std::string_view s) { text += s; };
            ev.thinking = [&](std::string_view s) { thinking += s; if (below(60) == 0) { chat.answer_now(); ++wrapped; } };
            ev.reading = [&](int d, int t) { CHECK(d >= last_done && d <= t, "%d of %d", d, t); last_done = d; last_total = t; };
            const int64_t id = next_id++;
            const ChatResult a = chat.answer(c.h, id, o, ev);
            m.stop_after = -1;
            ++answers;
            if (p.empty()) {
                CHECK(a.end == ChatResult::End::Failed && !a.error.empty() && m.ctx == before, "a message that is too long");
                ++too_long;
                c.h.pop_back();
                continue;
            }
            CHECK(a.end != ChatResult::End::Failed, "%s", a.error.c_str());
            CHECK(a.text == text && a.thinking == thinking, "events and result differ");
            CHECK(a.prompt_tokens == static_cast<int>(p.size()), "%d", a.prompt_tokens);
            finished += a.end == ChatResult::End::Finished;
            stopped += a.end == ChatResult::End::Stopped;
            full += a.end == ChatResult::End::ContextFull;
            shortened += dropped > 0;
            thought += !a.thinking.empty();
            CHECK(dropped == a.dropped_messages, "%d", a.dropped_messages);
            CHECK(m.ctx == chat.context(), "the chat has lost track of the context");
            // the context is the prompt followed by the answer
            const size_t k = std::min(m.ctx.size(), p.size());
            CHECK(std::equal(m.ctx.begin(), m.ctx.begin() + static_cast<ptrdiff_t>(k), p.begin()), "the context is not the prompt");
            if (a.end != ChatResult::End::Stopped) CHECK(m.ctx.size() >= p.size() && last_done == last_total, "%zu of %zu", m.ctx.size(), p.size());
            CHECK(static_cast<int>(m.ctx.size()) <= m.limit, "%zu", m.ctx.size());
            // nothing is read twice without need
            const size_t reused = static_cast<size_t>(a.reused_tokens);
            CHECK(m.fed - fed0 == m.ctx.size() - reused, "%zu read, %zu in the context, %zu reused", m.fed - fed0, m.ctx.size(), reused);
            if (before.size() < p.size() && std::equal(before.begin(), before.end(), p.begin())) {
                CHECK(reused == before.size(), "continues %zu tokens, reused %zu", before.size(), reused);
                continued += !before.empty();
            } else if (marked > 0 && static_cast<size_t>(marked) < p.size() && std::equal(before.begin(), before.begin() + marked, p.begin())) {
                CHECK(reused == static_cast<size_t>(marked), "went back to %zu instead of %d", reused, marked);
                regenerated += again;
            }
            // only the allowed special tokens
            int think = 0, body = 0;
            for (size_t i = p.size(); i < m.ctx.size(); ++i) {
                const int32_t t = m.ctx[i], prev = m.ctx[i - 1];
                if (t < special::first) { ++body; continue; }
                if (t == special::content_thinking) { CHECK(prev == special::message_model && think++ == 0 && i == p.size() && o.effort > 0, "thinking at %zu", i); continue; }
                if (t == special::content_text) { CHECK(prev == special::message_model, "text after %d", prev); continue; }
                if (t == special::message_model) { CHECK(prev == special::end_message, "a turn after %d", prev); continue; }
                CHECK(t == special::end_message, "token %d in the answer", t);
            }
            if (o.thinking_limit) CHECK(a.thinking_tokens <= o.thinking_limit, "%d", a.thinking_tokens);
            CHECK(a.text.find("I have thought about this long enough") == std::string::npos, "the wrap-up is visible");
            c.h.push_back({Role::Assistant, id, a.text});
        }
    }
    std::printf("%d answers: %d finished, %d stopped, %d context full, %d with thinking, %d told to answer, %d continued, %d regenerated, %d shortened, %d too long\n",
                answers, finished, stopped, full, thought, wrapped, continued, regenerated, shortened, too_long);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: chat_test inkling2.vocab PROMPTS [seed] [rounds]\n"); return 2; }
    const auto vocab = read_file(argv[1]);
    Tokenizer tok;
    std::string err;
    if (!tok.load(reinterpret_cast<const uint8_t*>(vocab.data()), vocab.size(), err)) { std::printf("%s\n", err.c_str()); return 1; }
    for (auto [v, s] : {std::pair{0.0, "0"}, {0.1, "0.1"}, {0.2, "0.2"}, {0.7, "0.7"}, {0.9, "0.9"}, {0.99, "0.99"}, {1.5, "0.99"}, {-1.0, "0"}, {0.25, "0.25"}})
        CHECK(Chat::effort_text(v) == s, "%s", Chat::effort_text(v).c_str());
    const int cases = prompts(tok, read_file(argv[2]));
    random_use(tok, argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1, argc > 4 ? std::atoi(argv[4]) : 40);
    std::printf("chat_test: %d prompts compared, %d failed\n", cases, bad);
    return bad ? 1 : 0;
}
