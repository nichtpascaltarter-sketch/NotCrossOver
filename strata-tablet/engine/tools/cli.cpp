// cli.cpp - command line front end of the tablet engine, used for the tests against the original Strata engine.
//
//   strata-tablet MODEL compare REF        logits against a file written by `strata-inkling --dump-ref`
//   strata-tablet MODEL generate IDS N     continue a list of token ids greedily, print the new ids
//   strata-tablet MODEL bench P G          speed: read P tokens, write G tokens
//   strata-tablet MODEL selftest           contexts, marks, chunk sizes and thread counts give the same numbers
//   strata-tablet MODEL chat VOCAB TEXT... a conversation like in the app; the text ":again" writes the last answer once more
//        --effort E (thinking, 0..0.99)  --temp T  --seed N  --think-limit N  --max N  --system TEXT  --tuned N
// Options: --threads N  --ctx N  --batch N  --io N  --cache-gb X  --warm (wait until the cache is full)  --hash (print logits hash)
// MIT License - part of the Strata tablet port.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ink_manifest.h"
#include "kernels.h"
#include "model.h"
#include "session.h"

using namespace ink2;
using namespace ink2::tab;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

static std::vector<int32_t> read_ids(const std::string& arg) {
    std::string text = arg;
    if (!arg.empty() && arg[0] == '@') {
        std::ifstream f(arg.substr(1));
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }
    for (char& ch : text) if (ch != '-' && (ch < '0' || ch > '9')) ch = ' ';
    std::stringstream ss(text);
    std::vector<int32_t> ids;
    for (long v; ss >> v;) ids.push_back(static_cast<int32_t>(v));
    return ids;
}

static uint64_t hash_floats(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, 4);
        h = (h ^ u) * 1099511628211ull;
    }
    return h;
}

static int argmax(const float* z, int n) { return static_cast<int>(std::max_element(z, z + n) - z); }

static void print_stats(Engine& e, const char* what) {
    const PhaseTimes t = e.times();
    const CacheStats s = e.cache().stats();
    const double total = std::max(1e-9, t.total());
    std::printf("[%s] %.2f s: mix %.0f%%  control %.0f%%  project %.0f%%  attention %.0f%%  output %.0f%%  router %.0f%%  experts %.0f%%  storage %.0f%%  unembed %.0f%%\n", what, total, 100 * t.mix / total,
                100 * t.control / total, 100 * t.project / total, 100 * t.attention / total, 100 * t.output / total, 100 * t.router / total, 100 * t.experts / total, 100 * t.stall / total, 100 * t.unembed / total);
    std::printf("[%s] experts in RAM %d/%d (%.2f of %.2f GiB, budget %.2f), used %llu, waited for %llu, read ahead %llu (%llu of them used), read %.2f GiB in %.2f thread-seconds, dropped by the system %llu\n", what, s.resident, s.total,
                s.resident_bytes / 1073741824.0, s.total_bytes / 1073741824.0, s.budget_bytes / 1073741824.0, static_cast<unsigned long long>(s.hits + s.misses), static_cast<unsigned long long>(s.misses),
                static_cast<unsigned long long>(s.hint_reads), static_cast<unsigned long long>(s.hint_hits),
                s.read_bytes / 1073741824.0, s.read_seconds, static_cast<unsigned long long>(s.kernel_evictions));
}

static int compare(Engine& e, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    int32_t head[2], sel[2] = {0, 1};
    if (!f || std::fread(head, 4, 2, f) != 2 || head[0] == 0 || head[1] != e.vocab()) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    // a negative count: only the last sel[0] positions (without the very last one) are in the file (INK_KLD_TAIL of the original engine)
    // ... or every sel[1]-th of them (INK_KLD_STRIDE)
    if (head[0] < 0 && (std::fread(sel, 4, 2, f) != 2 || sel[1] < 1)) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    const int V = head[1], total = std::abs(head[0]), from = head[0] < 0 ? std::max(0, total - 1 - sel[0]) : 0, n = head[0] < 0 ? total - 1 : total;
    std::vector<int32_t> ids(static_cast<size_t>(total));
    if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) return 1;
    std::vector<float> z(static_cast<size_t>(e.max_batch()) * V), ref(static_cast<size_t>(V));
    double kld = 0, worst = 0, nll = 0, nll_ref = 0, maxd = 0, sumsq = 0;
    int same = 0, scored = 0, rows = 0;
    std::string err;
    const auto t0 = Clock::now();
    double busy = 0;
    if (from > 0) {
        if (!e.feed(ids.data(), from, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        busy = since(t0);
    }
    for (int at = from; at < n;) {
        const int m = std::min(e.max_batch(), n - at);
        const auto t1 = Clock::now();
        if (!e.forward(ids.data() + at, m, Engine::Want::All, z.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        busy += since(t1);
        for (int t = 0; t < m; ++t) {
            if ((at + t - from) % sel[1] != 0) continue;
            ++rows;
            if (std::fread(ref.data(), 4, ref.size(), f) != ref.size()) { std::fprintf(stderr, "short reference\n"); return 1; }
            const float* q = z.data() + static_cast<size_t>(t) * V;
            auto lse = [&](const float* p) {
                const double top = *std::max_element(p, p + V);
                double s = 0;
                for (int i = 0; i < V; ++i) s += std::exp(p[i] - top);
                return top + std::log(s);
            };
            const double a = lse(ref.data()), b = lse(q);
            double k = 0;
            for (int i = 0; i < V; ++i) {
                const double lp = ref[static_cast<size_t>(i)] - a, lq = q[i] - b, d = std::fabs(static_cast<double>(ref[static_cast<size_t>(i)]) - q[i]);
                k += std::exp(lp) * (lp - lq);
                maxd = std::max(maxd, d);
                sumsq += d * d;
            }
            if (std::getenv("STRATA_TABLET_VERBOSE")) std::printf("%4d kld %.3e  top %d / %d\n", at + t, k, argmax(ref.data(), V), argmax(q, V));
            kld += k;
            worst = std::max(worst, k);
            same += argmax(ref.data(), V) == argmax(q, V);
            if (at + t + 1 < total) {
                nll_ref -= ref[static_cast<size_t>(ids[static_cast<size_t>(at + t + 1)])] - a;
                nll -= q[ids[static_cast<size_t>(at + t + 1)]] - b;
                ++scored;
            }
        }
        at += m;
    }
    std::fclose(f);
    std::printf("[compare] %d tokens, %.1f s (%.2f tok/s), %d compared  KLD mean %.3e worst %.3e  same top token %d/%d  logits: largest difference %.4f, rms %.5f  ppl %.4f (reference %.4f)\n", n, since(t0), n / busy, rows, kld / rows, worst,
                same, rows, maxd, std::sqrt(sumsq / rows / V), std::exp(nll / scored), std::exp(nll_ref / scored));
    print_stats(e, "compare");
    return 0;
}

static int generate(Engine& e, const std::vector<int32_t>& ids, int n, bool hash) {
    std::vector<float> z(static_cast<size_t>(e.vocab()));
    std::string err;
    auto t0 = Clock::now();
    if (!e.feed(ids.data(), static_cast<int>(ids.size()), z.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double tp = since(t0);
    if (hash) std::printf("hash %016llx\n", static_cast<unsigned long long>(hash_floats(z.data(), z.size())));
    t0 = Clock::now();
    for (int i = 0; i < n; ++i) {
        const int32_t id = argmax(z.data(), e.vocab());
        std::printf("%s%d", i ? "," : "", id);
        std::fflush(stdout);
        if (id == e.cfg().eos_token_id || i + 1 == n) break;
        if (!e.forward(&id, 1, Engine::Want::Last, z.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (hash) std::printf(" [%016llx] ", static_cast<unsigned long long>(hash_floats(z.data(), z.size())));
    }
    std::printf("\n");
    std::fprintf(stderr, "[generate] prompt %zu tokens in %.2f s, then %.2f tok/s\n", ids.size(), tp, (n - 1) / since(t0));
    return 0;
}

static int bench(Engine& e, int P, int G) {
    std::vector<int32_t> ids;
    uint32_t r = 12345;
    // varied, but always the same text: ordinary tokens
    for (int i = 0; i < P; ++i) { r = r * 1664525u + 1013904223u; ids.push_back(static_cast<int32_t>(200 + (r >> 8) % 40000)); }
    std::vector<float> z(static_cast<size_t>(e.vocab()));
    std::string err;
    e.reset_times();
    e.cache().reset_counters();
    auto t0 = Clock::now();
    if (!e.feed(ids.data(), P, z.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double tp = since(t0);
    std::printf("[bench] threads %d, prompt %d tokens: %.2f tok/s\n", e.threads(), P, P / tp);
    print_stats(e, "prompt");
    e.reset_times();
    e.cache().reset_counters();
    t0 = Clock::now();
    for (int i = 0; i < G; ++i) {
        const int32_t id = argmax(z.data(), e.vocab());
        if (!e.forward(&id, 1, Engine::Want::Last, z.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    }
    std::printf("[bench] threads %d, %d tokens written: %.2f tok/s\n", e.threads(), G, G / since(t0));
    print_stats(e, "decode");
    return 0;
}

static int c_window(Engine& e) { return e.cfg().swa_win; }

// The result must not depend on how the tokens are cut into chunks, on the number of threads, or on what was tried in between.
static int selftest(Engine& e) {
    std::vector<int32_t> ids;
    uint32_t r = 777;
    for (int i = 0; i < 48; ++i) { r = r * 1664525u + 1013904223u; ids.push_back(static_cast<int32_t>(200 + (r >> 8) % 40000)); }
    const int V = e.vocab(), n = static_cast<int>(ids.size());
    std::string err;
    int bad = 0;
    auto check = [&](const char* what, bool ok) { std::printf("  %-64s %s\n", what, ok ? "ok" : "FAILED"); bad += !ok; };
    std::vector<float> z(static_cast<size_t>(n) * V), y(static_cast<size_t>(n) * V), one(static_cast<size_t>(V));
    e.clear();
    if (!e.forward(ids.data(), n, Engine::Want::All, z.data(), err)) { std::printf("%s\n", err.c_str()); return 1; }
    const float* last = z.data() + static_cast<size_t>(n - 1) * V;
    e.clear();
    bool same = true;
    for (int at = 0, k = 0; at < n; ++k) {
        static const int cut[] = {1, 1, 2, 3, 5, 1, 7, 9, 4, 1, 1};
        const int m = std::min(cut[k % 11], n - at);
        if (!e.forward(ids.data() + at, m, Engine::Want::All, y.data(), err)) { std::printf("%s\n", err.c_str()); return 1; }
        same = same && std::memcmp(y.data(), z.data() + static_cast<size_t>(at) * V, static_cast<size_t>(m) * V * 4) == 0;
        at += m;
    }
    check("same logits however the tokens are cut into chunks", same);
    const int th = e.threads();
    e.set_threads(th > 1 ? 1 : 2);
    e.clear();
    e.feed(ids.data(), n, one.data(), err);
    check("same logits with another number of threads", std::memcmp(one.data(), last, static_cast<size_t>(V) * 4) == 0);
    e.set_threads(th);
    e.clear();
    e.feed(ids.data(), 20, nullptr, err);
    e.mark();
    e.feed(ids.data() + 5, 13, nullptr, err);
    check("rewind to a mark", e.rewind() && e.length() == 20);
    e.feed(ids.data() + 20, n - 20, one.data(), err);
    check("same logits after a rewind", std::memcmp(one.data(), last, static_cast<size_t>(V) * 4) == 0);
    // stopped in the middle: nothing may have changed
    e.clear();
    e.feed(ids.data(), 30, nullptr, err);
    int stopped = 0;
    for (int i = 0; i < 3; ++i) {
        std::thread t([&] { std::this_thread::sleep_for(std::chrono::milliseconds(60 + 90 * i)); e.request_stop(); });
        stopped += !e.forward(ids.data() + 3, 18, Engine::Want::None, nullptr, err);
        t.join();
        e.clear_stop();
        if (e.length() != 30) { e.clear(); e.feed(ids.data(), 30, nullptr, err); }
    }
    e.feed(ids.data() + 30, n - 30, one.data(), err);
    std::printf("  (%d of 3 computations were stopped in the middle)\n", stopped);
    check("same logits after stopped computations", std::memcmp(one.data(), last, static_cast<size_t>(V) * 4) == 0);
    // sliding window: go far enough past the window, once with and once without a detour
    if (e.max_context() >= c_window(e) + 700) {
        const int W = c_window(e);
        std::vector<int32_t> longer;
        for (int i = 0; i < W + 500; ++i) { r = r * 1664525u + 1013904223u; longer.push_back(static_cast<int32_t>(200 + (r >> 8) % 40000)); }
        e.clear();
        e.feed(longer.data(), W + 200, nullptr, err);
        e.mark();
        e.feed(longer.data() + W + 200, 40, one.data(), err);
        std::vector<float> want = one;
        e.rewind();
        e.feed(longer.data() + 100, 390, nullptr, err);                 // overwrites ring entries that the mark needs
        check("rewind after the window has moved on", e.rewind() && e.length() == W + 200);
        e.feed(longer.data() + W + 200, 40, one.data(), err);
        check("same logits after that", std::memcmp(one.data(), want.data(), static_cast<size_t>(V) * 4) == 0);
    }
    std::printf("[selftest] %s\n", bad ? "FAILED" : "passed");
    return bad ? 1 : 0;
}

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

static int chat(const EngineOptions& eo, const std::vector<std::string>& args, const ChatOptions& co, const std::string& system, int tuned) {
    SessionOptions so;
    so.engine = eo;
    so.threads = eo.threads;
    so.tuned_threads = tuned;
    const auto vocab = read_file(args[2]);
    std::string err;
    auto s = Session::open(so, vocab.data(), vocab.size(), err);
    if (!s) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    std::vector<ChatMessage> h;
    int64_t id = 1;
    if (!system.empty()) h.push_back({ChatMessage::Role::System, id++, system});
    ChatEvents ev;
    ev.thinking = [](std::string_view t) { std::printf("\033[2m%.*s\033[0m", static_cast<int>(t.size()), t.data()); std::fflush(stdout); };
    ev.text = [](std::string_view t) { std::printf("%.*s", static_cast<int>(t.size()), t.data()); std::fflush(stdout); };
    for (size_t i = 3; i < args.size(); ++i) {
        if (args[i] == ":again" && !h.empty() && h.back().role == ChatMessage::Role::Assistant) {
            h.pop_back();
        } else {
            h.push_back({ChatMessage::Role::User, id++, args[i]});
            std::printf("\n>>> %s\n", args[i].c_str());
        }
        s->arm();
        const int64_t a = id++;
        const ChatResult r = s->answer(h, a, co, ev);
        static const char* ends[] = {"finished", "stopped", "context full", "limit", "failed"};
        const SessionStats st = s->stats();
        std::printf("\n[%s%s%s: prompt %d tokens, %d reused, %.1f s (%.1f tok/s); answer %d tokens, %d of them thinking, %.1f s (%.2f tok/s); %d threads%s, %d%% of the experts in RAM]\n", ends[static_cast<int>(r.end)],
                    r.error.empty() ? "" : ": ", r.error.c_str(), r.prompt_tokens, r.reused_tokens, r.prompt_seconds, (r.prompt_tokens - r.reused_tokens) / std::max(1e-6, r.prompt_seconds), r.new_tokens,
                    r.thinking_tokens, r.answer_seconds, r.new_tokens / std::max(1e-6, r.answer_seconds), st.threads, st.tuned_threads ? " (tuned)" : "", st.cache.resident * 100 / std::max(1, st.cache.total));
        h.push_back({ChatMessage::Role::Assistant, a, r.text});
    }
    return 0;
}

int main(int argc, char** argv) {
    EngineOptions o;
    o.max_context = 4096;
    ChatOptions co;
    std::string system;
    int tuned = 0;
    bool warm = false, hash = false;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        if (a == "--threads") o.threads = std::atoi(val().c_str());
        else if (a == "--ctx") o.max_context = std::atoi(val().c_str());
        else if (a == "--batch") o.max_batch = std::atoi(val().c_str());
        else if (a == "--io") o.io_threads = std::atoi(val().c_str());
        else if (a == "--cache-gb") o.cache_bytes = static_cast<int64_t>(std::atof(val().c_str()) * 1073741824.0);
        else if (a == "--effort") co.effort = std::atof(val().c_str());
        else if (a == "--temp") co.temperature = static_cast<float>(std::atof(val().c_str()));
        else if (a == "--seed") co.seed = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--think-limit") co.thinking_limit = std::atoi(val().c_str());
        else if (a == "--max") co.max_new = std::atoi(val().c_str());
        else if (a == "--system") system = val();
        else if (a == "--tuned") tuned = std::atoi(val().c_str());
        else if (a == "--warm") warm = true;
        else if (a == "--hash") hash = true;
        else args.push_back(a);
    }
    if (args.size() < 2) { std::fprintf(stderr, "usage: strata-tablet MODEL compare REF | generate IDS N | bench P G | selftest | chat VOCAB TEXT...\n"); return 2; }
    o.path = args[0];
    if (args[1] == "chat" && args.size() > 3) return chat(o, args, co, system, tuned);
    std::string err;
    const auto t0 = Clock::now();
    auto e = Engine::open(o, err);
    if (!e) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "[open] %.2f s, kernels: %s, threads %d of %d, context %d\n", since(t0), int_kernels().name, e->threads(), e->max_threads(), e->max_context());
    if (warm) {
        const auto t1 = Clock::now();
        for (int64_t before = -1;;) {
            const CacheStats s = e->cache().stats();
            if (s.resident_bytes == before || s.resident == s.total || since(t1) > 300) break;
            before = s.resident_bytes;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        const CacheStats s = e->cache().stats();
        std::fprintf(stderr, "[warm] %.1f s, %d/%d experts, %.2f GiB\n", since(t1), s.resident, s.total, s.resident_bytes / 1073741824.0);
    }
    const std::string& cmd = args[1];
    if (cmd == "compare" && args.size() > 2) return compare(*e, args[2]);
    if (cmd == "generate" && args.size() > 3) return generate(*e, read_ids(args[2]), std::atoi(args[3].c_str()), hash);
    if (cmd == "bench" && args.size() > 3) return bench(*e, std::atoi(args[2].c_str()), std::atoi(args[3].c_str()));
    if (cmd == "selftest") return selftest(*e);
    std::fprintf(stderr, "unknown command\n");
    return 2;
}
