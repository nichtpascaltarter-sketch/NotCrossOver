// model.cpp - see model.h.  The formulas are those of Strata's ink_cpu_backend.cpp and inkling2_loop.cpp.
// MIT License - part of the Strata tablet port.
#include "model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ink_manifest.h"
#include "kernels.h"
#include "thread_pool.h"

namespace ink2::tab {
namespace {

using Clock = std::chrono::steady_clock;

// Anonymous memory that Android only has to provide for the pages that are really touched.
class PageBuf {
public:
    PageBuf() = default;
    ~PageBuf() { if (p_) ::munmap(p_, n_); }
    PageBuf(const PageBuf&) = delete;
    PageBuf& operator=(const PageBuf&) = delete;
    bool alloc(size_t bytes) {
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return false;
        p_ = p;
        n_ = bytes;
        return true;
    }
    void give_back() noexcept { if (p_) ::madvise(p_, n_, MADV_DONTNEED); }   // contents are zero afterwards
    template <class T> T* as() const noexcept { return static_cast<T*>(p_); }
    size_t size() const noexcept { return n_; }

private:
    void* p_ = nullptr;
    size_t n_ = 0;
};

struct Mat {
    enum Kind : uint8_t { Q8, BF16, F32 } kind = Q8;
    int rows = 0, cols = 0;
    const float* scale = nullptr;      // Q8: one per row
    const int8_t* q = nullptr;
    const uint16_t* b = nullptr;
    const float* f = nullptr;
    std::vector<uint16_t> own;         // BF16 copy of a matrix the file stores as F32 with 16 significant bits
};

struct Controller {
    Mat down;                          // [rank, 2 D]
    const float* gain = nullptr;       // [D, rank]
    const float* forget = nullptr;
};

struct Conv {
    std::vector<float> w;              // four rows, lag 3, 2, 1, 0
    const float* row[4] = {};
};

struct Layer {
    bool swa = true;
    Mat q, k, v, r, gate, o, sink, k_taps, v_taps, router;
    Conv k_conv, v_conv, a_conv, m_conv;
    Controller ctl[4];                 // attention, key, value, mlp
    std::vector<float> attn_query, mlp_query, msg_query;
    std::vector<float> norm[3], mlp_norm, router_bias, q_clip, r_clip;
    std::vector<float> rel;            // [d_rel, rel_extent], distances in falling order
};

// activations of a chunk, as 15-bit integers and as floats
struct Act {
    int8_t* hi = nullptr;
    int8_t* lo = nullptr;
    float* scale = nullptr;
    float* f = nullptr;
};

struct RowTask { int job, r0, r1; };

struct Expert {
    const uint8_t* body = nullptr;
    int gu_bits = 0, dn_bits = 0;      // 0 = SF4
    uint32_t dn_off = 0;
    int first_pair = 0, n_pairs = 0;
};

constexpr int kRowChunk = 32;

}  // namespace

struct Engine::Impl {
    InkModelFile file;
    InkCfg c;
    EngineOptions opt;
    int fd = -1;
    const uint8_t* map = nullptr;
    uint64_t map_len = 0, sec1 = 0, sec1_len = 0, sec4 = 0, sec4_len = 0;
    ExpertCache cache;
    std::unique_ptr<ThreadPool> pool;
    std::vector<Layer> layers;
    std::vector<float> embed_norm, out_query, out_norm;
    Mat embed;
    const uint8_t* unembed = nullptr;
    int unembed_bits = 6;
    std::vector<ExpertRange> hot;      // parts of the file that every token needs
    std::vector<RowTask> project_tasks[2];

    // context
    int len = 0, ring = 0;
    PageBuf swa_k, swa_v, glob_k, glob_v;
    std::vector<float> state, next_state, mark_state;
    int state_stride = 0;
    int mark_len = -1;
    PageBuf save_k, save_v;            // ring entries that the mark still needs and that newer tokens have overwritten
    std::vector<int> ring_hi;          // per sliding-window visit: first position not written since the mark

    // scratch for max_batch tokens
    PageBuf scratch;
    float *cur = nullptr, *cur_n = nullptr, *prelude = nullptr, *in[3] = {}, *in_n[3] = {}, *ctl_out[4] = {}, *msg = nullptr, *msg_n = nullptr;
    float *ctl_gate = nullptr, *fq = nullptr, *fk = nullptr, *fv = nullptr, *fr = nullptr, *fsink = nullptr, *fgate = nullptr, *ktap = nullptr, *vtap = nullptr;
    float *attn = nullptr, *o_out = nullptr, *mlp_in = nullptr, *router = nullptr;
    Act act[3], act_o;
    int8_t* xq = nullptr;
    float *xd = nullptr, *xs = nullptr;
    float *gu = nullptr, *ea = nullptr, *ey = nullptr, *ead = nullptr, *eas = nullptr;
    int8_t* eq = nullptr;
    std::vector<float*> block_bufs;
    std::vector<std::vector<float>> scores;                       // per worker
    std::vector<int> pair_tok, tok_pair;
    std::vector<float> pair_w;

    std::atomic<bool> stop{false};
    PhaseTimes times;
    Clock::time_point t_last;

    ~Impl() {
        cache.stop();
        pool.reset();
        if (map) ::munmap(const_cast<uint8_t*>(map), map_len);
        if (fd >= 0) ::close(fd);
    }

    void lap(double& into) {
        const auto t = Clock::now();
        into += std::chrono::duration<double>(t - t_last).count();
        t_last = t;
    }

    // ---- loading ----

    const TInfo* tensor(const std::string& name, int64_t numel, std::string& err) const {
        const TInfo* t = file.m.find_trunk(name);
        if (!t) { err = "the model file has no tensor " + name; return nullptr; }
        if (t->numel() != numel) { err = "tensor " + name + " has an unexpected size"; return nullptr; }
        if (t->off % 4 != 0 || t->off > sec1_len || t->bytes > sec1_len - t->off) { err = "tensor " + name + " lies outside the file"; return nullptr; }
        return t;
    }
    const uint8_t* data(const TInfo& t) const { return map + sec1 + t.off; }

    bool floats(const std::string& name, int64_t n, std::vector<float>& out, std::string& err) const {
        const TInfo* t = tensor(name, n, err);
        if (!t) return false;
        out.resize(static_cast<size_t>(n));
        if (t->fmt == F_F32 && t->bytes == static_cast<uint64_t>(n) * 4) {
            std::memcpy(out.data(), data(*t), t->bytes);
        } else if (t->fmt == F_BF16 && t->bytes == static_cast<uint64_t>(n) * 2) {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, data(*t) + 2 * i, 2);
                const uint32_t u = static_cast<uint32_t>(h) << 16;
                std::memcpy(&out[static_cast<size_t>(i)], &u, 4);
            }
        } else {
            err = "tensor " + name + " has an unexpected format";
            return false;
        }
        return true;
    }

    bool matrix(const std::string& name, int rows, int cols, Mat& m, std::string& err) {
        const TInfo* t = tensor(name, static_cast<int64_t>(rows) * cols, err);
        if (!t) return false;
        const uint64_t n = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
        m.rows = rows;
        m.cols = cols;
        const uint8_t* p = data(*t);
        if (t->fmt == F_Q8ROW && t->bytes == static_cast<uint64_t>(rows) * 4 + n && cols % 64 == 0) {
            m.kind = Mat::Q8;
            m.scale = reinterpret_cast<const float*>(p);
            m.q = reinterpret_cast<const int8_t*>(p + static_cast<size_t>(rows) * 4);
        } else if (t->fmt == F_BF16 && t->bytes == n * 2) {
            m.kind = Mat::BF16;
            m.b = reinterpret_cast<const uint16_t*>(p);
        } else if (t->fmt == F_F32 && t->bytes == n * 4) {
            const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
            uint32_t low = 0;
            for (uint64_t i = 0; i < n; ++i) low |= u[i];
            if ((low & 0xFFFFu) == 0) {                        // stored as 32 bits, but only the upper 16 are used: half the memory traffic
                m.kind = Mat::BF16;
                m.own.resize(n);
                for (uint64_t i = 0; i < n; ++i) m.own[i] = static_cast<uint16_t>(u[i] >> 16);
                m.b = m.own.data();
                return true;
            }
            m.kind = Mat::F32;
            m.f = reinterpret_cast<const float*>(p);
        } else {
            err = "tensor " + name + " has an unexpected format";
            return false;
        }
        hot.push_back({sec1 + t->off, static_cast<uint32_t>(t->bytes)});
        return true;
    }

    bool conv(const std::string& name, int n, bool lag_major, Conv& out, std::string& err) const {
        std::vector<float> raw;
        if (!floats(name, 4 * n, raw, err)) return false;
        out.w.resize(4 * static_cast<size_t>(n));
        for (int l = 0; l < 4; ++l) {
            for (int i = 0; i < n; ++i) out.w[static_cast<size_t>(l) * n + i] = lag_major ? raw[static_cast<size_t>(3 - l) * n + i] : raw[static_cast<size_t>(i) * 4 + l];
            out.row[l] = out.w.data() + static_cast<size_t>(l) * n;
        }
        return true;
    }

    bool load_layer(int ip, std::string& err) {
        Layer& L = layers[ip];
        L.swa = c.is_swa[ip] != 0;
        const std::string p = "model.llm.layers." + std::to_string(ip), a = p + ".attn.";
        const int D = c.hidden, qd = c.n_head * c.head_dim, kd = c.n_kv * c.head_dim, rd = c.n_head * c.d_rel;
        if (!matrix(a + "wq_du.weight", qd, D, L.q, err) || !matrix(a + "wk_dv.weight", kd, D, L.k, err) || !matrix(a + "wv_dv.weight", kd, D, L.v, err) ||
            !matrix(a + "wr_du.weight", rd, D, L.r, err) || !matrix(a + "gate_attn.weight", qd, D, L.gate, err) || !matrix(a + "wo_ud.weight", D, qd, L.o, err) ||
            !matrix(a + "attn_sink_proj.weight", c.n_head, D, L.sink, err) || !matrix(p + ".mlp.gate.weight", c.n_experts, D, L.router, err) ||
            !floats(p + ".mlp.gate.bias", c.n_experts, L.router_bias, err) || !floats(p + ".mlp_norm.weight", D, L.mlp_norm, err) ||
            !conv(p + ".attn_sconv.weight", D, false, L.a_conv, err) || !conv(p + ".mlp_sconv.weight", D, false, L.m_conv, err)) return false;
        if (L.swa) {
            if (!conv(a + "k_sconv.weight", kd, false, L.k_conv, err) || !conv(a + "v_sconv.weight", kd, false, L.v_conv, err) ||
                !floats(p + ".attn_norm.weight", D, L.norm[0], err)) return false;
            L.norm[1] = L.norm[2] = L.norm[0];
        } else {
            if (!conv(a + "k_sconv.static_w", kd, true, L.k_conv, err) || !conv(a + "v_sconv.static_w", kd, true, L.v_conv, err) ||
                !matrix(a + "k_sconv.weight_proj", c.n_kv * 4, D, L.k_taps, err) || !matrix(a + "v_sconv.weight_proj", c.n_kv * 4, D, L.v_taps, err) ||
                !floats(p + ".q_input_norm.weight", D, L.norm[0], err) || !floats(p + ".k_input_norm.weight", D, L.norm[1], err) ||
                !floats(p + ".v_input_norm.weight", D, L.norm[2], err)) return false;
        }
        // clip scales: one per head and channel, or one per channel for all heads
        auto clip = [&](const std::string& name, int per_head, std::vector<float>& out) {
            const TInfo* t = file.m.find_trunk(name);
            if (!t) { err = "the model file has no tensor " + name; return false; }
            const int64_t n = t->numel();
            if (n != per_head && n != static_cast<int64_t>(per_head) * c.n_head) { err = "tensor " + name + " has an unexpected size"; return false; }
            if (!floats(name, n, out, err)) return false;
            if (n == per_head) for (int h = 1; h < c.n_head; ++h) out.insert(out.end(), out.begin(), out.begin() + per_head);
            return true;
        };
        if (!clip(a + "q_l2_clip.scale", c.head_dim, L.q_clip) || !clip(a + "rel_l2_clip.scale", c.d_rel, L.r_clip)) return false;
        std::vector<float> rel;
        if (!floats(a + "rel_logits_proj.proj", static_cast<int64_t>(c.d_rel) * c.rel_extent, rel, err)) return false;
        L.rel.resize(rel.size());
        for (int r = 0; r < c.d_rel; ++r)
            for (int d = 0; d < c.rel_extent; ++d) L.rel[static_cast<size_t>(r) * c.rel_extent + (c.rel_extent - 1 - d)] = rel[static_cast<size_t>(r) * c.rel_extent + d];
        if (ip > 0 && !floats("model.llm.attn_res.attn_queries." + std::to_string(ip - 1), static_cast<int64_t>(L.swa ? 1 : 3) * D, L.attn_query, err)) return false;
        if (!floats("model.llm.attn_res.mlp_queries." + std::to_string(ip), D, L.mlp_query, err)) return false;
        if (ip >= c.core_start && ip < c.core_end) {
            static const char* names[4] = {"attn", "k", "v", "mlp"};
            for (int j = 0; j < 4; ++j) {
                const std::string cp = p + ".controllers." + names[j];
                if (!matrix(cp + ".down_weight", c.gate_rank, 2 * D, L.ctl[j].down, err) || !f32_in_file(cp + ".gain_weight", static_cast<int64_t>(D) * c.gate_rank, L.ctl[j].gain, err) ||
                    !f32_in_file(cp + ".forget_weight", static_cast<int64_t>(D) * c.gate_rank, L.ctl[j].forget, err)) return false;
            }
        }
        return true;
    }

    bool f32_in_file(const std::string& name, int64_t n, const float*& out, std::string& err) {
        const TInfo* t = tensor(name, n, err);
        if (!t) return false;
        if (t->fmt != F_F32 || t->bytes != static_cast<uint64_t>(n) * 4) { err = "tensor " + name + " has an unexpected format"; return false; }
        out = reinterpret_cast<const float*>(data(*t));
        hot.push_back({sec1 + t->off, static_cast<uint32_t>(t->bytes)});
        return true;
    }

    // number of weight bits of an expert format this engine can compute, 0 = SF4, -1 = not supported
    static int bits_of(uint8_t code) { return code >= F_S2 && code <= F_S6 ? code : code == F_SF4 ? 0 : -1; }

    bool check_experts(std::vector<ExpertRange>& ranges, std::string& err) const {
        const auto& dir = file.expert_directory();
        const uint32_t D = static_cast<uint32_t>(c.hidden), F = static_cast<uint32_t>(c.inter);
        if (static_cast<int>(dir.size()) != c.n_phys * c.n_experts) { err = "the model file lists " + std::to_string(dir.size()) + " experts instead of " + std::to_string(c.n_phys * c.n_experts); return false; }
        for (int i = 0; i < static_cast<int>(dir.size()); ++i) {
            const auto& e = dir[static_cast<size_t>(i)];
            const int g = bits_of(e.gu_code_id), d = bits_of(e.dn_code_id);
            if (g < 0 || d < 0 || (g == 0) != (d == 0)) { err = "expert format " + std::to_string(e.gu_code_id) + "/" + std::to_string(e.dn_code_id) + " is not supported by the tablet engine"; return false; }
            const uint64_t sb = D / 256, gu = g ? 2ull * F + 2ull * F * sb * super_bytes(g) : 16 + 2ull * F * (D / 2 + D / 16);
            const uint64_t dn = d ? static_cast<uint64_t>(D / 2) * (2 * F / 256) * super_bytes(d) : static_cast<uint64_t>(D) * (F / 2 + F / 16);
            if (gu > e.dn_offset || e.dn_offset + dn > e.body_bytes || e.body_offset > sec4_len || e.body_bytes > sec4_len - e.body_offset) { err = "expert " + std::to_string(i) + " has an unexpected size"; return false; }
            ranges.push_back({sec4 + e.body_offset, e.body_bytes});
        }
        for (int v : file.dir_index_of) if (v < 0) { err = "the expert list of the model file is incomplete"; return false; }
        return true;
    }

    bool open(const EngineOptions& o, const std::function<void(double)>& progress, std::string& err) {
        opt = o;
        if (!file.open(o.path, err, true)) return false;
        c = file.m.c;
        // The code below is written for the shape of Inkling-2-Mini; anything else is refused here instead of computed wrongly.
        if (file.m.arch != "inkling2_loop") { err = "this is not an Inkling-2-Mini model (arch: " + file.m.arch + ")"; return false; }
        if (c.hidden != 2304 || c.inter != 1152 || c.head_dim != 128 || c.n_head % c.n_kv != 0 || c.sconv_k != 4 || c.d_rel != 16 || c.gate_rank != 64 || c.top_k < 1 || c.top_k > 16 || c.n_experts > 256 ||
            c.rel_extent != c.swa_win || c.rel_extent % 16 != 0 || c.vocab_unpadded > c.vocab_padded || c.block_size < 1 || c.core_start < 1 || c.core_end <= c.core_start || c.core_end > c.n_phys) {
            err = "the model has a shape the tablet engine does not know";
            return false;
        }
        const auto& hdr = file.rd.header();
        sec1 = hdr.sections[1].file_offset;
        sec1_len = hdr.sections[1].byte_length;
        sec4 = hdr.sections[4].file_offset;
        sec4_len = hdr.sections[4].byte_length;
        fd = ::open(o.path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st {};
        if (fd < 0 || ::fstat(fd, &st) != 0) { err = "the model file cannot be opened"; return false; }
        map_len = static_cast<uint64_t>(st.st_size);
        if (sec1 % 64 != 0 || sec1_len > map_len || sec1 > map_len - sec1_len || sec4_len > map_len || sec4 > map_len - sec4_len) { err = "the model file is incomplete"; return false; }
        void* m = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { err = "the model file cannot be mapped into memory"; return false; }
        map = static_cast<const uint8_t*>(m);

        std::vector<ExpertRange> ranges;
        if (!check_experts(ranges, err)) return false;
        if (progress) progress(0.0);

        const int D = c.hidden, V = c.vocab_padded;
        const TInfo* e = tensor("model.llm.embed.weight", static_cast<int64_t>(V) * D, err);
        if (!e) return false;
        if (e->fmt != F_Q8ROW || e->bytes != static_cast<uint64_t>(V) * (4 + static_cast<uint64_t>(D))) { err = "the embedding table has an unexpected format"; return false; }
        embed.rows = V;
        embed.cols = D;
        embed.scale = reinterpret_cast<const float*>(data(*e));
        embed.q = reinterpret_cast<const int8_t*>(data(*e) + static_cast<size_t>(V) * 4);
        {   // single rows are read from all over the table: no read-ahead
            const uint64_t pg = static_cast<uint64_t>(sysconf(_SC_PAGESIZE)), a = (sec1 + e->off + pg - 1) / pg * pg, b = (sec1 + e->off + e->bytes) / pg * pg;
            if (b > a) ::madvise(const_cast<uint8_t*>(map + a), b - a, MADV_RANDOM);
        }
        const TInfo* u = tensor("model.llm.unembed.weight", static_cast<int64_t>(V) * D, err);
        if (!u) return false;
        unembed_bits = bits_of(static_cast<uint8_t>(u->fmt));
        if (unembed_bits < 2 || u->bytes != static_cast<uint64_t>(V) * (D / 256) * static_cast<uint64_t>(super_bytes(unembed_bits))) { err = "the output table has an unexpected format"; return false; }
        unembed = data(*u);
        hot.push_back({sec1 + u->off, static_cast<uint32_t>(u->bytes)});
        if (!floats("model.llm.embed_norm.weight", D, embed_norm, err) || !floats("model.llm.attn_res.output_query", D, out_query, err) || !floats("model.llm.norm.weight", D, out_norm, err)) return false;
        layers.resize(static_cast<size_t>(c.n_phys));
        for (int ip = 0; ip < c.n_phys; ++ip) if (!load_layer(ip, err)) return false;
        std::vector<float> qc, kc;
        const int core = c.core_end - c.core_start;
        if (!floats("model.llm.middle_cycle_cross_pass_queries", 2ll * core * D, qc, err) || !floats("model.llm.middle_cycle_cross_pass_kv_queries", 2ll * core * D, kc, err)) return false;
        for (int i = 0; i < core; ++i) {
            auto& mq = layers[static_cast<size_t>(c.core_start + i)].msg_query;
            mq.reserve(4 * static_cast<size_t>(D));
            auto row = [&](const std::vector<float>& s, int r) { mq.insert(mq.end(), s.begin() + static_cast<ptrdiff_t>(r) * D, s.begin() + static_cast<ptrdiff_t>(r + 1) * D); };
            row(qc, 2 * i);
            row(kc, 2 * i);
            row(kc, 2 * i + 1);
            row(qc, 2 * i + 1);
        }
        plan_projections();
        if (!setup_context(err) || !setup_scratch(err)) return false;

        const int cores = static_cast<int>(std::max(1L, sysconf(_SC_NPROCESSORS_ONLN)));
        const int want = o.threads > 0 ? o.threads : default_threads();
        pool = std::make_unique<ThreadPool>(std::max(want, o.max_threads > 0 ? o.max_threads : cores));
        pool->set_active(want);
        scores.assign(static_cast<size_t>(pool->size()), std::vector<float>(3 * static_cast<size_t>(std::max(opt.max_context, c.swa_win)) + 48));

        if (!load_hot(progress, err)) return false;
        int64_t pinned = 0;
        for (const auto& h : hot) pinned += h.bytes;
        cache.set_pinned_file_bytes(pinned);
        cache.set_budget(o.cache_bytes);
        note_reserved();
        cache.start(fd, map, std::move(ranges), file.vram_load_order, o.io_threads);
        if (progress) progress(1.0);
        return true;
    }

    bool load_hot(const std::function<void(double)>& progress, std::string& err) {
        std::vector<ExpertRange> parts;
        uint64_t total = 0;
        for (const auto& h : hot) {
            total += h.bytes;
            for (uint32_t o = 0; o < h.bytes; o += 8u << 20) parts.push_back({h.offset + o, std::min<uint32_t>(8u << 20, h.bytes - o)});
        }
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> done{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> th;
        for (int i = 0; i < std::max(1, opt.io_threads); ++i)
            th.emplace_back([&] {
                for (size_t k; ok && !stop && (k = next.fetch_add(1)) < parts.size();) {
                    if (!load_file_range(fd, map, parts[k].offset, parts[k].bytes)) ok = false;
                    done.fetch_add(parts[k].bytes);
                }
            });
        while (progress && ok && !stop && done.load() < total) {
            progress(static_cast<double>(done.load()) / static_cast<double>(total));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        for (auto& t : th) t.join();
        if (stop) { err = "stopped"; return false; }
        if (!ok) { err = "the model file could not be read from storage"; return false; }
        return true;
    }

    void plan_projections() {
        for (int g = 0; g < 2; ++g) {
            const int qd = c.n_head * c.head_dim, kd = c.n_kv * c.head_dim;
            const int rows[8] = {qd, qd, kd, kd, c.n_head * c.d_rel, c.n_head, g ? c.n_kv * 4 : 0, g ? c.n_kv * 4 : 0};
            for (int j = 0; j < 8; ++j)
                for (int r = 0; r < rows[j]; r += kRowChunk) project_tasks[g].push_back({j, r, std::min(rows[j], r + kRowChunk)});
        }
    }

    // ---- context ----

    size_t swa_index(int slot, int head) const { return (static_cast<size_t>(slot) * c.n_kv + head) * static_cast<size_t>(ring) * c.head_dim; }
    size_t glob_index(int slot, int head) const { return (static_cast<size_t>(slot) * c.n_kv + head) * static_cast<size_t>(opt.max_context) * c.head_dim; }
    size_t save_index(int slot, int head) const { return (static_cast<size_t>(slot) * c.n_kv + head) * static_cast<size_t>(c.swa_win) * c.head_dim; }

    bool setup_context(std::string& err) {
        opt.max_batch = std::clamp(opt.max_batch, 1, 512);
        opt.max_context = std::clamp(opt.max_context, 256, c.max_position_embeddings);
        ring = c.swa_win + opt.max_batch;
        const size_t unit = static_cast<size_t>(c.n_kv) * c.head_dim * sizeof(uint16_t);
        state_stride = 3 * (2 * c.n_kv * c.head_dim + 2 * c.hidden);
        state.assign(static_cast<size_t>(c.n_visits) * state_stride, 0.0f);
        next_state = state;
        ring_hi.assign(static_cast<size_t>(c.n_swa_visits), 0);
        if (!swa_k.alloc(unit * ring * c.n_swa_visits) || !swa_v.alloc(unit * ring * c.n_swa_visits) || !save_k.alloc(unit * c.swa_win * c.n_swa_visits) || !save_v.alloc(unit * c.swa_win * c.n_swa_visits) ||
            !glob_k.alloc(unit * opt.max_context * std::max(1, c.n_global_visits)) || !glob_v.alloc(unit * opt.max_context * std::max(1, c.n_global_visits))) {
            err = "not enough address space for the context";
            return false;
        }
        return true;
    }

    // tells the cache how much context memory is still to come
    void note_reserved() {
        const int64_t unit = static_cast<int64_t>(c.n_kv) * c.head_dim * 4;
        const int64_t left = std::min(opt.max_context - len, 4096);
        cache.set_reserved(unit * (c.n_swa_visits * std::max(0, ring - len) + c.n_global_visits * std::max<int64_t>(0, left)));
    }

    float* st(std::vector<float>& s, int visit, int part) const {
        const int kd = c.n_kv * c.head_dim;
        const int off[4] = {0, 3 * kd, 6 * kd, 6 * kd + 3 * c.hidden};
        return s.data() + static_cast<size_t>(visit) * state_stride + off[part];
    }

    bool setup_scratch(std::string& err) {
        const size_t B = static_cast<size_t>(opt.max_batch), D = static_cast<size_t>(c.hidden), F = static_cast<size_t>(c.inter);
        const size_t qd = static_cast<size_t>(c.n_head) * c.head_dim, kd = static_cast<size_t>(c.n_kv) * c.head_dim, P = B * c.top_k;
        size_t used = 0;
        for (int pass = 0; pass < 2; ++pass) {
            uint8_t* base = pass ? scratch.as<uint8_t>() : nullptr;
            used = 0;
            auto take = [&](auto*& p, size_t n) {
                using T = std::remove_reference_t<decltype(*p)>;
                p = pass ? reinterpret_cast<T*>(base + used) : nullptr;
                used += (n * sizeof(T) + 4095) / 4096 * 4096 + 256;      // the 256 bytes keep rows of different buffers out of the same cache set
            };
            take(cur, B * D); take(prelude, B * D);
            for (auto& x : in) take(x, B * D);
            for (auto& x : in_n) take(x, B * D);
            for (auto& x : ctl_out) take(x, B * D);
            take(msg, 4 * B * D); take(msg_n, 4 * B * D);
            take(ctl_gate, 4 * B * static_cast<size_t>(c.gate_rank));
            take(fq, B * qd); take(fgate, B * qd); take(fk, B * kd); take(fv, B * kd); take(fr, B * c.n_head * c.d_rel); take(fsink, B * c.n_head);
            take(ktap, B * c.n_kv * 4); take(vtap, B * c.n_kv * 4);
            take(attn, B * qd); take(o_out, B * D); take(mlp_in, B * D); take(router, B * c.n_experts);
            for (auto& a : act) { take(a.hi, B * D); take(a.lo, B * D); take(a.scale, B); take(a.f, B * D); }
            take(act_o.hi, B * qd); take(act_o.lo, B * qd); take(act_o.scale, B);
            take(xq, B * D); take(xd, B * D / kSub); take(xs, B * D / kSub);
            take(gu, P * 2 * F); take(ea, P * F); take(ey, P * D); take(eq, P * 2 * F); take(ead, P * 2 * F / kSub); take(eas, P * 2 * F / kSub);
            block_bufs.resize(static_cast<size_t>(2 * (c.n_phys / c.block_size) + 5));
            for (auto& b : block_bufs) take(b, B * D);
            if (!pass && !scratch.alloc(used)) { err = "not enough memory"; return false; }
        }
        pair_tok.resize(P);
        pair_w.resize(P);
        tok_pair.resize(P);
        return true;
    }

    void clear() {
        len = 0;
        mark_len = -1;
        std::fill(state.begin(), state.end(), 0.0f);
        note_reserved();
    }

    void mark() {
        mark_len = len;
        mark_state = state;
        std::fill(ring_hi.begin(), ring_hi.end(), len);
    }

    int mark_first() const { return std::max(0, mark_len - (c.swa_win - 1)); }          // oldest position the mark needs

    bool rewind() {
        if (mark_len < 0 || len < mark_len) return false;
        state = mark_state;
        len = mark_len;
        const int hd = c.head_dim, first = mark_first();
        pool->run(c.n_swa_visits, 1, [&](int b, int e, int) {
            for (int s = b; s < e; ++s) {
                for (int p = std::max(mark_len, first + ring); p < std::min(ring_hi[static_cast<size_t>(s)], mark_len + ring); ++p) {
                    const int old = p - ring;
                    for (int h = 0; h < c.n_kv; ++h) {
                        const size_t to = swa_index(s, h) + static_cast<size_t>(p % ring) * hd, from = save_index(s, h) + static_cast<size_t>(old - first) * hd;
                        std::memcpy(swa_k.as<uint16_t>() + to, save_k.as<uint16_t>() + from, static_cast<size_t>(hd) * 2);
                        std::memcpy(swa_v.as<uint16_t>() + to, save_v.as<uint16_t>() + from, static_cast<size_t>(hd) * 2);
                    }
                }
                ring_hi[static_cast<size_t>(s)] = mark_len;
            }
        });
        note_reserved();
        return true;
    }

    // ---- building blocks of the forward pass ----

    // rows [r0, r1) of a matrix times B activations: out[t * stride + r]
    static void mat_rows(const Mat& m, const Act& a, int B, int r0, int r1, float* out, int stride) noexcept {
        const int K = m.cols;
        if (m.kind == Mat::Q8) {
            const auto& ik = int_kernels();
            for (int t = 0; t < B; ++t) {
                const int8_t *hi = a.hi + static_cast<size_t>(t) * K, *lo = a.lo + static_cast<size_t>(t) * K;
                float* o = out + static_cast<size_t>(t) * stride;
                for (int r = r0; r < r1; ++r) {
                    int32_t s[2];
                    ik.q8_dot2(m.q + static_cast<size_t>(r) * K, hi, lo, K, s);
                    o[r] = q8_finish(s, a.scale[t] * m.scale[r]);
                }
            }
        } else {
            for (int t = 0; t < B; ++t) {
                const float* x = a.f + static_cast<size_t>(t) * K;
                float* o = out + static_cast<size_t>(t) * stride;
                for (int r = r0; r < r1; ++r)
                    o[r] = m.kind == Mat::BF16 ? dot_bf16(m.b + static_cast<size_t>(r) * K, x, K) : dot_f32(m.f + static_cast<size_t>(r) * K, x, K);
            }
        }
    }

    // four-tap convolution of tokens [t0, t1); hist = the three inputs before the chunk, already in the precision of the context
    static void conv_tokens(const float* hist, const float* x, int C, int t0, int t1, const Conv& w, const float* taps, int taps_stride, int head_dim, float* out) noexcept {
        alignas(64) float tmp[3][2304];
        auto row = [&](int i) -> const float* { return i < 0 ? hist + static_cast<size_t>(3 + i) * C : tmp[i % 3]; };
        for (int i = std::max(0, t0 - 3); i < t0; ++i) bf16_round_trip(x + static_cast<size_t>(i) * C, tmp[i % 3], C);
        for (int t = t0; t < t1; ++t) {
            short_conv(row(t - 3), row(t - 2), row(t - 1), x + static_cast<size_t>(t) * C, w.row, taps ? taps + static_cast<size_t>(t) * taps_stride : nullptr, head_dim, C, out + static_cast<size_t>(t) * C);
            bf16_round_trip(x + static_cast<size_t>(t) * C, tmp[t % 3], C);
        }
    }
    static void next_hist(const float* hist, const float* x, int C, int B, float* out) noexcept {
        for (int j = 0; j < 3; ++j) {
            const int i = B - 3 + j;
            if (i < 0) std::memcpy(out + static_cast<size_t>(j) * C, hist + static_cast<size_t>(3 + i) * C, static_cast<size_t>(C) * 4);
            else bf16_round_trip(x + static_cast<size_t>(i) * C, out + static_cast<size_t>(j) * C, C);
        }
    }

    // loop controllers j0 .. j1-1: out[j] = (1 - tanh(F g)) * x[j] + tanh(G g) * message j,  g = W [rms(x), rms(message)]
    void control(const Layer& L, int j0, int j1, int B, const float* const* x, const float* const* xn) {
        const int D = c.hidden, R = c.gate_rank, nr = R / 8, nd = D / 128;
        pool->run((j1 - j0) * nr, 1, [&](int b, int e, int) {
            for (int k = b; k < e; ++k) {
                const int j = j0 + k / nr, r0 = k % nr * 8;
                const Mat& w = L.ctl[j].down;
                for (int t = 0; t < B; ++t) {
                    const float *a = xn[j - j0] + static_cast<size_t>(t) * D, *m = msg_n + (static_cast<size_t>(t) * 4 + j) * D;
                    float* g = ctl_gate + (static_cast<size_t>(j) * opt.max_batch + t) * R;
                    for (int r = r0; r < r0 + 8; ++r) {
                        const size_t o = static_cast<size_t>(r) * 2 * D;
                        g[r] = w.kind == Mat::BF16 ? dot_bf16(w.b + o, a, D) + dot_bf16(w.b + o + D, m, D) : dot_f32(w.f + o, a, D) + dot_f32(w.f + o + D, m, D);
                    }
                }
            }
        });
        pool->run((j1 - j0) * nd, 1, [&](int b, int e, int) {
            for (int k = b; k < e; ++k) {
                const int j = j0 + k / nd, d0 = k % nd * 128;
                for (int t = 0; t < B; ++t)
                    loop_control_rows(L.ctl[j].gain, L.ctl[j].forget, ctl_gate + (static_cast<size_t>(j) * opt.max_batch + t) * R, R, x[j - j0] + static_cast<size_t>(t) * D,
                                      msg + (static_cast<size_t>(t) * 4 + j) * D, ctl_out[j] + static_cast<size_t>(t) * D, d0, d0 + 128);
            }
        });
    }

    static int token_grain(int B) { return B <= 8 ? 1 : B <= 64 ? 4 : 8; }

    // ---- attention of one visit: fq, fk, fv, fr, fsink, fgate -> attn ----
    void attention(const Layer& L, int visit, int B, int pos0) {
        const int hd = c.head_dim, nkv = c.n_kv, rep = c.n_head / c.n_kv, kd = nkv * hd, slot = c.visit_kv_slot[static_cast<size_t>(visit)];
        const bool swa = L.swa;
        uint16_t *KB = swa ? swa_k.as<uint16_t>() : glob_k.as<uint16_t>(), *VB = swa ? swa_v.as<uint16_t>() : glob_v.as<uint16_t>();
        const int keep_first = mark_len >= 0 ? mark_first() : 0;
        const int hi = swa ? ring_hi[static_cast<size_t>(slot)] : 0;
        // keys, values and queries of every token
        pool->run(B, token_grain(B), [&](int b, int e, int) {
            std::vector<float> kc(static_cast<size_t>(e - b) * kd), vc(kc.size());
            conv_tokens(st(state, visit, 0), fk, kd, b, e, L.k_conv, swa ? nullptr : ktap, nkv * 4, hd, kc.data() - static_cast<ptrdiff_t>(b) * kd);
            conv_tokens(st(state, visit, 1), fv, kd, b, e, L.v_conv, swa ? nullptr : vtap, nkv * 4, hd, vc.data() - static_cast<ptrdiff_t>(b) * kd);
            alignas(64) float tmp[128];
            for (int t = b; t < e; ++t) {
                const int p = pos0 + t;
                const size_t at = static_cast<size_t>(swa ? p % ring : p) * hd;
                for (int h = 0; h < nkv; ++h) {
                    const size_t base = swa ? swa_index(slot, h) : glob_index(slot, h);
                    uint16_t *kp = KB + base + at, *vp = VB + base + at;
                    if (swa && mark_len >= 0 && p >= hi && p - ring >= keep_first && p - ring < mark_len) {
                        const size_t to = save_index(slot, h) + static_cast<size_t>(p - ring - keep_first) * hd;
                        std::memcpy(save_k.as<uint16_t>() + to, kp, static_cast<size_t>(hd) * 2);
                        std::memcpy(save_v.as<uint16_t>() + to, vp, static_cast<size_t>(hd) * 2);
                    }
                    l2_clip(kc.data() + (static_cast<size_t>(t - b) * nkv + h) * hd, nullptr, tmp, hd, c.qk_l2_clip);
                    f32_to_fp16_vec(tmp, kp, hd);
                    rms_norm(vc.data() + (static_cast<size_t>(t - b) * nkv + h) * hd, nullptr, tmp, hd, c.rms_eps);
                    f32_to_fp16_vec(tmp, vp, hd);
                }
                const float tau = 1.0f + c.log_scale_alpha * std::log(std::max(1.0f, static_cast<float>(p + 1) / static_cast<float>(c.log_scale_floor)));
                for (int h = 0; h < c.n_head; ++h) {
                    float *q = fq + (static_cast<size_t>(t) * c.n_head + h) * hd, *r = fr + (static_cast<size_t>(t) * c.n_head + h) * c.d_rel;
                    l2_clip(q, L.q_clip.data() + static_cast<size_t>(h) * hd, q, hd, c.qk_l2_clip);
                    l2_clip(r, L.r_clip.data() + static_cast<size_t>(h) * c.d_rel, r, c.d_rel, c.rel_l2_clip);
                    if (!swa && tau != 1.0f) { scale_vec(q, tau, hd); scale_vec(r, tau, c.d_rel); }
                }
            }
        });
        if (swa) ring_hi[static_cast<size_t>(slot)] = std::max(hi, pos0 + B);
        next_hist(st(state, visit, 0), fk, kd, B, st(next_state, visit, 0));
        next_hist(st(state, visit, 1), fv, kd, B, st(next_state, visit, 1));

        const int tb = 8, nb = (B + tb - 1) / tb, ext = c.rel_extent;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        pool->run(nkv * nb, 1, [&](int b, int e, int w) {
            float* sbuf = scores[static_cast<size_t>(w)].data();
            const size_t row = scores[static_cast<size_t>(w)].size() / static_cast<size_t>(rep);
            for (int k = b; k < e; ++k) {
                const int h = k / nb;
                const size_t base = swa ? swa_index(slot, h) : glob_index(slot, h);
                for (int t = k % nb * tb; t < std::min(B, (k % nb + 1) * tb); ++t) {
                    const int p = pos0 + t, k0 = swa ? std::max(0, p - c.swa_win + 1) : 0, n = p - k0 + 1;
                    const float* q = fq + (static_cast<size_t>(t) * c.n_head + static_cast<size_t>(h) * rep) * hd;
                    float *s[8], *o = attn + (static_cast<size_t>(t) * c.n_head + static_cast<size_t>(h) * rep) * hd;
                    const float* cs[8];
                    for (int j = 0; j < rep; ++j) s[j] = sbuf + static_cast<size_t>(j) * row;
                    auto runs = [&](auto&& fn) {
                        for (int d = 0; d < n;) {
                            const int at = swa ? (k0 + d) % ring : k0 + d, m = swa ? std::min(n - d, ring - at) : n - d;
                            fn(at, d, m);
                            d += m;
                        }
                    };
                    runs([&](int at, int d, int m) {
                        float* sd[8];
                        for (int j = 0; j < rep; ++j) sd[j] = s[j] + d;
                        key_scores(KB + base + static_cast<size_t>(at) * hd, m, hd, q, rep, scale, sd);
                    });
                    const int near = std::min(n, ext);                                    // older positions get no distance term
                    const float* table[16];
                    for (int r = 0; r < c.d_rel; ++r) table[r] = L.rel.data() + static_cast<size_t>(r) * ext + (ext - near);
                    float inv[8];
                    for (int j = 0; j < rep; ++j) {
                        const int qh = h * rep + j;
                        add_rel_bias(s[j] + (n - near), fr + (static_cast<size_t>(t) * c.n_head + qh) * c.d_rel, table, c.d_rel, near);
                        const float sink = fsink[static_cast<size_t>(t) * c.n_head + qh];
                        const float top = max_of(s[j], n, sink);
                        inv[j] = 1.0f / (exp_weights(s[j], n, top) + exp1(sink - top));
                    }
                    std::memset(o, 0, static_cast<size_t>(rep) * hd * 4);
                    runs([&](int at, int d, int m) {
                        for (int j = 0; j < rep; ++j) cs[j] = s[j] + d;
                        value_mix(VB + base + static_cast<size_t>(at) * hd, m, hd, cs, rep, o);
                    });
                    for (int j = 0; j < rep; ++j) gate_output(o + static_cast<size_t>(j) * hd, inv[j], fgate + (static_cast<size_t>(t) * c.n_head + static_cast<size_t>(h) * rep + j) * hd, hd);
                }
            }
        });
    }

    // ---- experts ----

    void gate_up_rows(const Expert& E, int r0, int r1) noexcept {
        const int D = c.hidden, F = c.inter, ns = D / kSuper;
        const auto& ik = int_kernels();
        const int *tok = pair_tok.data() + E.first_pair;
        if (E.gu_bits == 0) {                                          // SF4: 4-bit floats
            float h[4];
            std::memcpy(h, E.body, 16);
            const uint8_t *nib = E.body + 16, *sc = nib + static_cast<size_t>(2 * F) * (D / 2);
            alignas(64) float w[2304];
            for (int r = r0; r < r1; ++r) {
                sf4_row(nib + static_cast<size_t>(r) * (D / 2), sc + static_cast<size_t>(r) * (D / 16), h[0] / h[1], w, D);
                for (int i = 0; i < E.n_pairs; ++i) gu[static_cast<size_t>(E.first_pair + i) * 2 * F + r] = dot_f32(w, act[0].f + static_cast<size_t>(tok[i]) * D, D);
            }
            return;
        }
        const size_t step = static_cast<size_t>(ns) * super_bytes(E.gu_bits);
        const uint8_t* rows = E.body + 2 * static_cast<size_t>(F);
        int32_t isum[8 * 36];
        if (E.n_pairs == 1) {
            const size_t t = static_cast<size_t>(tok[0]);
            float* out = gu + static_cast<size_t>(E.first_pair) * 2 * F;
            for (int r = r0; r < r1; ++r) {
                ik.sk_isum(E.gu_bits, rows + r * step, ns, xq + t * D, isum);
                out[r] = sk_row_finish(E.gu_bits, rows + r * step, ns, isum, xd + t * (D / kSub), xs + t * (D / kSub));
            }
            return;
        }
        alignas(64) uint8_t planes[2304];
        for (int r = r0; r < r1; ++r) {                                // unpack a row once, use it for all tokens
            ik.sk_unpack(E.gu_bits, rows + r * step, ns, planes);
            for (int i = 0; i < E.n_pairs; i += 8) {
                const int m = std::min(8, E.n_pairs - i);
                const int8_t* x[8];
                for (int j = 0; j < m; ++j) x[j] = xq + static_cast<size_t>(tok[i + j]) * D;
                ik.planes_isum(planes, ns, x, m, isum);
                for (int j = 0; j < m; ++j) {
                    const size_t t = static_cast<size_t>(tok[i + j]);
                    gu[static_cast<size_t>(E.first_pair + i + j) * 2 * F + r] = sk_row_finish(E.gu_bits, rows + r * step, ns, isum + j * 4 * ns, xd + t * (D / kSub), xs + t * (D / kSub));
                }
            }
        }
    }

    void activate(const Expert& E) noexcept {
        const int F = c.inter, g = F / kSub;
        for (int i = E.first_pair; i < E.first_pair + E.n_pairs; ++i) {
            float* a = ea + static_cast<size_t>(i) * F;
            situ_act(gu + static_cast<size_t>(i) * 2 * F, a, F, c.situ_beta, c.situ_lb);
            if (E.dn_bits == 0) continue;
            div_by_fp16(a, E.body, F);
            int8_t* q = eq + static_cast<size_t>(i) * 2 * F;
            float *d = ead + static_cast<size_t>(i) * 2 * g, *s = eas + static_cast<size_t>(i) * 2 * g;
            quantize8_planar(a, F, q, d, s);
            std::memcpy(q + F, q, static_cast<size_t>(F));             // the file packs two rows into one run of super-blocks
            std::memcpy(d + g, d, static_cast<size_t>(g) * 4);
            std::memcpy(s + g, s, static_cast<size_t>(g) * 4);
        }
    }

    // row pairs [p0, p1) of the down projection
    void down_rows(const Expert& E, int p0, int p1) noexcept {
        const int D = c.hidden, F = c.inter, ns = 2 * F / kSuper, g = 2 * F / kSub;
        const auto& ik = int_kernels();
        if (E.dn_bits == 0) {
            float h[4];
            std::memcpy(h, E.body, 16);
            const uint8_t *nib = E.body + E.dn_off, *sc = nib + static_cast<size_t>(D) * (F / 2);
            alignas(64) float w[1152];
            for (int r = 2 * p0; r < 2 * p1; ++r) {
                sf4_row(nib + static_cast<size_t>(r) * (F / 2), sc + static_cast<size_t>(r) * (F / 16), h[2] / h[3], w, F);
                for (int i = E.first_pair; i < E.first_pair + E.n_pairs; ++i) ey[static_cast<size_t>(i) * D + r] = dot_f32(w, ea + static_cast<size_t>(i) * F, F);
            }
            return;
        }
        const size_t step = static_cast<size_t>(ns) * super_bytes(E.dn_bits);
        const uint8_t* rows = E.body + E.dn_off;
        int32_t isum[8 * 36];
        alignas(64) uint8_t planes[2304];
        for (int p = p0; p < p1; ++p) {
            if (E.n_pairs == 1) {
                const size_t i = static_cast<size_t>(E.first_pair);
                ik.sk_isum(E.dn_bits, rows + p * step, ns, eq + i * 2 * F, isum);
                sk_pair_finish(E.dn_bits, rows + p * step, ns, isum, ead + i * g, eas + i * g, ey + i * D + 2 * p);
                continue;
            }
            ik.sk_unpack(E.dn_bits, rows + p * step, ns, planes);
            for (int i0 = 0; i0 < E.n_pairs; i0 += 8) {
                const int m = std::min(8, E.n_pairs - i0);
                const int8_t* x[8];
                for (int j = 0; j < m; ++j) x[j] = eq + static_cast<size_t>(E.first_pair + i0 + j) * 2 * F;
                ik.planes_isum(planes, ns, x, m, isum);
                for (int j = 0; j < m; ++j) {
                    const size_t i = static_cast<size_t>(E.first_pair + i0 + j);
                    sk_pair_finish(E.dn_bits, rows + p * step, ns, isum + j * 4 * ns, ead + i * g, eas + i * g, ey + i * D + 2 * p);
                }
            }
        }
    }

    void run_experts(const std::vector<Expert>& group) {
        const int n = static_cast<int>(group.size()), gc = 64, ng = 2 * c.inter / gc, nd = c.hidden / 2 / gc;
        if (n == 0) return;
        std::vector<std::atomic<int>> left(group.size());
        for (auto& l : left) l.store(ng, std::memory_order_relaxed);
        pool->run(n * ng, 1, [&](int b, int e, int) {
            for (int k = b; k < e; ++k) {
                const Expert& E = group[static_cast<size_t>(k / ng)];
                gate_up_rows(E, k % ng * gc, (k % ng + 1) * gc);
                if (left[static_cast<size_t>(k / ng)].fetch_sub(1, std::memory_order_acq_rel) == 1) activate(E);
            }
        });
        pool->run(n * nd, 1, [&](int b, int e, int) {
            for (int k = b; k < e; ++k) down_rows(group[static_cast<size_t>(k / nd)], k % nd * gc, (k % nd + 1) * gc);
        });
    }

    // router and experts for the normalised input in act[0].f / xq: ey[pair], pair_w and tok_pair
    void mixture(const Layer& L, int ip, int B) {
        const int E = c.n_experts, K = c.top_k;
        pool->run(E / 16, 1, [&](int b, int e, int) { mat_rows(L.router, act[0], B, b * 16, e * 16, router, E); });
        std::vector<int> count(static_cast<size_t>(E), 0), top(static_cast<size_t>(B) * K);
        std::vector<float> topw(top.size());
        for (int t = 0; t < B; ++t) {
            alignas(16) float p[256];
            const float* z = router + static_cast<size_t>(t) * E;
            sigmoid_vec(z, p, E);
            int* id = top.data() + static_cast<size_t>(t) * K;
            float best[16];
            top_experts(p, L.router_bias.data(), E, K, id, best);
            float sum = 0.0f;
            for (int i = 0; i < K; ++i) sum += p[id[i]];
            const float k = c.route_scale / (sum + 1e-20f);
            for (int i = 0; i < K; ++i) { topw[static_cast<size_t>(t) * K + i] = p[id[i]] * k; ++count[static_cast<size_t>(id[i])]; }
        }
        lap(times.router);
        // pairs (expert, token), experts ascending: the order in which Strata adds them up
        std::vector<int> first(static_cast<size_t>(E) + 1, 0), fill;
        for (int x = 0; x < E; ++x) first[static_cast<size_t>(x) + 1] = first[static_cast<size_t>(x)] + count[static_cast<size_t>(x)];
        fill.assign(first.begin(), first.end() - 1);
        for (int t = 0; t < B; ++t)
            for (int i = 0; i < K; ++i) {
                const size_t at = static_cast<size_t>(t) * K + i;
                const int pr = fill[static_cast<size_t>(top[at])]++;
                pair_tok[static_cast<size_t>(pr)] = t;
                pair_w[static_cast<size_t>(pr)] = topw[at];
                tok_pair[at] = pr;
            }
        for (int t = 0; t < B; ++t) std::sort(tok_pair.begin() + static_cast<ptrdiff_t>(t) * K, tok_pair.begin() + static_cast<ptrdiff_t>(t + 1) * K);

        std::vector<int> ids, weight, ready, missing;
        for (int x = 0; x < E; ++x)
            if (count[static_cast<size_t>(x)] > 0) { ids.push_back(file.dir_index_of[static_cast<size_t>(ip * E + x)]); weight.push_back(count[static_cast<size_t>(x)]); }
        cache.begin_use(ids.data(), weight.data(), static_cast<int>(ids.size()), ready, missing);
        const auto& dir = file.expert_directory();
        std::vector<Expert> group;
        for (;;) {
            group.clear();
            for (int i : ready) {
                const auto& en = dir[static_cast<size_t>(i)];
                group.push_back({cache.body(i), bits_of(en.gu_code_id), bits_of(en.dn_code_id), en.dn_offset, first[en.expert_id], count[en.expert_id]});
            }
            run_experts(group);
            lap(times.experts);
            if (missing.empty()) break;
            cache.wait_some(missing, ready);
            lap(times.stall);
        }
    }

    // ---- look-ahead ----

    // Which experts will the next visits want?  The state in front of this visit's experts, sent through the next layer's own mix, norm
    // and router, names about 74 % of the experts of the next visit and 65 % of the one after it (the raw state alone, as in Strata's
    // look-ahead, about 35 %).  Those that are not in RAM are read while this visit is still computing.
    void look_ahead(int ip, int visit, int B) {
        const int D = c.hidden, E = c.n_experts, far = B == 1 ? 2 : 1;
        if (cache.complete()) return;
        guessed.clear();
        std::vector<float> unused(static_cast<size_t>(E));                   // probability that no token wants the expert
        std::vector<int> order;
        for (int a = 1; a <= far && visit + a < c.n_visits; ++a) {
            const int nip = c.visit_to_phys[static_cast<size_t>(visit + a)];
            const Layer& N = layers[static_cast<size_t>(nip)];
            const bool again = nip <= ip;                                   // the next round starts from the prelude
            const float* from = again ? prelude : cur;
            const size_t n_blocks = again ? n_prelude : blocks.size();
            pool->run(B, token_grain(B), [&](int b, int e, int) {
                const float* s[16];
                alignas(64) float n1[2304], mix[2304];
                for (int t = b; t < e; ++t) {
                    const size_t o = static_cast<size_t>(t) * D;
                    rms_norm(from + o, nullptr, n1, D, c.rms_eps);
                    int n = 0;
                    for (size_t k = 0; k < n_blocks; ++k) s[n++] = blocks[k] + o;
                    s[n++] = n1;
                    attn_res_mix(s, n, N.mlp_query.data(), 1, D, mix);
                    rms_norm(mix, N.mlp_norm.data(), act[1].f + o, D, c.rms_eps);
                }
            });
            pool->run(E / 16, 1, [&](int b, int e, int) { mat_rows(N.router, act[1], B, b * 16, e * 16, router, E); });
            // How sure is a guess?  Measured on real text: 20 % right at the edge between chosen and not chosen, half of them 0.05 above
            // it, 90 % 0.15 above it; two visits ahead a little less.  Only what is more likely needed than not is read.
            const float a0 = a == 1 ? -1.2f : -1.7f, a1 = a == 1 ? 22.0f : 19.0f;
            std::fill(unused.begin(), unused.end(), 1.0f);
            for (int t = 0; t < B; ++t) {
                alignas(16) float p[256];
                float best[16];
                int id[16];
                const int K = c.top_k, wide = std::min({K + 4, 16, E});
                sigmoid_vec(router + static_cast<size_t>(t) * E, p, E);
                top_experts(p, N.router_bias.data(), E, wide, id, best);
                const float edge = wide > K ? 0.5f * (best[K - 1] + best[K]) : best[K - 1];
                for (int i = 0; i < wide; ++i) unused[static_cast<size_t>(id[i])] *= 1.0f - 1.0f / (1.0f + std::exp(-(a0 + a1 * (best[i] - edge))));
            }
            order.clear();
            for (int x = 0; x < E; ++x) if (unused[static_cast<size_t>(x)] < 0.5f) order.push_back(x);
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return unused[static_cast<size_t>(x)] < unused[static_cast<size_t>(y)]; });
            for (int x : order) guessed.push_back(file.dir_index_of[static_cast<size_t>(nip * E + x)]);
        }
        cache.hint(guessed.data(), static_cast<int>(guessed.size()));
    }

    // the k experts with the largest p + bias, best first; the lower id wins a tie
    static void top_experts(const float* p, const float* bias, int E, int k, int* id, float* best) noexcept {
        int n = 0;
        for (int x = 0; x < E; ++x) {
            const float s = p[x] + bias[x];
            if (n == k && !(s > best[k - 1])) continue;
            int i = n < k ? n++ : k - 1;
            for (; i > 0 && s > best[i - 1]; --i) { best[i] = best[i - 1]; id[i] = id[i - 1]; }
            best[i] = s;
            id[i] = x;
        }
    }

    // ---- one layer visit ----

    std::vector<int> guessed;
    size_t n_prelude = 0;
    std::vector<float*> blocks, bank, free_blocks;
    float* bank_out = nullptr;

    float* take_block() {
        float* b = free_blocks.back();
        free_blocks.pop_back();
        return b;
    }

    void visit_layer(int ip, int visit, bool looped, int B, int pos0) {
        const Layer& L = layers[static_cast<size_t>(ip)];
        const int D = c.hidden, n_in = L.swa ? 1 : 3, grain = token_grain(B);
        const float eps = c.rms_eps;
        // the input: a mix of the earlier blocks, and for the second and third round through the core messages from the round before
        pool->run(B, grain, [&](int b, int e, int) {
            const float* s[16];
            alignas(64) float mix[3 * 2304];
            for (int t = b; t < e; ++t) {
                const size_t o = static_cast<size_t>(t) * D;
                rms_norm(cur + o, nullptr, cur_n + o, D, eps);
                if (ip == 0) {
                    std::memcpy(in[0] + o, cur + o, static_cast<size_t>(D) * 4);
                    if (n_in == 3) { std::memcpy(in[1] + o, cur + o, static_cast<size_t>(D) * 4); std::memcpy(in[2] + o, cur + o, static_cast<size_t>(D) * 4); }
                } else {
                    int n = 0;
                    for (const float* k : blocks) s[n++] = k + o;
                    s[n++] = cur_n + o;
                    attn_res_mix(s, n, L.attn_query.data(), n_in, D, mix);
                    for (int j = 0; j < n_in; ++j) std::memcpy(in[j] + o, mix + static_cast<size_t>(j) * D, static_cast<size_t>(D) * 4);
                }
                if (looped) {
                    int n = 0;
                    for (const float* k : bank) s[n++] = k + o;
                    s[n++] = bank_out + o;
                    attn_res_mix(s, n, L.msg_query.data(), 4, D, msg + 4 * o);
                    for (int j = 0; j < 4; ++j) rms_norm(msg + 4 * o + static_cast<size_t>(j) * D, nullptr, msg_n + 4 * o + static_cast<size_t>(j) * D, D, eps);
                    for (int j = 0; j < n_in; ++j) rms_norm(in[j] + o, nullptr, in_n[j] + o, D, eps);
                }
            }
        });
        lap(times.mix);
        const float* src[3] = {in[0], in[n_in == 3 ? 1 : 0], in[n_in == 3 ? 2 : 0]};
        if (looped) {
            const float* xn[3] = {in_n[0], in_n[n_in == 3 ? 1 : 0], in_n[n_in == 3 ? 2 : 0]};
            control(L, 0, 3, B, src, xn);
            for (int j = 0; j < 3; ++j) src[j] = ctl_out[j];
            lap(times.control);
        }
        const int n_act = (L.swa && !looped) ? 1 : 3;
        const int via[3] = {0, n_act == 3 ? 1 : 0, n_act == 3 ? 2 : 0};
        pool->run(B, grain, [&](int b, int e, int) {
            for (int t = b; t < e; ++t)
                for (int j = 0; j < n_act; ++j) {
                    const size_t o = static_cast<size_t>(t) * D;
                    rms_norm(src[j] + o, L.norm[j].data(), act[j].f + o, D, eps);
                    quantize15(act[j].f + o, D, act[j].hi + o, act[j].lo + o, act[j].scale + t);
                }
        });
        const int qd = c.n_head * c.head_dim, kd = c.n_kv * c.head_dim;
        struct Job { const Mat* m; int a; float* out; int stride; };
        const Job jobs[8] = {{&L.q, 0, fq, qd}, {&L.gate, 0, fgate, qd}, {&L.k, via[1], fk, kd}, {&L.v, via[2], fv, kd}, {&L.r, 0, fr, c.n_head * c.d_rel},
                             {&L.sink, 0, fsink, c.n_head}, {&L.k_taps, via[1], ktap, c.n_kv * 4}, {&L.v_taps, via[2], vtap, c.n_kv * 4}};
        const auto& tasks = project_tasks[L.swa ? 0 : 1];
        pool->run(static_cast<int>(tasks.size()), 1, [&](int b, int e, int) {
            for (int k = b; k < e; ++k) {
                const RowTask& r = tasks[static_cast<size_t>(k)];
                mat_rows(*jobs[r.job].m, act[jobs[r.job].a], B, r.r0, r.r1, jobs[r.job].out, jobs[r.job].stride);
            }
        });
        lap(times.project);
        attention(L, visit, B, pos0);
        lap(times.attention);
        pool->run(B, grain, [&](int b, int e, int) {
            for (int t = b; t < e; ++t) quantize15(attn + static_cast<size_t>(t) * qd, qd, act_o.hi + static_cast<size_t>(t) * qd, act_o.lo + static_cast<size_t>(t) * qd, act_o.scale + t);
        });
        pool->run(D / kRowChunk, 1, [&](int b, int e, int) { mat_rows(L.o, act_o, B, b * kRowChunk, e * kRowChunk, o_out, D); });
        lap(times.output);

        const bool push = ip % c.block_size == 0;
        if (push) {
            blocks.push_back(cur_n);                                    // the normalised input of this layer becomes a block
            cur_n = take_block();
        }
        pool->run(B, grain, [&](int b, int e, int) {
            std::vector<float> a(static_cast<size_t>(e - b) * D);
            conv_tokens(st(state, visit, 2), o_out, D, b, e, L.a_conv, nullptr, 0, D, a.data() - static_cast<ptrdiff_t>(b) * D);
            const float* s[16];
            for (int t = b; t < e; ++t) {
                const size_t o = static_cast<size_t>(t) * D;
                const float* at = a.data() + static_cast<size_t>(t - b) * D;
                if (push) std::memcpy(cur + o, at, static_cast<size_t>(D) * 4);
                else add_vec(cur + o, at, cur + o, D);
                rms_norm(cur + o, nullptr, cur_n + o, D, eps);
                int n = 0;
                for (const float* k : blocks) s[n++] = k + o;
                s[n++] = cur_n + o;
                attn_res_mix(s, n, L.mlp_query.data(), 1, D, mlp_in + o);
                if (looped) rms_norm(mlp_in + o, nullptr, in_n[0] + o, D, eps);
            }
        });
        next_hist(st(state, visit, 2), o_out, D, B, st(next_state, visit, 2));
        look_ahead(ip, visit, B);
        lap(times.mix);
        const float* x = mlp_in;
        if (looped) {
            const float* xn = in_n[0];
            control(L, 3, 4, B, &x, &xn);
            x = ctl_out[3];
            lap(times.control);
        }
        pool->run(B, grain, [&](int b, int e, int) {
            for (int t = b; t < e; ++t) {
                const size_t o = static_cast<size_t>(t) * D;
                rms_norm(x + o, L.mlp_norm.data(), act[0].f + o, D, eps);
                quantize8_planar(act[0].f + o, D, xq + o, xd + o / kSub, xs + o / kSub);
            }
        });
        mixture(L, ip, B);
        pool->run(B, grain, [&](int b, int e, int) {                    // o_out is free again: it takes the sum over the experts
            for (int t = b; t < e; ++t) {
                float* y = o_out + static_cast<size_t>(t) * D;
                std::memset(y, 0, static_cast<size_t>(D) * 4);
                for (int i = 0; i < c.top_k; ++i) {
                    const size_t pr = static_cast<size_t>(tok_pair[static_cast<size_t>(t) * c.top_k + i]);
                    axpy(y, pair_w[pr], ey + pr * D, D);
                }
            }
        });
        pool->run(B, grain, [&](int b, int e, int) {
            std::vector<float> a(static_cast<size_t>(e - b) * D);
            conv_tokens(st(state, visit, 3), o_out, D, b, e, L.m_conv, nullptr, 0, D, a.data() - static_cast<ptrdiff_t>(b) * D);
            for (int t = b; t < e; ++t) add_vec(cur + static_cast<size_t>(t) * D, a.data() + static_cast<size_t>(t - b) * D, cur + static_cast<size_t>(t) * D, D);
        });
        next_hist(st(state, visit, 3), o_out, D, B, st(next_state, visit, 3));
        lap(times.mix);
    }

    // ---- the whole model ----

    bool forward(const int32_t* tok, int B, Want want, float* logits, std::string& err) {
        const int D = c.hidden, pos0 = len;
        if (B < 1 || B > opt.max_batch) { err = "bad chunk size"; return false; }
        if (len + B > opt.max_context) { err = "the context is full"; return false; }
        for (int t = 0; t < B; ++t) if (tok[t] < 0 || tok[t] >= c.vocab_padded) { err = "token out of range"; return false; }
        t_last = Clock::now();
        pool->run(B, 4, [&](int b, int e, int) {
            alignas(64) float raw[2304];
            for (int t = b; t < e; ++t) {
                i8_to_f32(embed.q + static_cast<size_t>(tok[t]) * D, embed.scale[tok[t]], raw, D);
                rms_norm(raw, embed_norm.data(), cur + static_cast<size_t>(t) * D, D, c.rms_eps);
            }
        });
        blocks.clear();
        bank.clear();
        free_blocks = block_bufs;                                       // cur_n moves through these buffers: nothing of the last chunk is in use any more
        cur_n = take_block();
        bank_out = take_block();
        int visit = 0;
        auto stopped = [&] {
            if (!stop.load(std::memory_order_relaxed)) return false;
            err = "stopped";
            return true;
        };
        for (int ip = 0; ip < c.core_start; ++ip) {
            if (stopped()) return false;
            visit_layer(ip, visit++, false, B, pos0);
        }
        std::memcpy(prelude, cur, static_cast<size_t>(B) * D * 4);
        n_prelude = blocks.size();                                      // (the look-ahead uses the prelude only from here on: no visit before goes back)
        for (int pass = 0; pass < c.num_passes; ++pass) {
            if (pass > 0) {
                // what the last round has produced becomes the bank of messages, then the core starts again from the prelude
                for (float* b : bank) free_blocks.push_back(b);
                bank.assign(blocks.begin() + static_cast<ptrdiff_t>(n_prelude) + 1, blocks.end());
                free_blocks.push_back(blocks[n_prelude]);
                blocks.resize(n_prelude);
                for (int t = 0; t < B; ++t) rms_norm(cur + static_cast<size_t>(t) * D, nullptr, bank_out + static_cast<size_t>(t) * D, D, c.rms_eps);
                std::memcpy(cur, prelude, static_cast<size_t>(B) * D * 4);
            }
            for (int ip = c.core_start; ip < c.core_end; ++ip) {
                if (stopped()) return false;
                visit_layer(ip, visit++, pass > 0, B, pos0);
            }
        }
        for (int ip = c.core_end; ip < c.n_phys; ++ip) {
            if (stopped()) return false;
            visit_layer(ip, visit++, false, B, pos0);
        }
        if (want != Want::None && logits) output(B, want == Want::All ? 0 : B - 1, logits);
        // only now does the context change
        std::swap(state, next_state);
        len += B;
        note_reserved();
        return true;
    }

    // logits of tokens [t0, B)
    void output(int B, int t0, float* logits) {
        const int D = c.hidden, ns = D / kSuper, g = D / kSub, V = c.vocab_unpadded, n = B - t0;
        const float inv_eps = c.rms_eps;
        std::vector<float> scale(static_cast<size_t>(n));
        std::vector<int8_t> hi(static_cast<size_t>(n) * D), lo(hi.size());
        std::vector<int32_t> sums(static_cast<size_t>(n) * g);
        pool->run(n, 1, [&](int b, int e, int) {
            const float* s[16];
            alignas(64) float h[2304], x[2304];
            for (int i = b; i < e; ++i) {
                const size_t o = static_cast<size_t>(t0 + i) * D;
                rms_norm(cur + o, nullptr, cur_n + o, D, inv_eps);
                int k = 0;
                for (const float* bl : blocks) s[k++] = bl + o;
                s[k++] = cur_n + o;
                attn_res_mix(s, k, out_query.data(), 1, D, h);
                rms_norm(h, out_norm.data(), x, D, inv_eps);
                quantize15_planar(x, D, hi.data() + static_cast<size_t>(i) * D, lo.data() + static_cast<size_t>(i) * D, sums.data() + static_cast<size_t>(i) * g, &scale[static_cast<size_t>(i)]);
            }
        });
        lap(times.mix);
        const size_t step = static_cast<size_t>(ns) * super_bytes(unembed_bits);
        const auto& ik = int_kernels();
        pool->run(V, 64, [&](int b, int e, int) {
            alignas(64) uint8_t planes[2304];
            int32_t isum[8 * 36];
            for (int v = b; v < e; ++v) {
                const uint8_t* row = unembed + static_cast<size_t>(v) * step;
                ik.sk_unpack(unembed_bits, row, ns, planes);
                for (int i = 0; i < n; i += 4) {
                    const int m = std::min(4, n - i);
                    const int8_t* x[8];
                    for (int j = 0; j < m; ++j) {
                        x[2 * j] = hi.data() + static_cast<size_t>(i + j) * D;
                        x[2 * j + 1] = lo.data() + static_cast<size_t>(i + j) * D;
                    }
                    ik.planes_isum(planes, ns, x, 2 * m, isum);
                    for (int j = 0; j < m; ++j)
                        logits[static_cast<size_t>(i + j) * V + v] = sk_row_finish15(unembed_bits, row, ns, isum + 2 * j * g, isum + (2 * j + 1) * g, sums.data() + static_cast<size_t>(i + j) * g, scale[static_cast<size_t>(i + j)]);
                }
            }
            for (int i = 0; i < n; ++i) softcap(logits + static_cast<size_t>(i) * V + b, e - b, c.logit_softcap);
        });
        lap(times.unembed);
    }
};

// ---- the public face ----

Engine::Engine() : p_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::open(const EngineOptions& o, std::string& err, const std::function<void(double)>& progress) {
    std::unique_ptr<Engine> e(new Engine());
    try {
        if (!e->p_->open(o, progress, err)) return nullptr;
    } catch (const std::bad_alloc&) {
        err = "not enough memory";
        return nullptr;
    }
    return e;
}

const InkCfg& Engine::cfg() const noexcept { return p_->c; }
const std::string& Engine::chat_template() const noexcept { return p_->file.m.chat_template; }
int Engine::vocab() const noexcept { return p_->c.vocab_unpadded; }
int Engine::length() const noexcept { return p_->len; }
int Engine::max_context() const noexcept { return p_->opt.max_context; }
int Engine::max_batch() const noexcept { return p_->opt.max_batch; }

bool Engine::forward(const int32_t* tokens, int n, Want want, float* logits, std::string& err) { return p_->forward(tokens, n, want, logits, err); }

bool Engine::feed(const int32_t* tokens, int n, float* logits, std::string& err, const std::function<bool(int)>& progress) {
    if (p_->len + n > p_->opt.max_context) { err = "the context is full"; return false; }
    for (int done = 0; done < n;) {
        const int m = std::min(n - done, p_->opt.max_batch);
        const bool last = done + m == n;
        if (!p_->forward(tokens + done, m, last && logits ? Want::Last : Want::None, last ? logits : nullptr, err)) return false;
        done += m;
        if (progress && !progress(done) && done < n) { err = "stopped"; return false; }
    }
    if (n > 8) p_->scratch.give_back();                       // a long chunk leaves up to 130 MB of scratch behind
    return true;
}

bool Engine::refresh(std::string& err) {
    p_->cache.recheck();
    return p_->load_hot({}, err);
}
int64_t Engine::hot_bytes() const noexcept {
    int64_t n = 0;
    for (const auto& h : p_->hot) n += h.bytes;
    return n;
}

void Engine::clear() { p_->clear(); }
void Engine::mark() { p_->mark(); }
int Engine::marked() const noexcept { return p_->mark_len; }
bool Engine::rewind() { return p_->rewind(); }
void Engine::request_stop() noexcept { p_->stop.store(true, std::memory_order_relaxed); }
void Engine::clear_stop() noexcept { p_->stop.store(false, std::memory_order_relaxed); }
bool Engine::stop_requested() const noexcept { return p_->stop.load(std::memory_order_relaxed); }
void Engine::set_threads(int n) { p_->pool->set_active(n > 0 ? n : default_threads()); }
int Engine::threads() const noexcept { return p_->pool->active(); }
int Engine::max_threads() const noexcept { return p_->pool->size(); }
ExpertCache& Engine::cache() noexcept { return p_->cache; }
PhaseTimes Engine::times() const noexcept { return p_->times; }
void Engine::reset_times() noexcept { p_->times = {}; }

}  // namespace ink2::tab
