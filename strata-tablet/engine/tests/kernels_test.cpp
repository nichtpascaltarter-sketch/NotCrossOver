// kernels_test.cpp - checks the tablet kernels against plain C++ and against Strata's own reference functions, and prints a hash
// of every float result so that the x86 and the ARM build can be compared bit for bit.
// MIT License - part of the Strata tablet port.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/tablet/kernels.h"
#include "strata/quant/sk_codecs.hpp"

using namespace ink2::tab;
namespace sk = strata::quant::sk;

static int g_fail = 0, g_checks = 0;
static uint64_t g_hash = 1469598103934665603ull;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_fail; if (g_fail < 40) { std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static void hash_bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { g_hash ^= b[i]; g_hash *= 1099511628211ull; }
}
static void hash_f(const float* p, size_t n) { hash_bytes(p, 4 * n); }
static uint64_t take_hash() { const uint64_t h = g_hash; g_hash = 1469598103934665603ull; return h; }

// deterministic numbers, the same on every platform (std::normal_distribution is not)
struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    uint32_t u32() { return static_cast<uint32_t>(g() >> 32); }
    float uni() { return static_cast<float>(u32() >> 8) * (1.0f / 16777216.0f); }
    float sym(float a) { return (2.0f * uni() - 1.0f) * a; }
    float bell(float a) { return (uni() + uni() + uni() + uni() - 2.0f) * a; }
};

static float ref_bf16(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static float ref_fp16(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? INFINITY : std::ldexp(static_cast<float>(1024 + m), e - 25);
    return s ? -v : v;
}

static void test_int_kernels(const IntKernels& k) {
    const IntKernels& r = int_kernels_generic();
    Rng g(1);
    const int K = 2304;
    std::vector<int8_t> w(K), hi(K), lo(K);
    for (int it = 0; it < 200; ++it) {
        for (int i = 0; i < K; ++i) {
            w[i] = static_cast<int8_t>(static_cast<int>(g.u32() % 255) - 127);
            hi[i] = static_cast<int8_t>(static_cast<int>(g.u32() % 255) - 127);
            lo[i] = static_cast<int8_t>(g.u32() % 128);
        }
        if (it == 0) { std::fill(w.begin(), w.end(), int8_t(-127)); std::fill(hi.begin(), hi.end(), int8_t(-127)); std::fill(lo.begin(), lo.end(), int8_t(127)); }
        if (it == 1) { std::fill(w.begin(), w.end(), int8_t(-128)); std::fill(hi.begin(), hi.end(), int8_t(127)); std::fill(lo.begin(), lo.end(), int8_t(127)); }
        const int n = it % 3 == 0 ? K : 64 * (1 + static_cast<int>(g.u32() % 36));
        int32_t a[2], b[2];
        k.q8_dot2(w.data(), hi.data(), lo.data(), n, a);
        r.q8_dot2(w.data(), hi.data(), lo.data(), n, b);
        CHECK(a[0] == b[0] && a[1] == b[1], "%s q8_dot2 n=%d: %d %d vs %d %d", k.name, n, a[0], a[1], b[0], b[1]);
        hash_bytes(a, 8);
    }
    for (int bits = 2; bits <= 6; ++bits) {
        for (int it = 0; it < 60; ++it) {
            const int ns = it % 2 ? 9 : 1 + static_cast<int>(g.u32() % 9);
            std::vector<uint8_t> row(static_cast<size_t>(ns) * super_bytes(bits));
            for (auto& b : row) b = it == 0 ? 0xFF : static_cast<uint8_t>(g.u32());
            std::vector<int8_t> x(static_cast<size_t>(ns) * kSuper * 3), xp(x.size());
            for (auto& v : x) v = it == 0 ? int8_t(-127) : static_cast<int8_t>(static_cast<int>(g.u32() % 255) - 127);
            k.to_planar(x.data(), xp.data(), static_cast<int>(x.size()));
            std::vector<int8_t> xr(x.size());
            r.to_planar(x.data(), xr.data(), static_cast<int>(x.size()));
            CHECK(xp == xr, "%s to_planar", k.name);
            std::vector<int32_t> a(4 * ns), b(4 * ns);
            k.sk_isum(bits, row.data(), ns, xp.data(), a.data());
            r.sk_isum(bits, row.data(), ns, xp.data(), b.data());
            CHECK(a == b, "%s sk_isum bits=%d ns=%d", k.name, bits, ns);
            std::vector<uint8_t> pa(static_cast<size_t>(ns) * kSuper), pb(pa.size());
            k.sk_unpack(bits, row.data(), ns, pa.data());
            r.sk_unpack(bits, row.data(), ns, pb.data());
            CHECK(pa == pb, "%s sk_unpack bits=%d", k.name, bits);
            const int8_t* xs[3] = {xp.data(), xp.data() + ns * kSuper, xp.data() + 2 * ns * kSuper};
            std::vector<int32_t> ma(12 * ns), mb(12 * ns);
            k.planes_isum(pa.data(), ns, xs, 3, ma.data());
            r.planes_isum(pa.data(), ns, xs, 3, mb.data());
            CHECK(ma == mb, "%s planes_isum bits=%d", k.name, bits);
            CHECK(std::equal(a.begin(), a.end(), ma.begin()), "%s planes_isum != sk_isum bits=%d", k.name, bits);
            hash_bytes(ma.data(), 4 * ma.size());
        }
    }
}

// one random S_K row with sensible scales
static void random_row(Rng& g, int bits, int ns, std::vector<uint8_t>& row) {
    row.resize(static_cast<size_t>(ns) * super_bytes(bits));
    for (auto& b : row) b = static_cast<uint8_t>(g.u32());
    for (int b = 0; b < ns; ++b) {
        const uint16_t D = static_cast<uint16_t>(0x1400 + g.u32() % 0x0C00);      // about 0.001 .. 0.008
        std::memcpy(row.data() + b * super_bytes(bits), &D, 2);
    }
}

static void test_against_strata() {
    Rng g(2);
    const int K = 2304;
    std::vector<float> x(K);
    std::vector<sk::BlockQ8_1_G64> qx(K / 64);
    std::vector<int8_t> qp(K), qr(K), one(K);
    std::vector<float> d(K / 64), s(K / 64);
    std::vector<uint8_t> row;
    std::vector<int32_t> isum(36);
    double worst = 0, worst_pair = 0;
    for (int it = 0; it < 400; ++it) {
        for (auto& v : x) v = g.bell(it % 5 == 0 ? 8.0f : 1.5f);
        if (it % 7 == 0) std::fill(x.begin(), x.begin() + 64, 0.0f);
        sk::quantize_q8_1_g64(x.data(), qx.data(), K);
        quantize8_planar(x.data(), K, qp.data(), d.data(), s.data());
        for (int b = 0; b < K / 64; ++b) {
            int_kernels_generic().to_planar(qx[b].qs, one.data(), 64);
            CHECK(std::memcmp(one.data(), qp.data() + b * 64, 64) == 0, "quantize8 codes differ in block %d", b);
            CHECK(qx[b].d == d[b] && qx[b].s == s[b], "quantize8 scale %g %g sum %g %g", qx[b].d, d[b], qx[b].s, s[b]);
        }
        const int bits = 2 + it % 5;
        const sk::SkCode code = static_cast<sk::SkCode>(bits);
        random_row(g, bits, 9, row);
        int_kernels().sk_isum(bits, row.data(), 9, qp.data(), isum.data());
        const float a = sk_row_finish(bits, row.data(), 9, isum.data(), d.data(), s.data());
        const float b = sk::dot_sk_q8_1_row(row.data(), code, qx.data(), K);
        // exact value from the dequantised weights and activations
        std::vector<float> wr(K);
        sk::dequant_sk_row(row.data(), code, wr.data(), K);
        double e = 0, mag = 0;
        for (int i = 0; i < K; ++i) { const double t = static_cast<double>(wr[i]) * qx[i / 64].qs[i % 64] * qx[i / 64].d; e += t; mag += std::fabs(t); }
        worst = std::max(worst, std::max(std::fabs(a - e), std::fabs(a - static_cast<double>(b))) / mag);
        CHECK(std::fabs(a - e) <= 3e-6 * mag && std::fabs(a - b) <= 3e-6 * mag, "S%d row %g strata %g exact %g", bits, a, b, e);
        // the same nine super-blocks read as a row pair of 1152 weights each
        std::vector<sk::BlockQ8_1_G64> qh(18);
        sk::quantize_q8_1_g64(x.data(), qh.data(), 1152);
        std::vector<int8_t> hp(K);
        std::vector<float> hd(36), hs(36);
        quantize8_planar(x.data(), 1152, hp.data(), hd.data(), hs.data());
        std::memcpy(hp.data() + 1152, hp.data(), 1152);
        std::copy(hd.begin(), hd.begin() + 18, hd.begin() + 18);
        std::copy(hs.begin(), hs.begin() + 18, hs.begin() + 18);
        int_kernels().sk_isum(bits, row.data(), 9, hp.data(), isum.data());
        float pr[2], ref[2];
        sk_pair_finish(bits, row.data(), 9, isum.data(), hd.data(), hs.data(), pr);
        sk::gemv_paired2_sk_q8_1(row.data(), code, qh.data(), ref, 2, 1152);
        for (int h = 0; h < 2; ++h) {
            worst_pair = std::max(worst_pair, std::fabs(static_cast<double>(pr[h]) - ref[h]) / mag);
            CHECK(std::fabs(pr[h] - ref[h]) <= 6e-6 * mag, "S%d pair row %d: %g strata %g", bits, h, pr[h], ref[h]);
        }
        hash_f(&a, 1);
        hash_f(pr, 2);
    }
    std::printf("S_K rows against Strata: largest relative difference %.2g (row), %.2g (pair)\n", worst, worst_pair);
}

static void test_output_head_and_sf4() {
    Rng g(5);
    const int K = 2304;
    std::vector<float> x(K), wr(K), mine(K), ref(K);
    std::vector<int8_t> hi(K), lo(K);
    std::vector<int32_t> sums(36), isum(72);
    std::vector<uint8_t> row, planes(K);
    double worst = 0;
    for (int it = 0; it < 200; ++it) {
        for (auto& v : x) v = g.bell(3.0f);
        const int bits = 2 + it % 5;
        random_row(g, bits, 9, row);
        float sc;
        quantize15_planar(x.data(), K, hi.data(), lo.data(), sums.data(), &sc);
        int_kernels().sk_unpack(bits, row.data(), 9, planes.data());
        const int8_t* xs[2] = {hi.data(), lo.data()};
        int_kernels().planes_isum(planes.data(), 9, xs, 2, isum.data());
        const float y = sk_row_finish15(bits, row.data(), 9, isum.data(), isum.data() + 36, sums.data(), sc);
        sk::dequant_sk_row(row.data(), static_cast<sk::SkCode>(bits), wr.data(), K);
        double e = 0, mag = 0;
        for (int i = 0; i < K; ++i) { e += static_cast<double>(wr[i]) * x[i]; mag += std::fabs(static_cast<double>(wr[i]) * x[i]); }
        worst = std::max(worst, std::fabs(y - e) / mag);
        CHECK(std::fabs(y - e) <= 2e-5 * mag, "S%d with 15 bits: %g exact %g", bits, y, e);
        hash_f(&y, 1);
        std::vector<uint8_t> nib(K / 2), ss(K / 16);
        for (auto& b : nib) b = static_cast<uint8_t>(g.u32());
        for (auto& b : ss) b = static_cast<uint8_t>(it < 2 ? it * 127 : g.u32());
        const float outer = 0.01f + g.uni();
        sf4_row(nib.data(), ss.data(), outer, mine.data(), K);
        sk::dequant_sf4_row(nib.data(), ss.data(), outer, ref.data(), K);
        for (int i = 0; i < K; ++i) CHECK(std::fabs(mine[i] - ref[i]) <= 2e-7f * std::fabs(ref[i]), "sf4 %g %g", mine[i], ref[i]);
        hash_f(mine.data(), K);
    }
    std::printf("output head rows with 15-bit activations: largest relative error %.2g\n", worst);
}

static void test_trunk_rows() {
    Rng g(3);
    const int K = 2304;
    std::vector<float> x(K);
    std::vector<int8_t> hi(K), lo(K), w(K);
    double worst = 0, worst_step = 0;
    for (int it = 0; it < 200; ++it) {
        for (auto& v : x) v = g.bell(2.0f);
        for (auto& v : w) v = static_cast<int8_t>(static_cast<int>(g.u32() % 255) - 127);
        float sc;
        quantize15(x.data(), K, hi.data(), lo.data(), &sc);
        double exact = 0, mag = 0;
        for (int i = 0; i < K; ++i) {
            const double q = (128.0 * hi[i] + lo[i]) * sc;
            // half a step, plus the float rounding of x * (1 / scale) at 16256 steps (2 * 2^-24 * 16256 = 0.002 steps)
            worst_step = std::max(worst_step, std::fabs(q - x[i]) / sc);
            CHECK(std::fabs(q - x[i]) <= 0.503 * sc, "quantize15 error at %d", i);
            CHECK(lo[i] >= 0, "lo sign");
            exact += static_cast<double>(w[i]) * x[i];
            mag += std::fabs(static_cast<double>(w[i]) * x[i]);
        }
        int32_t s2[2];
        int_kernels().q8_dot2(w.data(), hi.data(), lo.data(), K, s2);
        const float y = q8_finish(s2, sc);
        worst = std::max(worst, std::fabs(y - exact) / mag);
        CHECK(std::fabs(y - exact) <= 2e-5 * mag, "q8 row %g exact %g", y, exact);
        hash_f(&y, 1);
    }
    std::printf("Q8 rows with 15-bit activations: largest relative error %.2g, largest rounding error %.5f steps\n", worst, worst_step);
}

template <class F, class R> static double sweep(const char* name, float a, float b, F f, R ref, bool relative) {
    double worst = 0;
    std::vector<float> in(1024), out(1024);
    for (int blk = 0; blk < 512; ++blk) {
        for (int i = 0; i < 1024; ++i) in[i] = a + (b - a) * static_cast<float>(blk * 1024 + i) / (512.0f * 1024.0f);
        f(in.data(), out.data(), 1024);
        for (int i = 0; i < 1024; ++i) {
            const double r = ref(static_cast<double>(in[i]));
            const double e = std::fabs(out[i] - r) / (relative ? std::max(std::fabs(r), 1e-30) : 1.0);
            worst = std::max(worst, e);
        }
        hash_f(out.data(), 1024);
    }
    std::printf("%-8s [%g, %g]: largest %s error %.2g\n", name, a, b, relative ? "relative" : "absolute", worst);
    return worst;
}

static void test_float_kernels() {
    // conversions, every bit pattern
    std::vector<uint16_t> all(65536), back(65536);
    for (int i = 0; i < 65536; ++i) all[i] = static_cast<uint16_t>(i);
    std::vector<float> f(65536);
    bf16_to_f32_vec(all.data(), f.data(), 65536);
    f32_to_bf16_vec(f.data(), back.data(), 65536);
    for (int i = 0; i < 65536; ++i) {
        const float r = ref_bf16(static_cast<uint16_t>(i));
        if (!(r == r) || std::isinf(r)) continue;
        CHECK(std::memcmp(&f[i], &r, 4) == 0 && back[i] == i, "bf16 %04x", i);
    }
    std::vector<uint16_t> fin;
    for (int i = 0; i < 65536; ++i) if (((i >> 10) & 31) != 31) fin.push_back(static_cast<uint16_t>(i));
    while (fin.size() % 16) fin.push_back(0);
    std::vector<float> ff(fin.size(), 0.0f);
    for (size_t i = 0; i < fin.size(); ++i) ff[i] = ref_fp16(fin[i]);
    std::vector<uint16_t> fb(fin.size());
    f32_to_fp16_vec(ff.data(), fb.data(), static_cast<int>(fin.size()));
    CHECK(fb == fin, "fp16 round trip");
    // key_scores with a unit query reads one fp16 number per position: checks the fp16 -> f32 direction
    {
        std::vector<float> q(16, 0.0f), sc(fin.size() / 16);
        float* sp = sc.data();
        for (int j = 0; j < 16; ++j) {
            std::fill(q.begin(), q.end(), 0.0f);
            q[j] = 1.0f;
            key_scores(fin.data(), static_cast<int>(fin.size() / 16), 16, q.data(), 1, 1.0f, &sp);
            for (size_t i = 0; i < sc.size(); ++i) CHECK(sc[i] == ff[16 * i + j], "fp16 load");
        }
    }
    // exp through exp_weights, tanh through softcap(cap 1), sigmoid
    const double e1 = sweep("exp", -60.0f, 0.0f, [](const float* a, float* o, int n) { std::memcpy(o, a, 4 * n); exp_weights(o, n, 0.0f); }, [](double v) { return std::exp(v); }, true);
    const double e2 = sweep("tanh", -10.0f, 10.0f, [](const float* a, float* o, int n) { std::memcpy(o, a, 4 * n); softcap(o, n, 1.0f); }, [](double v) { return std::tanh(v); }, false);
    const double e3 = sweep("sigmoid", -30.0f, 30.0f, [](const float* a, float* o, int n) { sigmoid_vec(a, o, n); }, [](double v) { return 1.0 / (1.0 + std::exp(-v)); }, false);
    CHECK(e1 < 3e-7 && e2 < 3e-7 && e3 < 3e-7, "transcendental accuracy");
}

static void test_model_steps() {
    Rng g(4);
    const int D = 2304;
    auto vec = [&](int n, float a) { std::vector<float> v(n); for (auto& x : v) x = g.bell(a); return v; };
    double worst = 0;
    auto near = [&](const char* what, float a, double b, double scale) {
        worst = std::max(worst, std::fabs(a - b) / scale);
        CHECK(std::fabs(a - b) <= 4e-6 * scale, "%s %g %g", what, a, b);
    };
    const auto x = vec(D, 3.0f), w = vec(D, 1.0f), y = vec(D, 2.0f);
    std::vector<float> o(D);
    {   // rms_norm, l2_clip, dots
        double ss = 0, dot = 0;
        for (int i = 0; i < D; ++i) { ss += static_cast<double>(x[i]) * x[i]; dot += static_cast<double>(x[i]) * y[i]; }
        const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
        rms_norm(x.data(), w.data(), o.data(), D, 1e-6f);
        for (int i = 0; i < D; ++i) near("rms_norm", o[i], x[i] * inv * w[i], 3.0);
        hash_f(o.data(), D);
        near("dot", dot_f32(x.data(), y.data(), D), dot, 5000.0);
        std::vector<uint16_t> b16(D);
        f32_to_bf16_vec(y.data(), b16.data(), D);
        double d2 = 0;
        for (int i = 0; i < D; ++i) d2 += static_cast<double>(ref_bf16(b16[i])) * x[i];
        near("dot_bf16", dot_bf16(b16.data(), x.data(), D), d2, 5000.0);
        l2_clip(x.data(), w.data(), o.data(), 128, 8.0f);
        double n2 = 0;
        for (int i = 0; i < 128; ++i) n2 += std::pow(static_cast<double>(x[i]) * w[i], 2);
        const double fac = std::min(1.0, 8.0 / (std::sqrt(n2) + 1e-6));
        for (int i = 0; i < 128; ++i) near("l2_clip", o[i], static_cast<double>(x[i]) * w[i] * fac, 3.0);
        hash_f(o.data(), 128);
    }
    {   // attn_res_mix
        for (int ns : {1, 2, 5, 9}) {
            std::vector<std::vector<float>> st;
            std::vector<const float*> sp;
            for (int s = 0; s < ns; ++s) { st.push_back(vec(D, 1.7f)); }
            for (auto& s : st) sp.push_back(s.data());
            const auto q = vec(3 * D, 1.0f);
            std::vector<float> out(3 * D);
            attn_res_mix(sp.data(), ns, q.data(), 3, D, out.data());
            for (int k = 0; k < 3; ++k) {
                std::vector<double> sc(ns);
                double mx = -1e30, sum = 0;
                for (int s = 0; s < ns; ++s) {
                    double t = 0;
                    for (int i = 0; i < D; ++i) t += static_cast<double>(st[s][i]) * q[k * D + i];
                    sc[s] = t / std::sqrt(static_cast<double>(D));
                    mx = std::max(mx, sc[s]);
                }
                for (auto& v : sc) { v = std::exp(v - mx); sum += v; }
                for (int i = 0; i < D; ++i) {
                    double t = 0;
                    for (int s = 0; s < ns; ++s) t += sc[s] / sum * st[s][i];
                    near("attn_res_mix", out[k * D + i], t, 10.0);
                }
            }
            hash_f(out.data(), out.size());
        }
    }
    {   // loop controller
        const auto gain = vec(D * 64, 0.05f), forget = vec(D * 64, 0.05f), gate = vec(64, 4.0f);
        loop_control_rows(gain.data(), forget.data(), gate.data(), 64, x.data(), y.data(), o.data(), 0, D);
        for (int d = 0; d < D; ++d) {
            double a = 0, b = 0;
            for (int r = 0; r < 64; ++r) { a += static_cast<double>(gain[d * 64 + r]) * gate[r]; b += static_cast<double>(forget[d * 64 + r]) * gate[r]; }
            near("loop_control", o[d], (1.0 - std::tanh(b)) * x[d] + std::tanh(a) * y[d], 10.0);
        }
        hash_f(o.data(), D);
    }
    {   // short convolution, with and without the per-head taps
        const int C = 1024;
        std::vector<std::vector<float>> h, sw;
        for (int i = 0; i < 4; ++i) { h.push_back(vec(C, 2.0f)); sw.push_back(vec(C, 0.5f)); }
        const float* wp[4] = {sw[0].data(), sw[1].data(), sw[2].data(), sw[3].data()};
        const auto taps = vec(32, 0.5f);
        std::vector<float> out(C);
        for (int dyn = 0; dyn < 2; ++dyn) {
            short_conv(h[0].data(), h[1].data(), h[2].data(), h[3].data(), wp, dyn ? taps.data() : nullptr, dyn ? 128 : C, C, out.data());
            for (int c = 0; c < C; ++c) {
                double acc = 0;
                for (int l = 0; l < 4; ++l) acc += static_cast<double>(h[l][c]) * sw[l][c];
                if (dyn) for (int l = 0; l < 4; ++l) acc += static_cast<double>(h[3 - l][c]) * taps[(c / 128) * 4 + l];
                near("short_conv", out[c], (h[3][c] + acc) * (dyn ? 1.0 / 3.0 : 1.0 / std::sqrt(5.0)), 5.0);
            }
            hash_f(out.data(), C);
        }
    }
    {   // attention pieces: 3 query heads on one key head, odd number of positions
        const int n = 517, dim = 128;
        const auto kf = vec(n * dim, 0.5f), q = vec(3 * dim, 0.5f), rt = vec(16 * 1024, 0.3f), r = vec(16, 1.0f);
        std::vector<uint16_t> k16(n * dim + 8);
        f32_to_fp16_vec(kf.data(), k16.data(), n * dim);
        std::vector<std::vector<float>> s(3, std::vector<float>(n)), ref(3, std::vector<float>(n));
        float* sp[3] = {s[0].data(), s[1].data(), s[2].data()};
        key_scores(k16.data(), n, dim, q.data(), 3, 0.25f, sp);
        const float* tab[16];
        for (int c = 0; c < 16; ++c) tab[c] = rt.data() + c * 1024 + 5;
        std::vector<float> out(3 * dim, 0.0f);
        const float* wp[3] = {sp[0], sp[1], sp[2]};
        for (int h = 0; h < 3; ++h) {
            for (int i = 0; i < n; ++i) {
                double t = 0;
                for (int d = 0; d < dim; ++d) t += static_cast<double>(ref_fp16(k16[i * dim + d])) * q[h * dim + d];
                t *= 0.25;
                near("key_scores", s[h][i], t, 5.0);
                for (int c = 0; c < 16; ++c) t += static_cast<double>(r[c]) * tab[c][i];
                ref[h][i] = static_cast<float>(t);
            }
            add_rel_bias(sp[h], r.data(), tab, 16, n);
            const float top = max_of(sp[h], n, -3.0f);
            double rt2 = -3.0, sum = 0;
            for (int i = 0; i < n; ++i) rt2 = std::max(rt2, static_cast<double>(ref[h][i]));
            near("max_of", top, rt2, 5.0);
            const float sm = exp_weights(sp[h], n, top);
            for (int i = 0; i < n; ++i) { const double e = std::exp(static_cast<double>(ref[h][i]) - rt2); sum += e; near("exp_weights", s[h][i], e, 4.0); ref[h][i] = static_cast<float>(e); }
            near("exp_weights sum", sm, sum, 4.0 * n);
        }
        value_mix(k16.data(), n, dim, wp, 3, out.data());
        for (int h = 0; h < 3; ++h) for (int d = 0; d < dim; ++d) {
            double t = 0;
            for (int i = 0; i < n; ++i) t += static_cast<double>(ref[h][i]) * ref_fp16(k16[i * dim + d]);
            near("value_mix", out[h * dim + d], t, 100.0);
        }
        hash_f(out.data(), out.size());
        const auto gate = vec(3 * dim, 2.0f);
        gate_output(out.data(), 0.37f, gate.data(), 3 * dim);
        hash_f(out.data(), out.size());
    }
    {   // expert activation
        const int F = 1152;
        const auto gu = vec(2 * F, 6.0f);
        std::vector<float> act(F);
        situ_act(gu.data(), act.data(), F, 4.0f, 25.0f);
        for (int j = 0; j < F; ++j) {
            const double gg = gu[2 * j], u = gu[2 * j + 1];
            near("situ", act[j], 4.0 * std::tanh(gg / 4.0) / (1.0 + std::exp(-gg)) * 25.0 * std::tanh(u / 25.0), 40.0);
        }
        std::vector<uint8_t> sc(2 * F);
        for (int j = 0; j < F; ++j) { const uint16_t v = static_cast<uint16_t>(0x3800 + g.u32() % 0x0C00); std::memcpy(sc.data() + 2 * j, &v, 2); }
        auto a2 = act;
        div_by_fp16(a2.data(), sc.data(), F);
        for (int j = 0; j < F; ++j) { uint16_t v; std::memcpy(&v, sc.data() + 2 * j, 2); near("div_by_fp16", a2[j], act[j] / static_cast<double>(ref_fp16(v)), 100.0); }
        hash_f(a2.data(), F);
    }
    std::printf("model steps against double precision: largest scaled difference %.2g\n", worst);
}

int main() {
    std::printf("integer kernels: %s\n", int_kernels().name);
    test_int_kernels(int_kernels_generic());
    const uint64_t h0 = take_hash();
    test_int_kernels(int_kernels());
    const uint64_t h1 = take_hash();
    CHECK(h0 == h1, "integer hash");
    std::printf("hash integer   %016llx\n", static_cast<unsigned long long>(h1));
    test_against_strata();
    std::printf("hash S_K       %016llx\n", static_cast<unsigned long long>(take_hash()));
    test_output_head_and_sf4();
    std::printf("hash head/SF4  %016llx\n", static_cast<unsigned long long>(take_hash()));
    test_trunk_rows();
    std::printf("hash trunk     %016llx\n", static_cast<unsigned long long>(take_hash()));
    test_float_kernels();
    std::printf("hash functions %016llx\n", static_cast<unsigned long long>(take_hash()));
    test_model_steps();
    std::printf("hash steps     %016llx\n", static_cast<unsigned long long>(take_hash()));
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
