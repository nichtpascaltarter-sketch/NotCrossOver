// kernels.cpp - the float part of the kernels (one source for NEON and SSE, see simd4.h) and the choice of the integer kernels.
// MIT License - part of the Strata tablet port.
#include "kernels.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "simd4.h"

namespace ink2::tab {

const IntKernels& int_kernels() noexcept {
    static const IntKernels& chosen = []() -> const IntKernels& {
        const char* e = std::getenv("STRATA_TABLET_ISA");
        const IntKernels* s = (e && std::strcmp(e, "generic") == 0) ? nullptr : int_kernels_simd();
        return s ? *s : int_kernels_generic();
    }();
    return chosen;
}

// ---- activations ----

static float abs_max(const float* x, int n) noexcept {
    f4 a = f4_zero(), b = f4_zero();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        a = f4_max(a, f4_abs(f4_load(x + i)));
        b = f4_max(b, f4_abs(f4_load(x + i + 4)));
    }
    float m = f4_hmax(f4_max(a, b));
    for (; i < n; ++i) m = std::fabs(x[i]) > m ? std::fabs(x[i]) : m;
    return m;
}

void quantize15(const float* x, int n, int8_t* hi, int8_t* lo, float* scale) noexcept {
    const float amax = abs_max(x, n);
    const float sc = amax / 16256.0f;                      // 127 * 128
    const f4 inv = f4_set1(sc > 0.0f ? 1.0f / sc : 0.0f);
    for (int i = 0; i < n; i += 16) {
        const i4 a = f4_to_i4(f4_mul(f4_load(x + i), inv)), b = f4_to_i4(f4_mul(f4_load(x + i + 4), inv));
        const i4 c = f4_to_i4(f4_mul(f4_load(x + i + 8), inv)), d = f4_to_i4(f4_mul(f4_load(x + i + 12), inv));
        i8x16_from_i32(hi + i, i4_sra7(a), i4_sra7(b), i4_sra7(c), i4_sra7(d));
        i8x16_from_i32(lo + i, i4_and127(a), i4_and127(b), i4_and127(c), i4_and127(d));
    }
    *scale = sc;
}

void quantize8_planar(const float* x, int n, int8_t* qp, float* d, float* s) noexcept {
    const auto& ik = int_kernels();
    alignas(64) int8_t q[kSub];
    for (int g = 0; g < n / kSub; ++g) {
        const float* xb = x + g * kSub;
        const float dd = abs_max(xb, kSub) / 127.0f;
        const f4 inv = f4_set1(dd > 0.0f ? 1.0f / dd : 0.0f);
        i4 sum = i4_zero();
        for (int i = 0; i < kSub; i += 16) {
            const i4 a = f4_to_i4(f4_mul(f4_load(xb + i), inv)), b = f4_to_i4(f4_mul(f4_load(xb + i + 4), inv));
            const i4 c = f4_to_i4(f4_mul(f4_load(xb + i + 8), inv)), e = f4_to_i4(f4_mul(f4_load(xb + i + 12), inv));
            sum = i4_add(sum, i4_add(i4_add(a, b), i4_add(c, e)));
            i8x16_from_i32(q + i, a, b, c, e);
        }
        ik.to_planar(q, qp + g * kSub, kSub);
        d[g] = dd;
        s[g] = dd * static_cast<float>(i4_hsum(sum));
    }
}

void quantize15_planar(const float* x, int n, int8_t* hi, int8_t* lo, int32_t* sums, float* scale) noexcept {
    const auto& ik = int_kernels();
    alignas(64) int8_t h[kSub], l[kSub];
    const float sc = abs_max(x, n) / 16256.0f;
    const f4 inv = f4_set1(sc > 0.0f ? 1.0f / sc : 0.0f);
    for (int g = 0; g < n / kSub; ++g) {
        const float* xb = x + g * kSub;
        i4 sum = i4_zero();
        for (int i = 0; i < kSub; i += 16) {
            const i4 a = f4_to_i4(f4_mul(f4_load(xb + i), inv)), b = f4_to_i4(f4_mul(f4_load(xb + i + 4), inv));
            const i4 c = f4_to_i4(f4_mul(f4_load(xb + i + 8), inv)), d = f4_to_i4(f4_mul(f4_load(xb + i + 12), inv));
            sum = i4_add(sum, i4_add(i4_add(a, b), i4_add(c, d)));
            i8x16_from_i32(h + i, i4_sra7(a), i4_sra7(b), i4_sra7(c), i4_sra7(d));
            i8x16_from_i32(l + i, i4_and127(a), i4_and127(b), i4_and127(c), i4_and127(d));
        }
        ik.to_planar(h, hi + g * kSub, kSub);
        ik.to_planar(l, lo + g * kSub, kSub);
        sums[g] = i4_hsum(sum);
    }
    *scale = sc;
}

// ---- rows ----

static inline f4 super_terms(const uint8_t* blk, const int32_t* isum, const float* d, const float* s, f4 half) noexcept {
    const f4 eff = f4_mul(f4_from_u8(blk + 2), f4_mul(f4_dup_fp16(blk), f4_set1(1.0f / 255.0f)));
    const f4 t = f4_fnma(f4_mul(f4_load(d), i4_to_f4(i4_load(isum))), half, f4_load(s));
    return f4_mul(eff, t);
}

float sk_row_finish(int bits, const uint8_t* row, int n_super, const int32_t* isum, const float* d, const float* s) noexcept {
    const int step = super_bytes(bits);
    const f4 half = f4_set1(super_half(bits));
    f4 acc = f4_zero();
    for (int b = 0; b < n_super; ++b) acc = f4_add(acc, super_terms(row + b * step, isum + 4 * b, d + 4 * b, s + 4 * b, half));
    return f4_hsum(acc);
}

void sk_pair_finish(int bits, const uint8_t* row, int n_super, const int32_t* isum, const float* d, const float* s, float out[2]) noexcept {
    const int step = super_bytes(bits);
    const f4 half = f4_set1(super_half(bits));
    f4 a = f4_zero(), b = f4_zero();
    const int mid = n_super / 2;                              // odd number of super-blocks: the middle one holds the end of row 0 and the start of row 1
    for (int i = 0; i < mid; ++i) a = f4_add(a, super_terms(row + i * step, isum + 4 * i, d + 4 * i, s + 4 * i, half));
    int i = mid;
    if (n_super & 1) {
        const f4 t = super_terms(row + i * step, isum + 4 * i, d + 4 * i, s + 4 * i, half);
        a = f4_add(a, f4_low2(t));
        b = f4_add(b, f4_high2(t));
        ++i;
    }
    for (; i < n_super; ++i) b = f4_add(b, super_terms(row + i * step, isum + 4 * i, d + 4 * i, s + 4 * i, half));
    out[0] = f4_hsum(a);
    out[1] = f4_hsum(b);
}

float sk_row_finish15(int bits, const uint8_t* row, int n_super, const int32_t* isum_hi, const int32_t* isum_lo, const int32_t* sums, float scale) noexcept {
    const int step = super_bytes(bits), odd = (1 << bits) - 1;                // 2 * half
    f4 acc = f4_zero();
    alignas(16) int32_t t[4];
    for (int b = 0; b < n_super; ++b) {
        const uint8_t* blk = row + b * step;
        // twice the sub-group value, exact in 32 bits: at most 2 * 64 * 63 * 16256
        for (int g = 0; g < 4; ++g) t[g] = 2 * (128 * isum_hi[4 * b + g] + isum_lo[4 * b + g]) - odd * sums[4 * b + g];
        const f4 eff = f4_mul(f4_from_u8(blk + 2), f4_mul(f4_dup_fp16(blk), f4_set1(1.0f / 255.0f)));
        acc = f4_fma(acc, eff, i4_to_f4(i4_load(t)));
    }
    return f4_hsum(acc) * (0.5f * scale);
}

void sf4_row(const uint8_t* nibbles, const uint8_t* scales, float outer, float* out, int n) noexcept {
    static const int8_t twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    static const struct E4M3 {
        float v[256];
        E4M3() {
            for (int c = 0; c < 256; ++c) {
                const int e = (c & 0x7F) >> 3, m = c & 7;
                float x = e == 0 ? static_cast<float>(m) / 512.0f : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
                if ((c & 0x7F) == 0x7F) x = 0.0f;
                v[c] = (c & 0x80) ? -x : x;
            }
        }
    } e4m3;
    const float half = 0.5f * outer;
    for (int b = 0; b < n / 16; ++b) {
        const f4 k = f4_set1(e4m3.v[scales[b]] * half);
        f4 w[4];
        f16_from_nibbles(nibbles + 8 * b, twice, w);
        for (int j = 0; j < 4; ++j) f4_store(out + 16 * b + 4 * j, f4_mul(w[j], k));
    }
}

float dot_f32(const float* a, const float* b, int n) noexcept {
    f4 s0 = f4_zero(), s1 = f4_zero(), s2 = f4_zero(), s3 = f4_zero();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = f4_fma(s0, f4_load(a + i), f4_load(b + i));
        s1 = f4_fma(s1, f4_load(a + i + 4), f4_load(b + i + 4));
        s2 = f4_fma(s2, f4_load(a + i + 8), f4_load(b + i + 8));
        s3 = f4_fma(s3, f4_load(a + i + 12), f4_load(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = f4_fma(s0, f4_load(a + i), f4_load(b + i));
    float s = f4_hsum(f4_add(f4_add(s0, s1), f4_add(s2, s3)));
    for (; i < n; ++i) s = __builtin_fmaf(a[i], b[i], s);
    return s;
}

float dot_bf16(const uint16_t* w, const float* x, int n) noexcept {
    f4 s0 = f4_zero(), s1 = f4_zero(), s2 = f4_zero(), s3 = f4_zero();
    f4 a, b, c, d;
    for (int i = 0; i + 16 <= n; i += 16) {                   // n is a multiple of 16 for every matrix of the model
        f8_from_bf16(w + i, a, b);
        f8_from_bf16(w + i + 8, c, d);
        s0 = f4_fma(s0, a, f4_load(x + i));
        s1 = f4_fma(s1, b, f4_load(x + i + 4));
        s2 = f4_fma(s2, c, f4_load(x + i + 8));
        s3 = f4_fma(s3, d, f4_load(x + i + 12));
    }
    return f4_hsum(f4_add(f4_add(s0, s1), f4_add(s2, s3)));
}

void i8_to_f32(const int8_t* q, float scale, float* out, int n) noexcept {
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>(q[i]) * scale;
}

// ---- model steps ----

void scale_vec(float* x, float k, int n) noexcept {
    const f4 kk = f4_set1(k);
    for (int i = 0; i < n; i += 4) f4_store(x + i, f4_mul(f4_load(x + i), kk));
}

void add_vec(const float* a, const float* b, float* out, int n) noexcept {
    for (int i = 0; i < n; i += 4) f4_store(out + i, f4_add(f4_load(a + i), f4_load(b + i)));
}

void axpy(float* y, float a, const float* x, int n) noexcept {
    const f4 aa = f4_set1(a);
    for (int i = 0; i < n; i += 4) f4_store(y + i, f4_fma(f4_load(y + i), aa, f4_load(x + i)));
}

void rms_norm(const float* x, const float* w, float* out, int n, float eps) noexcept {
    const float inv = 1.0f / std::sqrt(dot_f32(x, x, n) / static_cast<float>(n) + eps);
    const f4 k = f4_set1(inv);
    if (w) {
        for (int i = 0; i < n; i += 4) f4_store(out + i, f4_mul(f4_mul(f4_load(x + i), k), f4_load(w + i)));
    } else {
        for (int i = 0; i < n; i += 4) f4_store(out + i, f4_mul(f4_load(x + i), k));
    }
}

void l2_clip(const float* x, const float* scale, float* out, int n, float threshold) noexcept {
    if (scale) {
        for (int i = 0; i < n; i += 4) f4_store(out + i, f4_mul(f4_load(x + i), f4_load(scale + i)));
        x = out;
    }
    const float norm = std::sqrt(dot_f32(x, x, n)) + 1e-6f;
    const float f = threshold / norm < 1.0f ? threshold / norm : 1.0f;
    const f4 k = f4_set1(f);
    for (int i = 0; i < n; i += 4) f4_store(out + i, f4_mul(f4_load(x + i), k));
}

void attn_res_mix(const float* const* normed, int n_states, const float* queries, int n_queries, int D, float* out) noexcept {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    alignas(16) float sc[16];
    for (int q = 0; q < n_queries; ++q) {
        const float* qv = queries + static_cast<size_t>(q) * D;
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) {
            sc[s] = dot_f32(normed[s], qv, D) * inv_sqrt_d;
            mx = sc[s] > mx ? sc[s] : mx;
        }
        for (int s = n_states; s < 16; ++s) sc[s] = mx - 200.0f;              // exp() of these lanes is not used
        for (int s = 0; s < n_states; s += 4) f4_store(sc + s, f4_exp(f4_sub(f4_load(sc + s), f4_set1(mx))));
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) sum += sc[s];
        f4 w[16];
        for (int s = 0; s < n_states; ++s) w[s] = f4_set1(sc[s] / sum);
        float* dst = out + static_cast<size_t>(q) * D;
        for (int d = 0; d < D; d += 4) {
            f4 a = f4_mul(w[0], f4_load(normed[0] + d));
            for (int s = 1; s < n_states; ++s) a = f4_fma(a, w[s], f4_load(normed[s] + d));
            f4_store(dst + d, a);
        }
    }
}

void loop_control_rows(const float* gain, const float* forget, const float* gate, int rank, const float* cur, const float* msg,
                       float* out, int d0, int d1) noexcept {
    const f4 one = f4_set1(1.0f);
    for (int d = d0; d < d1; d += 4) {
        f4 g[4], f[4];
        for (int j = 0; j < 4; ++j) {
            const float* wg = gain + static_cast<size_t>(d + j) * rank;
            const float* wf = forget + static_cast<size_t>(d + j) * rank;
            f4 g0 = f4_zero(), g1 = f4_zero(), f0 = f4_zero(), f1 = f4_zero();
            for (int r = 0; r < rank; r += 8) {
                const f4 x0 = f4_load(gate + r), x1 = f4_load(gate + r + 4);
                g0 = f4_fma(g0, f4_load(wg + r), x0);
                g1 = f4_fma(g1, f4_load(wg + r + 4), x1);
                f0 = f4_fma(f0, f4_load(wf + r), x0);
                f1 = f4_fma(f1, f4_load(wf + r + 4), x1);
            }
            g[j] = f4_add(g0, g1);
            f[j] = f4_add(f0, f1);
        }
        const f4 tg = f4_tanh(f4_hsum4(g[0], g[1], g[2], g[3]));
        const f4 tf = f4_tanh(f4_hsum4(f[0], f[1], f[2], f[3]));
        f4_store(out + d, f4_fma(f4_mul(f4_sub(one, tf), f4_load(cur + d)), tg, f4_load(msg + d)));
    }
}

void short_conv(const float* h3, const float* h2, const float* h1, const float* cur, const float* const w[4], const float* taps,
                int head_dim, int n, float* out) noexcept {
    const f4 scale = f4_set1(taps ? (1.0f / 3.0f) : (1.0f / std::sqrt(5.0f)));
    const f4 one = f4_set1(1.0f);
    for (int c0 = 0; c0 < n; c0 += head_dim) {
        const float* dt = taps ? taps + (c0 / head_dim) * 4 : nullptr;
        const f4 t0 = f4_set1(dt ? dt[0] : 0.0f), t1 = f4_set1(dt ? dt[1] : 0.0f);
        const f4 t2 = f4_set1(dt ? dt[2] : 0.0f), t3 = f4_set1(dt ? dt[3] : 0.0f);
        for (int c = c0; c < c0 + head_dim; c += 4) {
            f4 a = f4_mul(f4_load(h3 + c), f4_add(f4_load(w[0] + c), t3));
            a = f4_fma(a, f4_load(h2 + c), f4_add(f4_load(w[1] + c), t2));
            a = f4_fma(a, f4_load(h1 + c), f4_add(f4_load(w[2] + c), t1));
            a = f4_fma(a, f4_load(cur + c), f4_add(f4_add(f4_load(w[3] + c), t0), one));
            f4_store(out + c, f4_mul(a, scale));
        }
    }
}

void f32_to_bf16_vec(const float* x, uint16_t* out, int n) noexcept {
    for (int i = 0; i < n; i += 8) f8_to_bf16(out + i, f4_load(x + i), f4_load(x + i + 4));
}
void bf16_to_f32_vec(const uint16_t* x, float* out, int n) noexcept {
    f4 a, b;
    for (int i = 0; i < n; i += 8) {
        f8_from_bf16(x + i, a, b);
        f4_store(out + i, a);
        f4_store(out + i + 4, b);
    }
}
void bf16_round_trip(const float* x, float* out, int n) noexcept {
    alignas(16) uint16_t t[8];
    f4 a, b;
    for (int i = 0; i < n; i += 8) {
        f8_to_bf16(t, f4_load(x + i), f4_load(x + i + 4));
        f8_from_bf16(t, a, b);
        f4_store(out + i, a);
        f4_store(out + i + 4, b);
    }
}
void f32_to_fp16_vec(const float* x, uint16_t* out, int n) noexcept {
    for (int i = 0; i < n; i += 8) f8_to_fp16(out + i, f4_load(x + i), f4_load(x + i + 4));
}

// ---- attention ----

template <int NQ>
static void key_scores_n(const uint16_t* k, int n, int dim, const float* q, float scale, float* const* s) noexcept {
    for (int i = 0; i < n; ++i) {
        const uint16_t* kp = k + static_cast<size_t>(i) * dim;
        f4 acc[NQ][4];
        for (int h = 0; h < NQ; ++h) for (int j = 0; j < 4; ++j) acc[h][j] = f4_zero();
        for (int d = 0; d < dim; d += 16) {
            f4 v[4];
            f8_from_fp16(kp + d, v[0], v[1]);
            f8_from_fp16(kp + d + 8, v[2], v[3]);
            for (int h = 0; h < NQ; ++h) {
                const float* qh = q + static_cast<size_t>(h) * dim + d;
                for (int j = 0; j < 4; ++j) acc[h][j] = f4_fma(acc[h][j], v[j], f4_load(qh + 4 * j));
            }
        }
        for (int h = 0; h < NQ; ++h) s[h][i] = f4_hsum(f4_add(f4_add(acc[h][0], acc[h][1]), f4_add(acc[h][2], acc[h][3]))) * scale;
    }
}

void key_scores(const uint16_t* k, int n, int dim, const float* q, int nq, float scale, float* const* s) noexcept {
    int h = 0;
    for (; h + 3 <= nq; h += 3) key_scores_n<3>(k, n, dim, q + static_cast<size_t>(h) * dim, scale, s + h);
    for (; h < nq; ++h) key_scores_n<1>(k, n, dim, q + static_cast<size_t>(h) * dim, scale, s + h);
}

template <int NQ>
static void value_mix_n(const uint16_t* v, int n, int dim, const float* const* w, float* out) noexcept {
    for (int d = 0; d < dim; d += 16) {
        f4 acc[NQ][4];
        for (int h = 0; h < NQ; ++h) for (int j = 0; j < 4; ++j) acc[h][j] = f4_load(out + static_cast<size_t>(h) * dim + d + 4 * j);
        for (int i = 0; i < n; ++i) {
            const uint16_t* vp = v + static_cast<size_t>(i) * dim + d;
            f4 x[4];
            f8_from_fp16(vp, x[0], x[1]);
            f8_from_fp16(vp + 8, x[2], x[3]);
            for (int h = 0; h < NQ; ++h) {
                const f4 ww = f4_set1(w[h][i]);
                for (int j = 0; j < 4; ++j) acc[h][j] = f4_fma(acc[h][j], ww, x[j]);
            }
        }
        for (int h = 0; h < NQ; ++h) for (int j = 0; j < 4; ++j) f4_store(out + static_cast<size_t>(h) * dim + d + 4 * j, acc[h][j]);
    }
}

void value_mix(const uint16_t* v, int n, int dim, const float* const* w, int nq, float* out) noexcept {
    int h = 0;
    for (; h + 3 <= nq; h += 3) value_mix_n<3>(v, n, dim, w + h, out + static_cast<size_t>(h) * dim);
    for (; h < nq; ++h) value_mix_n<1>(v, n, dim, w + h, out + static_cast<size_t>(h) * dim);
}

void add_rel_bias(float* s, const float* r, const float* const* table, int n_c, int n) noexcept {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        f4 a0 = f4_zero(), a1 = f4_zero(), a2 = f4_zero(), a3 = f4_zero();
        for (int c = 0; c < n_c; ++c) {
            const f4 rc = f4_set1(r[c]);
            const float* t = table[c] + i;
            a0 = f4_fma(a0, rc, f4_load(t));
            a1 = f4_fma(a1, rc, f4_load(t + 4));
            a2 = f4_fma(a2, rc, f4_load(t + 8));
            a3 = f4_fma(a3, rc, f4_load(t + 12));
        }
        f4_store(s + i, f4_add(f4_load(s + i), a0));
        f4_store(s + i + 4, f4_add(f4_load(s + i + 4), a1));
        f4_store(s + i + 8, f4_add(f4_load(s + i + 8), a2));
        f4_store(s + i + 12, f4_add(f4_load(s + i + 12), a3));
    }
    for (; i < n; ++i) {
        float a = 0.0f;
        for (int c = 0; c < n_c; ++c) a = __builtin_fmaf(r[c], table[c][i], a);
        s[i] += a;
    }
}

float max_of(const float* s, int n, float start) noexcept {
    f4 m = f4_set1(start);
    int i = 0;
    for (; i + 4 <= n; i += 4) m = f4_max(m, f4_load(s + i));
    float r = f4_hmax(m);
    for (; i < n; ++i) r = s[i] > r ? s[i] : r;
    return r;
}

float exp1(float x) noexcept {
    alignas(16) float t[4];
    f4_store(t, f4_exp(f4_set1(x)));
    return t[0];
}

float exp_weights(float* s, int n, float top) noexcept {
    const f4 t = f4_set1(top);
    f4 sum = f4_zero();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const f4 e = f4_exp(f4_sub(f4_load(s + i), t));
        f4_store(s + i, e);
        sum = f4_add(sum, e);
    }
    float r = f4_hsum(sum);
    if (i < n) {
        alignas(16) float tail[4] = {top, top, top, top};
        for (int j = i; j < n; ++j) tail[j - i] = s[j];
        f4_store(tail, f4_exp(f4_sub(f4_load(tail), t)));
        for (int j = i; j < n; ++j) { s[j] = tail[j - i]; r += tail[j - i]; }
    }
    return r;
}

void gate_output(float* o, float inv, const float* gate, int n) noexcept {
    const f4 k = f4_set1(inv);
    for (int i = 0; i < n; i += 4) f4_store(o + i, f4_mul(f4_mul(f4_load(o + i), k), f4_sigmoid(f4_load(gate + i))));
}

// ---- expert activation and output head ----

void situ_act(const float* gu, float* act, int n, float beta, float lb) noexcept {
    const f4 b = f4_set1(beta), ib = f4_set1(1.0f / beta), l = f4_set1(lb), il = f4_set1(1.0f / lb);
    for (int j = 0; j < n; j += 4) {
        f4 g, u;
        f4_uninterleave(f4_load(gu + 2 * j), f4_load(gu + 2 * j + 4), g, u);
        const f4 ga = f4_mul(f4_mul(b, f4_tanh(f4_mul(g, ib))), f4_sigmoid(g));
        const f4 ua = f4_mul(l, f4_tanh(f4_mul(u, il)));
        f4_store(act + j, f4_mul(ga, ua));
    }
}

void div_by_fp16(float* x, const uint8_t* fp16, int n) noexcept {
    const f4 one = f4_set1(1.0f);
    alignas(16) uint16_t h[8];
    f4 a, b;
    for (int j = 0; j < n; j += 8) {
        std::memcpy(h, fp16 + 2 * static_cast<size_t>(j), 16);
        f8_from_fp16(h, a, b);
        f4_store(x + j, f4_mul(f4_load(x + j), f4_div(one, a)));
        f4_store(x + j + 4, f4_mul(f4_load(x + j + 4), f4_div(one, b)));
    }
}

void softcap(float* z, int n, float cap) noexcept {
    const f4 c = f4_set1(cap), ic = f4_set1(1.0f / cap);
    int i = 0;
    for (; i + 4 <= n; i += 4) f4_store(z + i, f4_mul(c, f4_tanh(f4_mul(f4_load(z + i), ic))));
    if (i < n) {
        alignas(16) float t[4] = {0, 0, 0, 0};
        for (int j = i; j < n; ++j) t[j - i] = z[j];
        f4_store(t, f4_mul(c, f4_tanh(f4_mul(f4_load(t), ic))));
        for (int j = i; j < n; ++j) z[j] = t[j - i];
    }
}

void sigmoid_vec(const float* x, float* out, int n) noexcept {
    for (int i = 0; i < n; i += 4) f4_store(out + i, f4_sigmoid(f4_load(x + i)));
}

}  // namespace ink2::tab
