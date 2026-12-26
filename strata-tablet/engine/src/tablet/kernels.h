// kernels.h - numeric kernels of the tablet engine.
//
// Weights stay in the packed form of the .strata file.  Integer dot products have one implementation per instruction set (NEON
// dotprod on the tablet, AVX-512 VNNI on the development machine, plain C++ everywhere) and are exact, so all of them return the
// same integers.  The float part is written once, on simd4.h.
// MIT License - part of the Strata tablet port.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ink2::tab {

// ---- packed formats ----
constexpr int kSub = 64;           // weights per sub-group (own scale)
constexpr int kSuper = 256;        // weights per super-block (four sub-groups)
constexpr int kSuperHeader = 6;    // fp16 scale + four sub-group multipliers

// bytes of one super-block of 2..6 bit weights
constexpr int super_bytes(int bits) noexcept { return kSuperHeader + 32 * bits; }
constexpr float super_half(int bits) noexcept { return static_cast<float>((1 << bits) - 1) * 0.5f; }

// "Planar" order of a 64-element sub-group: element 4 * i + k goes to byte 16 * k + i.  This is the order in which the packed
// 2-bit fields come out of a byte with one shift each, so the weights never have to be put back into their natural order: the
// activations are reordered once per matrix instead.
struct IntKernels {
    const char* name;
    // int8 weights w[n] against a 15-bit activation split into hi (signed) and lo (0..127): out = {sum w * hi, sum w * lo}
    void (*q8_dot2)(const int8_t* w, const int8_t* hi, const int8_t* lo, int n, int32_t out[2]);
    // one packed row of n_super super-blocks against a planar int8 activation: 4 * n_super sub-group sums
    void (*sk_isum)(int bits, const uint8_t* row, int n_super, const int8_t* x, int32_t* isum);
    // one packed row -> planar bytes (256 per super-block)
    void (*sk_unpack)(int bits, const uint8_t* row, int n_super, uint8_t* planes);
    // planar weights against m planar activations: isum[t * 4 * n_super + g]
    void (*planes_isum)(const uint8_t* planes, int n_super, const int8_t* const* x, int m, int32_t* isum);
    // natural order -> planar order, n a multiple of 64
    void (*to_planar)(const int8_t* in, int8_t* out, int n);
};

const IntKernels& int_kernels() noexcept;              // the best one this CPU can run (STRATA_TABLET_ISA=generic forces plain C++)
const IntKernels& int_kernels_generic() noexcept;
const IntKernels* int_kernels_simd() noexcept;         // nullptr when the build or the CPU has none

// ---- activations ----
// 15-bit activation for the int8 trunk matrices: x ~ (128 * hi + lo) * scale, one scale for the whole vector.
void quantize15(const float* x, int n, int8_t* hi, int8_t* lo, float* scale) noexcept;
// 8-bit activation for the S_K expert matrices, per 64 values: x ~ q * d, s = d * sum(q).  Same numbers as Strata's
// quantize_q8_1_g64, written in planar order.
void quantize8_planar(const float* x, int n, int8_t* qp, float* d, float* s) noexcept;
// 15-bit activation in planar order, with 128 * sum(hi) + sum(lo) of every 64 values
void quantize15_planar(const float* x, int n, int8_t* hi, int8_t* lo, int32_t* sums, float* scale) noexcept;

// ---- rows ----
// finishes one Q8_ROW dot product
static inline float q8_finish(const int32_t s[2], float scale) noexcept {
    return __builtin_fmaf(128.0f, static_cast<float>(s[0]), static_cast<float>(s[1])) * scale;
}
// sum over sub-groups of D * u / 255 * (d * isum - half * s)
float sk_row_finish(int bits, const uint8_t* row, int n_super, const int32_t* isum, const float* d, const float* s) noexcept;
// the same for a row pair (the down projection packs two rows into one run of super-blocks)
void sk_pair_finish(int bits, const uint8_t* row, int n_super, const int32_t* isum, const float* d, const float* s, float out[2]) noexcept;

// the 6-bit output matrix with a 15-bit activation: isum_hi / isum_lo from planes_isum, sums = 128 * sum(hi) + sum(lo) per sub-group
float sk_row_finish15(int bits, const uint8_t* row, int n_super, const int32_t* isum_hi, const int32_t* isum_lo, const int32_t* sums, float scale) noexcept;
// one row of the lossless 4-bit float format SF4 (E2M1 nibbles, one E4M3 scale per 16 weights) -> floats
void sf4_row(const uint8_t* nibbles, const uint8_t* scales, float outer, float* out, int n) noexcept;

float dot_f32(const float* a, const float* b, int n) noexcept;
float dot_bf16(const uint16_t* w, const float* x, int n) noexcept;
void i8_to_f32(const int8_t* q, float scale, float* out, int n) noexcept;

// ---- model steps (the formulas of Strata's inkling2_loop.cpp, vectorised) ----
void rms_norm(const float* x, const float* w, float* out, int n, float eps) noexcept;                  // w may be nullptr
void l2_clip(const float* x, const float* scale, float* out, int n, float threshold) noexcept;         // scale may be nullptr
void scale_vec(float* x, float k, int n) noexcept;
void add_vec(const float* a, const float* b, float* out, int n) noexcept;
void axpy(float* y, float a, const float* x, int n) noexcept;                                          // y += a * x
// softmax-weighted mix of n_states normalised vectors, one output per query
void attn_res_mix(const float* const* normed, int n_states, const float* queries, int n_queries, int D, float* out) noexcept;
// second half of the rank-64 loop controller: out = (1 - tanh(F g)) * cur + tanh(G g) * msg for d in [d0, d1)
void loop_control_rows(const float* gain, const float* forget, const float* gate, int rank, const float* cur, const float* msg,
                       float* out, int d0, int d1) noexcept;
// causal 4-tap convolution of one token: h3, h2, h1 = the three previous inputs, w = four rows of n weights (lag 3, 2, 1, 0);
// taps (optional) = per-head additional weights for lag 0, 1, 2, 3
void short_conv(const float* h3, const float* h2, const float* h1, const float* cur, const float* const w[4], const float* taps,
                int head_dim, int n, float* out) noexcept;
void bf16_round_trip(const float* x, float* out, int n) noexcept;                                      // what a value looks like after a stay in BF16
void f32_to_bf16_vec(const float* x, uint16_t* out, int n) noexcept;
void bf16_to_f32_vec(const uint16_t* x, float* out, int n) noexcept;
void f32_to_fp16_vec(const float* x, uint16_t* out, int n) noexcept;

// ---- attention over fp16 keys / values: n positions of `dim` numbers, nq query heads that share one key / value head ----
void key_scores(const uint16_t* k, int n, int dim, const float* q, int nq, float scale, float* const* s) noexcept;   // s[h][i] = scale * dot
void value_mix(const uint16_t* v, int n, int dim, const float* const* w, int nq, float* out) noexcept;               // out[h] += sum w[h][i] * v[i]
// s[i] += sum_c r[c] * table[c][i]
void add_rel_bias(float* s, const float* r, const float* const* table, int n_c, int n) noexcept;
float max_of(const float* s, int n, float start) noexcept;
float exp1(float x) noexcept;                                                                         // the same exp as below, one number
float exp_weights(float* s, int n, float top) noexcept;                                               // s = exp(s - top), returns the sum
void gate_output(float* o, float inv, const float* gate, int n) noexcept;                             // o = o * inv * sigmoid(gate)

// ---- expert activation and output head ----
void situ_act(const float* gu, float* act, int n, float beta, float lb) noexcept;                     // gu = gate, up, gate, up ...
void div_by_fp16(float* x, const uint8_t* fp16, int n) noexcept;                                      // x[i] = x[i] * (1 / scale[i])
void softcap(float* z, int n, float cap) noexcept;                                                    // cap * tanh(z / cap)
void sigmoid_vec(const float* x, float* out, int n) noexcept;

}  // namespace ink2::tab
