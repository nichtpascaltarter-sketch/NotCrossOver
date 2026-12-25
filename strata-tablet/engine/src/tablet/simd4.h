// simd4.h - four-lane float SIMD used by all float kernels of the tablet engine.
//
// The same source runs on ARM (NEON, the tablet) and on x86 (SSE4.1 + FMA3 + F16C, the development machine).  Every operation
// here is correctly rounded on both, fused multiply-add is always really fused, and the build uses -ffp-contract=off, so the two
// builds give bit-identical results.  That is how the ARM code is checked without a tablet: the logits of both builds must match.
// MIT License - part of the Strata tablet port.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE4_1__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#else
#error "simd4.h needs AArch64 NEON, or x86 with SSE4.1, FMA3 and F16C"
#endif

namespace ink2::tab {

#if defined(__aarch64__)

using f4 = float32x4_t;
using i4 = int32x4_t;

static inline f4 f4_load(const float* p) noexcept { return vld1q_f32(p); }
static inline void f4_store(float* p, f4 v) noexcept { vst1q_f32(p, v); }
static inline f4 f4_set1(float x) noexcept { return vdupq_n_f32(x); }
static inline f4 f4_zero() noexcept { return vdupq_n_f32(0.0f); }
static inline f4 f4_add(f4 a, f4 b) noexcept { return vaddq_f32(a, b); }
static inline f4 f4_sub(f4 a, f4 b) noexcept { return vsubq_f32(a, b); }
static inline f4 f4_mul(f4 a, f4 b) noexcept { return vmulq_f32(a, b); }
static inline f4 f4_div(f4 a, f4 b) noexcept { return vdivq_f32(a, b); }
static inline f4 f4_fma(f4 acc, f4 a, f4 b) noexcept { return vfmaq_f32(acc, a, b); }    // acc + a * b, one rounding
static inline f4 f4_fnma(f4 acc, f4 a, f4 b) noexcept { return vfmsq_f32(acc, a, b); }   // acc - a * b, one rounding
static inline f4 f4_abs(f4 a) noexcept { return vabsq_f32(a); }
static inline f4 f4_neg(f4 a) noexcept { return vnegq_f32(a); }
// Inputs are never NaN here; for equal values both variants return the same bits.
static inline f4 f4_max(f4 a, f4 b) noexcept { return vbslq_f32(vcgtq_f32(a, b), a, b); }
static inline f4 f4_min(f4 a, f4 b) noexcept { return vbslq_f32(vcltq_f32(a, b), a, b); }
static inline f4 f4_round_even(f4 a) noexcept { return vrndnq_f32(a); }
static inline i4 f4_to_i4(f4 a) noexcept { return vcvtnq_s32_f32(a); }                   // nearest, ties to even
static inline f4 i4_to_f4(i4 a) noexcept { return vcvtq_f32_s32(a); }
static inline i4 i4_load(const int32_t* p) noexcept { return vld1q_s32(p); }
static inline void i4_store(int32_t* p, i4 v) noexcept { vst1q_s32(p, v); }
static inline f4 f4_select_gt(f4 a, f4 b, f4 yes, f4 no) noexcept { return vbslq_f32(vcgtq_f32(a, b), yes, no); }
static inline f4 f4_copysign(f4 mag, f4 sgn) noexcept { return vbslq_f32(vdupq_n_u32(0x80000000u), sgn, mag); }
static inline f4 f4_pow2i(i4 n) noexcept { return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23)); }
static inline float f4_hsum(f4 v) noexcept { return vaddvq_f32(v); }                     // (v0 + v1) + (v2 + v3)
static inline float f4_hmax(f4 v) noexcept { return vmaxvq_f32(v); }
static inline f4 f4_hsum4(f4 a, f4 b, f4 c, f4 d) noexcept { return vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d)); }
static inline f4 f4_from_u8(const uint8_t* p) noexcept {                                 // four bytes -> four floats
    uint32_t w;
    std::memcpy(&w, p, 4);
    const uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(w));
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(b))));
}
static inline void f8_from_fp16(const uint16_t* p, f4& lo, f4& hi) noexcept {
    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p));
    lo = vcvt_f32_f16(vget_low_f16(h));
    hi = vcvt_high_f32_f16(h);
}
static inline void f8_to_fp16(uint16_t* p, f4 lo, f4 hi) noexcept {
    vst1q_u16(p, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(lo), hi)));
}
static inline void f8_from_bf16(const uint16_t* p, f4& lo, f4& hi) noexcept {
    const uint16x8_t b = vld1q_u16(p);
    lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
    hi = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
}
// float -> bfloat16, nearest even (the rounding of Strata's f32_to_bf16)
static inline void f8_to_bf16(uint16_t* p, f4 lo, f4 hi) noexcept {
    const uint32x4_t one = vdupq_n_u32(1), half = vdupq_n_u32(0x7FFFu);
    uint32x4_t a = vreinterpretq_u32_f32(lo), b = vreinterpretq_u32_f32(hi);
    a = vaddq_u32(a, vaddq_u32(half, vandq_u32(vshrq_n_u32(a, 16), one)));
    b = vaddq_u32(b, vaddq_u32(half, vandq_u32(vshrq_n_u32(b, 16), one)));
    vst1q_u16(p, vuzp2q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b)));
}

// one half-float value into all four lanes
static inline f4 f4_dup_fp16(const uint8_t* p) noexcept {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h)));
}
// sixteen int32 (already within int8 range) -> sixteen int8
static inline void i8x16_from_i32(int8_t* p, i4 a, i4 b, i4 c, i4 d) noexcept {
    vst1q_s8(p, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))), vqmovn_s16(vcombine_s16(vqmovn_s32(c), vqmovn_s32(d)))));
}
static inline i4 i4_add(i4 a, i4 b) noexcept { return vaddq_s32(a, b); }
static inline i4 i4_zero() noexcept { return vdupq_n_s32(0); }
static inline i4 i4_sra7(i4 a) noexcept { return vshrq_n_s32(a, 7); }
static inline i4 i4_and127(i4 a) noexcept { return vandq_s32(a, vdupq_n_s32(127)); }
static inline int32_t i4_hsum(i4 a) noexcept { return vaddvq_s32(a); }
// a0 b0 a1 b1 | a2 b2 a3 b3 -> a0 a1 a2 a3, b0 b1 b2 b3
static inline void f4_uninterleave(f4 x, f4 y, f4& a, f4& b) noexcept { a = vuzp1q_f32(x, y); b = vuzp2q_f32(x, y); }
// keeps lanes 0 and 1 / lanes 2 and 3, zero in the others
static inline f4 f4_low2(f4 v) noexcept { return vcombine_f32(vget_low_f32(v), vdup_n_f32(0.0f)); }
static inline f4 f4_high2(f4 v) noexcept { return vcombine_f32(vdup_n_f32(0.0f), vget_high_f32(v)); }

// eight bytes of 4-bit indices (low nibble first) -> sixteen floats taken from an int8 table
static inline void f16_from_nibbles(const uint8_t* p, const int8_t* lut, f4 out[4]) noexcept {
    const uint8x8_t raw = vld1_u8(p), lo = vand_u8(raw, vdup_n_u8(15)), hi = vshr_n_u8(raw, 4);
    const int8x16_t w = vqtbl1q_s8(vld1q_s8(lut), vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi)));
    const int16x8_t a = vmovl_s8(vget_low_s8(w)), b = vmovl_s8(vget_high_s8(w));
    out[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a)));
    out[1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(a)));
    out[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b)));
    out[3] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b)));
}

#else  // x86

using f4 = __m128;
using i4 = __m128i;

static inline f4 f4_load(const float* p) noexcept { return _mm_loadu_ps(p); }
static inline void f4_store(float* p, f4 v) noexcept { _mm_storeu_ps(p, v); }
static inline f4 f4_set1(float x) noexcept { return _mm_set1_ps(x); }
static inline f4 f4_zero() noexcept { return _mm_setzero_ps(); }
static inline f4 f4_add(f4 a, f4 b) noexcept { return _mm_add_ps(a, b); }
static inline f4 f4_sub(f4 a, f4 b) noexcept { return _mm_sub_ps(a, b); }
static inline f4 f4_mul(f4 a, f4 b) noexcept { return _mm_mul_ps(a, b); }
static inline f4 f4_div(f4 a, f4 b) noexcept { return _mm_div_ps(a, b); }
static inline f4 f4_fma(f4 acc, f4 a, f4 b) noexcept { return _mm_fmadd_ps(a, b, acc); }
static inline f4 f4_fnma(f4 acc, f4 a, f4 b) noexcept { return _mm_fnmadd_ps(a, b, acc); }
static inline f4 f4_abs(f4 a) noexcept { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline f4 f4_neg(f4 a) noexcept { return _mm_xor_ps(_mm_set1_ps(-0.0f), a); }
static inline f4 f4_max(f4 a, f4 b) noexcept { return _mm_blendv_ps(b, a, _mm_cmpgt_ps(a, b)); }
static inline f4 f4_min(f4 a, f4 b) noexcept { return _mm_blendv_ps(b, a, _mm_cmplt_ps(a, b)); }
static inline f4 f4_round_even(f4 a) noexcept { return _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
static inline i4 f4_to_i4(f4 a) noexcept { return _mm_cvtps_epi32(a); }
static inline f4 i4_to_f4(i4 a) noexcept { return _mm_cvtepi32_ps(a); }
static inline i4 i4_load(const int32_t* p) noexcept { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
static inline void i4_store(int32_t* p, i4 v) noexcept { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
static inline f4 f4_select_gt(f4 a, f4 b, f4 yes, f4 no) noexcept { return _mm_blendv_ps(no, yes, _mm_cmpgt_ps(a, b)); }
static inline f4 f4_copysign(f4 mag, f4 sgn) noexcept {
    const __m128 m = _mm_set1_ps(-0.0f);
    return _mm_or_ps(_mm_and_ps(m, sgn), _mm_andnot_ps(m, mag));
}
static inline f4 f4_pow2i(i4 n) noexcept { return _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(n, _mm_set1_epi32(127)), 23)); }
static inline f4 f4_hsum4(f4 a, f4 b, f4 c, f4 d) noexcept { return _mm_hadd_ps(_mm_hadd_ps(a, b), _mm_hadd_ps(c, d)); }
static inline float f4_hsum(f4 v) noexcept {
    const __m128 h = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
}
static inline float f4_hmax(f4 v) noexcept {
    alignas(16) float t[4];
    _mm_store_ps(t, v);
    const float a = t[0] > t[1] ? t[0] : t[1], b = t[2] > t[3] ? t[2] : t[3];
    return a > b ? a : b;
}
static inline f4 f4_from_u8(const uint8_t* p) noexcept {
    int32_t w;
    std::memcpy(&w, p, 4);
    return _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(w)));
}
static inline void f8_from_fp16(const uint16_t* p, f4& lo, f4& hi) noexcept {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    lo = _mm_cvtph_ps(h);
    hi = _mm_cvtph_ps(_mm_unpackhi_epi64(h, h));
}
static inline void f8_to_fp16(uint16_t* p, f4 lo, f4 hi) noexcept {
    const __m128i a = _mm_cvtps_ph(lo, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i b = _mm_cvtps_ph(hi, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_unpacklo_epi64(a, b));
}
static inline void f8_from_bf16(const uint16_t* p, f4& lo, f4& hi) noexcept {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), z = _mm_setzero_si128();
    lo = _mm_castsi128_ps(_mm_unpacklo_epi16(z, b));
    hi = _mm_castsi128_ps(_mm_unpackhi_epi16(z, b));
}
static inline void f8_to_bf16(uint16_t* p, f4 lo, f4 hi) noexcept {
    const __m128i one = _mm_set1_epi32(1), half = _mm_set1_epi32(0x7FFF);
    __m128i a = _mm_castps_si128(lo), b = _mm_castps_si128(hi);
    a = _mm_add_epi32(a, _mm_add_epi32(half, _mm_and_si128(_mm_srli_epi32(a, 16), one)));
    b = _mm_add_epi32(b, _mm_add_epi32(half, _mm_and_si128(_mm_srli_epi32(b, 16), one)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_packus_epi32(_mm_srli_epi32(a, 16), _mm_srli_epi32(b, 16)));
}

static inline f4 f4_dup_fp16(const uint8_t* p) noexcept {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(h)));
}
static inline void i8x16_from_i32(int8_t* p, i4 a, i4 b, i4 c, i4 d) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_packs_epi16(_mm_packs_epi32(a, b), _mm_packs_epi32(c, d)));
}
static inline i4 i4_add(i4 a, i4 b) noexcept { return _mm_add_epi32(a, b); }
static inline i4 i4_zero() noexcept { return _mm_setzero_si128(); }
static inline i4 i4_sra7(i4 a) noexcept { return _mm_srai_epi32(a, 7); }
static inline i4 i4_and127(i4 a) noexcept { return _mm_and_si128(a, _mm_set1_epi32(127)); }
static inline int32_t i4_hsum(i4 a) noexcept {
    const __m128i h = _mm_hadd_epi32(a, a);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
}
static inline void f4_uninterleave(f4 x, f4 y, f4& a, f4& b) noexcept {
    a = _mm_shuffle_ps(x, y, _MM_SHUFFLE(2, 0, 2, 0));
    b = _mm_shuffle_ps(x, y, _MM_SHUFFLE(3, 1, 3, 1));
}
static inline f4 f4_low2(f4 v) noexcept { return _mm_movelh_ps(v, _mm_setzero_ps()); }
static inline f4 f4_high2(f4 v) noexcept { return _mm_shuffle_ps(_mm_setzero_ps(), v, _MM_SHUFFLE(3, 2, 1, 0)); }

static inline void f16_from_nibbles(const uint8_t* p, const int8_t* lut, f4 out[4]) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)), m = _mm_set1_epi8(15);
    const __m128i lo = _mm_and_si128(raw, m), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    const __m128i w = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut)), _mm_unpacklo_epi8(lo, hi));
    out[0] = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(w));
    out[1] = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 4)));
    out[2] = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 8)));
    out[3] = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w, 12)));
}

#endif

// ---- exp / tanh / sigmoid (Cephes polynomials; about 1e-7 relative or absolute error) ----
static inline f4 f4_exp(f4 x) noexcept {
    x = f4_min(f4_max(x, f4_set1(-87.0f)), f4_set1(88.0f));
    const f4 n = f4_round_even(f4_mul(x, f4_set1(1.44269504088896341f)));
    f4 r = f4_fnma(x, n, f4_set1(0.693359375f));
    r = f4_fnma(r, n, f4_set1(-2.12194440e-4f));
    f4 p = f4_set1(1.9875691500e-4f);
    p = f4_fma(f4_set1(1.3981999507e-3f), p, r);
    p = f4_fma(f4_set1(8.3334519073e-3f), p, r);
    p = f4_fma(f4_set1(4.1665795894e-2f), p, r);
    p = f4_fma(f4_set1(1.6666665459e-1f), p, r);
    p = f4_fma(f4_set1(5.0000001201e-1f), p, r);
    p = f4_mul(p, f4_mul(r, r));
    p = f4_add(f4_add(p, r), f4_set1(1.0f));
    return f4_mul(p, f4_pow2i(f4_to_i4(n)));
}
static inline f4 f4_sigmoid(f4 x) noexcept {
    const f4 one = f4_set1(1.0f);
    return f4_div(one, f4_add(one, f4_exp(f4_neg(x))));
}
static inline f4 f4_tanh(f4 x) noexcept {
    const f4 ax = f4_abs(x);
    // |x| > 0.625: 1 - 2 / (exp(2|x|) + 1)
    const f4 big = f4_sub(f4_set1(1.0f), f4_div(f4_set1(2.0f), f4_add(f4_exp(f4_add(ax, ax)), f4_set1(1.0f))));
    // otherwise an odd polynomial
    const f4 z = f4_mul(x, x);
    f4 p = f4_set1(-5.70498872745e-3f);
    p = f4_fma(f4_set1(2.06390887954e-2f), p, z);
    p = f4_fma(f4_set1(-5.37397155531e-2f), p, z);
    p = f4_fma(f4_set1(1.33314422036e-1f), p, z);
    p = f4_fma(f4_set1(-3.33332819422e-1f), p, z);
    const f4 small = f4_fma(x, f4_mul(p, z), x);
    return f4_select_gt(ax, f4_set1(0.625f), f4_copysign(big, x), small);
}

}  // namespace ink2::tab
