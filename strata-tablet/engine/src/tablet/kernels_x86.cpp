// kernels_x86.cpp - integer kernels for the development machine (AVX-512 VNNI).  Not part of the Android app; it makes the long
// comparison runs against the original engine finish in a reasonable time.
// MIT License - part of the Strata tablet port.
#include "kernels.h"

#if defined(__x86_64__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)

#include <immintrin.h>

namespace ink2::tab {
namespace {

void q8_dot2(const int8_t* w, const int8_t* hi, const int8_t* lo, int n, int32_t out[2]) {
    // vpdpbusd multiplies unsigned by signed: w + 128 against the activation, minus 128 * sum(activation)
    const __m512i bias = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i h = _mm512_setzero_si512(), l = h, sh = h, sl = h;
    for (int i = 0; i + 64 <= n; i += 64) {
        const __m512i v = _mm512_xor_si512(_mm512_loadu_si512(w + i), bias);
        const __m512i a = _mm512_loadu_si512(hi + i), b = _mm512_loadu_si512(lo + i);
        h = _mm512_dpbusd_epi32(h, v, a);
        l = _mm512_dpbusd_epi32(l, v, b);
        sh = _mm512_dpbusd_epi32(sh, bias, a);
        sl = _mm512_dpbusd_epi32(sl, bias, b);
    }
    out[0] = _mm512_reduce_add_epi32(_mm512_sub_epi32(h, sh));
    out[1] = _mm512_reduce_add_epi32(_mm512_sub_epi32(l, sl));
}

// 16 bytes -> the four 2-bit planes (planar order)
inline __m512i planes2(const uint8_t* p) noexcept {
    const __m512i b = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    const __m512i sh = _mm512_set_epi64(0x0006000600060006, 0x0006000600060006, 0x0004000400040004, 0x0004000400040004,
                                        0x0002000200020002, 0x0002000200020002, 0, 0);
    return _mm512_and_si512(_mm512_srlv_epi16(b, sh), _mm512_set1_epi8(3));
}
inline __m512i natural_to_planar(__m512i v) noexcept {
    alignas(64) static const uint8_t idx[64] = {
        0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61,
        2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63};
    return _mm512_permutexvar_epi8(_mm512_load_si512(idx), v);
}
inline __m512i bit_plane(const uint8_t* p, int value) noexcept {
    uint64_t m;
    __builtin_memcpy(&m, p, 8);
    return natural_to_planar(_mm512_maskz_set1_epi8(m, static_cast<char>(value)));
}
inline __m512i nibbles(const uint8_t* p) noexcept {
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), m = _mm256_set1_epi8(15);
    const __m512i lo = _mm512_cvtepu8_epi16(_mm256_and_si256(b, m));
    const __m512i hi = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), m));
    return natural_to_planar(_mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
}

template <int BITS>
inline __m512i sub_planes(const uint8_t* p, int g) noexcept {
    if constexpr (BITS == 2) return planes2(p + 16 * g);
    if constexpr (BITS == 3) return _mm512_or_si512(planes2(p + 16 * g), bit_plane(p + 64 + 8 * g, 4));
    if constexpr (BITS == 4) return nibbles(p + 32 * g);
    if constexpr (BITS == 5) return _mm512_or_si512(nibbles(p + 32 * g), bit_plane(p + 128 + 8 * g, 16));
    if constexpr (BITS == 6) return _mm512_or_si512(nibbles(p + 32 * g), _mm512_slli_epi16(planes2(p + 128 + 16 * g), 4));
}

template <int BITS>
void isum_n(const uint8_t* row, int n_super, const int8_t* x, int32_t* isum) noexcept {
    for (int b = 0; b < n_super; ++b, row += super_bytes(BITS), x += kSuper, isum += 4)
        for (int g = 0; g < 4; ++g)
            isum[g] = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), sub_planes<BITS>(row + kSuperHeader, g),
                                                                  _mm512_loadu_si512(x + kSub * g)));
}
template <int BITS>
void unpack_n(const uint8_t* row, int n_super, uint8_t* planes) noexcept {
    for (int b = 0; b < n_super; ++b, row += super_bytes(BITS))
        for (int g = 0; g < 4; ++g, planes += kSub) _mm512_storeu_si512(planes, sub_planes<BITS>(row + kSuperHeader, g));
}

void sk_isum(int bits, const uint8_t* row, int n_super, const int8_t* x, int32_t* isum) {
    switch (bits) {
        case 2: isum_n<2>(row, n_super, x, isum); break;
        case 3: isum_n<3>(row, n_super, x, isum); break;
        case 4: isum_n<4>(row, n_super, x, isum); break;
        case 5: isum_n<5>(row, n_super, x, isum); break;
        default: isum_n<6>(row, n_super, x, isum); break;
    }
}
void sk_unpack(int bits, const uint8_t* row, int n_super, uint8_t* planes) {
    switch (bits) {
        case 2: unpack_n<2>(row, n_super, planes); break;
        case 3: unpack_n<3>(row, n_super, planes); break;
        case 4: unpack_n<4>(row, n_super, planes); break;
        case 5: unpack_n<5>(row, n_super, planes); break;
        default: unpack_n<6>(row, n_super, planes); break;
    }
}
void planes_isum(const uint8_t* planes, int n_super, const int8_t* const* x, int m, int32_t* isum) {
    const int ng = 4 * n_super;
    for (int t = 0; t < m; ++t)
        for (int g = 0; g < ng; ++g)
            isum[t * ng + g] = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(planes + g * kSub),
                                                                           _mm512_loadu_si512(x[t] + g * kSub)));
}
void to_planar(const int8_t* in, int8_t* out, int n) {
    for (int g = 0; g < n; g += kSub) _mm512_storeu_si512(out + g, natural_to_planar(_mm512_loadu_si512(in + g)));
}

}  // namespace

const IntKernels* int_kernels_simd() noexcept {
    static const IntKernels k{"avx512-vnni", q8_dot2, sk_isum, sk_unpack, planes_isum, to_planar};
    static const bool ok = __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bw");
    return ok ? &k : nullptr;
}

}  // namespace ink2::tab

#elif !defined(__aarch64__)

namespace ink2::tab {
const IntKernels* int_kernels_simd() noexcept { return nullptr; }
}  // namespace ink2::tab

#endif
