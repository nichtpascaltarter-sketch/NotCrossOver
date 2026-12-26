// kernels_neon.cpp - integer kernels for ARMv8.2 with the dot-product instructions (every tablet chip of the last years).
// MIT License - part of the Strata tablet port.
#include "kernels.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace ink2::tab {
namespace {

void q8_dot2(const int8_t* w, const int8_t* hi, const int8_t* lo, int n, int32_t out[2]) {
    int32x4_t h0 = vdupq_n_s32(0), h1 = h0, h2 = h0, h3 = h0, l0 = h0, l1 = h0, l2 = h0, l3 = h0;
    for (int i = 0; i + 64 <= n; i += 64) {
        const int8x16x4_t v = vld1q_s8_x4(w + i), a = vld1q_s8_x4(hi + i), b = vld1q_s8_x4(lo + i);
        h0 = vdotq_s32(h0, v.val[0], a.val[0]); l0 = vdotq_s32(l0, v.val[0], b.val[0]);
        h1 = vdotq_s32(h1, v.val[1], a.val[1]); l1 = vdotq_s32(l1, v.val[1], b.val[1]);
        h2 = vdotq_s32(h2, v.val[2], a.val[2]); l2 = vdotq_s32(l2, v.val[2], b.val[2]);
        h3 = vdotq_s32(h3, v.val[3], a.val[3]); l3 = vdotq_s32(l3, v.val[3], b.val[3]);
    }
    out[0] = vaddvq_s32(vaddq_s32(vaddq_s32(h0, h1), vaddq_s32(h2, h3)));
    out[1] = vaddvq_s32(vaddq_s32(vaddq_s32(l0, l1), vaddq_s32(l2, l3)));
}

// 64 bits -> 64 lanes of 0x00 / 0xFF, planar order (plane k holds elements k, k + 4, k + 8, ...)
inline void bits_to_planes(const uint8_t* p, uint8x16_t out[4]) noexcept {
    const uint8x8_t b = vld1_u8(p);
    const uint8x16_t d = vcombine_u8(vzip1_u8(b, b), vzip2_u8(b, b));       // every byte twice: lanes 2i and 2i+1 hold elements 8i .. 8i+7
    static const uint8_t m0[2] = {0x01, 0x10}, m1[2] = {0x02, 0x20}, m2[2] = {0x04, 0x40}, m3[2] = {0x08, 0x80};
    uint16_t w;
    __builtin_memcpy(&w, m0, 2); out[0] = vtstq_u8(d, vreinterpretq_u8_u16(vdupq_n_u16(w)));
    __builtin_memcpy(&w, m1, 2); out[1] = vtstq_u8(d, vreinterpretq_u8_u16(vdupq_n_u16(w)));
    __builtin_memcpy(&w, m2, 2); out[2] = vtstq_u8(d, vreinterpretq_u8_u16(vdupq_n_u16(w)));
    __builtin_memcpy(&w, m3, 2); out[3] = vtstq_u8(d, vreinterpretq_u8_u16(vdupq_n_u16(w)));
}

// planes of one 64-weight sub-group; p = payload of the super-block
template <int BITS>
inline void sub_planes(const uint8_t* p, int g, uint8x16_t v[4]) noexcept {
    const uint8x16_t m3 = vdupq_n_u8(3);
    if constexpr (BITS <= 3) {
        const uint8x16_t b = vld1q_u8(p + 16 * g);
        v[0] = vandq_u8(b, m3);
        v[1] = vandq_u8(vshrq_n_u8(b, 2), m3);
        v[2] = vandq_u8(vshrq_n_u8(b, 4), m3);
        v[3] = vshrq_n_u8(b, 6);
        if constexpr (BITS == 3) {
            uint8x16_t h[4];
            bits_to_planes(p + 64 + 8 * g, h);
            const uint8x16_t four = vdupq_n_u8(4);
            for (int k = 0; k < 4; ++k) v[k] = vorrq_u8(v[k], vandq_u8(h[k], four));
        }
    } else {
        const uint8x16x2_t b = vld2q_u8(p + 32 * g);                          // val[0] = elements 4i, 4i + 1; val[1] = 4i + 2, 4i + 3
        const uint8x16_t m15 = vdupq_n_u8(15);
        v[0] = vandq_u8(b.val[0], m15);
        v[1] = vshrq_n_u8(b.val[0], 4);
        v[2] = vandq_u8(b.val[1], m15);
        v[3] = vshrq_n_u8(b.val[1], 4);
        if constexpr (BITS == 5) {
            uint8x16_t h[4];
            bits_to_planes(p + 128 + 8 * g, h);
            const uint8x16_t s = vdupq_n_u8(16);
            for (int k = 0; k < 4; ++k) v[k] = vorrq_u8(v[k], vandq_u8(h[k], s));
        }
        if constexpr (BITS == 6) {
            const uint8x16_t c = vld1q_u8(p + 128 + 16 * g), m30 = vdupq_n_u8(0x30);
            v[0] = vorrq_u8(v[0], vandq_u8(vshlq_n_u8(c, 4), m30));
            v[1] = vorrq_u8(v[1], vandq_u8(vshlq_n_u8(c, 2), m30));
            v[2] = vorrq_u8(v[2], vandq_u8(c, m30));
            v[3] = vorrq_u8(v[3], vandq_u8(vshrq_n_u8(c, 2), m30));
        }
    }
}

template <int BITS>
void isum_n(const uint8_t* row, int n_super, const int8_t* x, int32_t* isum) noexcept {
    for (int b = 0; b < n_super; ++b, row += super_bytes(BITS), x += kSuper, isum += 4) {
        int32x4_t s[4];
        for (int g = 0; g < 4; ++g) {
            uint8x16_t v[4];
            sub_planes<BITS>(row + kSuperHeader, g, v);
            const int8x16x4_t a = vld1q_s8_x4(x + kSub * g);                 // weights are below 128, so signed dot products are safe
            int32x4_t t = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(v[0]), a.val[0]);
            t = vdotq_s32(t, vreinterpretq_s8_u8(v[1]), a.val[1]);
            t = vdotq_s32(t, vreinterpretq_s8_u8(v[2]), a.val[2]);
            s[g] = vdotq_s32(t, vreinterpretq_s8_u8(v[3]), a.val[3]);
        }
        vst1q_s32(isum, vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3])));
    }
}

template <int BITS>
void unpack_n(const uint8_t* row, int n_super, uint8_t* planes) noexcept {
    for (int b = 0; b < n_super; ++b, row += super_bytes(BITS))
        for (int g = 0; g < 4; ++g, planes += kSub) {
            uint8x16x4_t v;
            sub_planes<BITS>(row + kSuperHeader, g, v.val);
            vst1q_u8_x4(planes, v);
        }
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
    for (int t = 0; t < m; ++t) {
        const int8_t* xt = x[t];
        for (int b = 0; b < n_super; ++b) {
            int32x4_t s[4];
            for (int g = 0; g < 4; ++g) {
                const int off = b * kSuper + g * kSub;
                const uint8x16x4_t v = vld1q_u8_x4(planes + off);
                const int8x16x4_t a = vld1q_s8_x4(xt + off);
                int32x4_t r = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(v.val[0]), a.val[0]);
                r = vdotq_s32(r, vreinterpretq_s8_u8(v.val[1]), a.val[1]);
                r = vdotq_s32(r, vreinterpretq_s8_u8(v.val[2]), a.val[2]);
                s[g] = vdotq_s32(r, vreinterpretq_s8_u8(v.val[3]), a.val[3]);
            }
            vst1q_s32(isum + (t * n_super + b) * 4, vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3])));
        }
    }
}

void to_planar(const int8_t* in, int8_t* out, int n) {
    for (int g = 0; g < n; g += kSub) {
        const int8x16x4_t v = vld4q_s8(in + g);
        vst1q_s8_x4(out + g, v);
    }
}

bool cpu_has_dotprod() noexcept {
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return true;
#endif
}

}  // namespace

const IntKernels* int_kernels_simd() noexcept {
    static const IntKernels k{"neon-dotprod", q8_dot2, sk_isum, sk_unpack, planes_isum, to_planar};
    static const bool ok = cpu_has_dotprod();
    return ok ? &k : nullptr;
}

}  // namespace ink2::tab

#elif defined(__aarch64__)

namespace ink2::tab {
const IntKernels* int_kernels_simd() noexcept { return nullptr; }
}  // namespace ink2::tab

#endif
