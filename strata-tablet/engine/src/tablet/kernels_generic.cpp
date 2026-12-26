// kernels_generic.cpp - integer kernels in plain C++: the reference the SIMD versions are tested against, and the fallback for
// ARM cores without the dot-product instructions.
// MIT License - part of the Strata tablet port.
#include <cstring>

#include "kernels.h"

namespace ink2::tab {
namespace {

// planar index of element j of a sub-group: j = 4 * i + k -> 16 * k + i
inline int planar(int j) noexcept { return 16 * (j & 3) + (j >> 2); }

// packed layout of one super-block payload (after the 6-byte header), element j of 256:
//   2 bit : byte j/4, bits 2 * (j % 4)
//   3 bit : the 2-bit plane, then 32 bytes with one high bit per element (value 4)
//   4 bit : byte j/2, low nibble first
//   5 bit : the nibble plane, then one high bit per element (value 16)
//   6 bit : the nibble plane, then a 2-bit plane with bits 4 and 5
inline int weight(int bits, const uint8_t* p, int j) noexcept {
    if (bits <= 3) {
        int v = (p[j >> 2] >> (2 * (j & 3))) & 3;
        if (bits == 3) v |= ((p[64 + (j >> 3)] >> (j & 7)) & 1) << 2;
        return v;
    }
    int v = (p[j >> 1] >> (4 * (j & 1))) & 15;
    if (bits == 5) v |= ((p[128 + (j >> 3)] >> (j & 7)) & 1) << 4;
    if (bits == 6) v |= ((p[128 + (j >> 2)] >> (2 * (j & 3))) & 3) << 4;
    return v;
}

void q8_dot2(const int8_t* w, const int8_t* hi, const int8_t* lo, int n, int32_t out[2]) {
    int32_t h = 0, l = 0;
    for (int i = 0; i < n; ++i) {
        h += static_cast<int32_t>(w[i]) * hi[i];
        l += static_cast<int32_t>(w[i]) * lo[i];
    }
    out[0] = h;
    out[1] = l;
}

void sk_unpack(int bits, const uint8_t* row, int n_super, uint8_t* planes) {
    for (int b = 0; b < n_super; ++b) {
        const uint8_t* p = row + b * super_bytes(bits) + kSuperHeader;
        for (int j = 0; j < kSuper; ++j) planes[b * kSuper + (j & ~63) + planar(j & 63)] = static_cast<uint8_t>(weight(bits, p, j));
    }
}

void planes_isum(const uint8_t* planes, int n_super, const int8_t* const* x, int m, int32_t* isum) {
    for (int t = 0; t < m; ++t) {
        for (int g = 0; g < 4 * n_super; ++g) {
            int32_t s = 0;
            for (int j = 0; j < kSub; ++j) s += static_cast<int32_t>(planes[g * kSub + j]) * x[t][g * kSub + j];
            isum[t * 4 * n_super + g] = s;
        }
    }
}

void sk_isum(int bits, const uint8_t* row, int n_super, const int8_t* x, int32_t* isum) {
    uint8_t planes[kSuper];
    for (int b = 0; b < n_super; ++b) {
        sk_unpack(bits, row + b * super_bytes(bits), 1, planes);
        const int8_t* xb = x + b * kSuper;
        planes_isum(planes, 1, &xb, 1, isum + 4 * b);
    }
}

void to_planar(const int8_t* in, int8_t* out, int n) {
    for (int g = 0; g < n; g += kSub)
        for (int j = 0; j < kSub; ++j) out[g + planar(j)] = in[g + j];
}

}  // namespace

const IntKernels& int_kernels_generic() noexcept {
    static const IntKernels k{"generic", q8_dot2, sk_isum, sk_unpack, planes_isum, to_planar};
    return k;
}

}  // namespace ink2::tab
