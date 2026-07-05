// The real decode kernel: a matrix-vector product where the matrix is 4-bit quantized (Q4_0). It can
// be done two ways. UNFUSED dequantizes each weight row to an f32 buffer, then dots that buffer with
// the activation - writing and re-reading the whole dequantized row. FUSED dequantizes each 32-weight
// block and immediately accumulates it into the dot, so the dequantized weights never leave registers.
// On a memory-bound operation, avoiding the intermediate buffer round-trip is the point. Header-only.
#pragma once
#include <arm_neon.h>

#include <cstdint>
#include <cstring>

namespace fg {

constexpr int QK = 32;

struct BlockQ40 {
    std::uint16_t d;
    std::uint8_t qs[16];
};

inline float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
    std::uint32_t exp = (h >> 10) & 0x1f;
    std::uint32_t man = h & 0x3ff;
    std::uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 113;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ff;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// UNFUSED: dequantize the whole row into buf (f32), then dot buf with x.
inline float gemv_row_unfused(const BlockQ40* row, int n_blocks, const float* x, float* buf) {
    for (int i = 0; i < n_blocks; ++i) {
        const float d = f16_to_f32(row[i].d);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t v = row[i].qs[j];
            buf[i * QK + j * 2] = d * (static_cast<int>(v & 0x0f) - 8);
            buf[i * QK + j * 2 + 1] = d * (static_cast<int>(v >> 4) - 8);
        }
    }
    float32x4_t acc = vdupq_n_f32(0.0f);
    const int n = n_blocks * QK;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(buf + i), vld1q_f32(x + i));
    }
    return vaddvq_f32(acc);
}

// FUSED: dequantize each block and accumulate it into the dot immediately; no f32 buffer.
inline float gemv_row_fused(const BlockQ40* row, int n_blocks, const float* x) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    const int8x16_t off = vdupq_n_s8(8);
    for (int i = 0; i < n_blocks; ++i) {
        const float32x4_t vd = vdupq_n_f32(f16_to_f32(row[i].d));
        const uint8x16_t p = vld1q_u8(row[i].qs);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, vdupq_n_u8(0x0f))), off);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), off);
        const int8x16x2_t z = vzipq_s8(lo, hi);
        for (int half = 0; half < 2; ++half) {
            const int8x16_t zz = half ? z.val[1] : z.val[0];
            const int16x8_t w0 = vmovl_s8(vget_low_s8(zz));
            const int16x8_t w1 = vmovl_s8(vget_high_s8(zz));
            const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vd);
            const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), vd);
            const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vd);
            const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), vd);
            const float* xp = x + i * QK + half * 16;
            acc = vfmaq_f32(acc, f0, vld1q_f32(xp));
            acc = vfmaq_f32(acc, f1, vld1q_f32(xp + 4));
            acc = vfmaq_f32(acc, f2, vld1q_f32(xp + 8));
            acc = vfmaq_f32(acc, f3, vld1q_f32(xp + 12));
        }
    }
    return vaddvq_f32(acc);
}

}  // namespace fg
