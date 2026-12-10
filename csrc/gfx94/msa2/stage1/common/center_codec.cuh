#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <float.h>

namespace msa2::indexer {
// E4M3FN uses the sign bit even for zero. The only NaN magnitude is 127.
__device__ inline float unpack8(uint8_t bits) {
    int e = (bits >> 3) & 15, m = bits & 7;
    float x = e ? ldexpf(float(8 + m), e - 10) : ldexpf(float(m), -9);
    return copysignf((bits & 127) == 127 ? NAN : x, bits & 128 ? -1.f : 1.f);
}
__device__ inline uint8_t pack8(float value) {
    float x = fminf(fabsf(value), 448.f);
    int exponent = x >= 0.015625f ? ilogbf(x) : -6;
    int q = int(rintf(ldexpf(x, 3 - exponent)));
    return (__float_as_uint(value) >> 24 & 128) | ((exponent + 6) * 8 + q);
}
__device__ inline float bf16_value(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}
__device__ inline float round_bf16(float x) {
    unsigned b = __float_as_uint(x);
    return bf16_value((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
__device__ inline uint8_t pack4(float x, float scale) {
    if (scale == 0) return 0;
    float a = fabsf(x);
    unsigned mag = (a > .25f*scale) + (a >= .75f*scale) +
        (a > 1.25f*scale) + (a >= 1.75f*scale) + (a > 2.5f*scale) +
        (a >= 3.5f*scale) + (a > 5.f*scale);
    return mag | ((__float_as_uint(x) >> 28) & 8);
}
__device__ inline uint8_t expand4(unsigned code, uint8_t sf) {
    constexpr float levels[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    float mag = levels[code & 7] * unpack8(sf & 127);
    uint8_t sign = ((code << 4) ^ sf) & 128;
    return pack8(__half2float(__float2half_rn(mag))) | sign;
}
__device__ inline int64_t sf_index(int64_t center, int group, bool split) {
    return split ? (center / 32) * 256 + (group / 4) * 128 +
                   (center % 32) * 4 + group % 4 : center * 8 + group;
}
__device__ inline float wave_sum(float x) {
    for (int d = 32; d; d >>= 1) x += __shfl_xor(x, d, 64);
    return x;
}
}  // namespace msa2::indexer
