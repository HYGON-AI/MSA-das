#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace msa2_decode {
// Positive finite E4M3FN values are exact multiples of 1/512.
constexpr int e4m3_units(int code) {
    int e=code/8, m=code%8;
    return e ? (8+m)<<(e-1) : m;
}

constexpr int encode_product(int scale, int code) {
    constexpr int twice_fp4[]={0,1,2,3,4,6,8,12};
    int target=e4m3_units(scale)*twice_fp4[code];
    int lo=0,hi=126;
    while(lo<hi) {
        int mid=(lo+hi)/2;
        if(2*e4m3_units(mid)<target) lo=mid+1;
        else hi=mid;
    }
    if(!lo) return 0;
    int below=target-2*e4m3_units(lo-1), above=2*e4m3_units(lo)-target;
    return below<above || (below==above && lo%2) ? lo-1 : lo;
}

struct DecodeTable { uint64_t row[127]; };
constexpr DecodeTable make_decode_table() {
    DecodeTable table{};
    for(int scale=0;scale<127;++scale)
        for(int mag=0;mag<8;++mag)
            table.row[scale] |= uint64_t(encode_product(scale,mag))<<(8*mag);
    return table;
}
static __device__ __constant__ DecodeTable decode_table=make_decode_table();

// A normal group scale covers sixteen values. A lane decodes eight of them.
// v_perm selects four of the eight magnitudes in one operation.
#if defined(__gfx946__)
__device__ __forceinline__ uint32_t expand_four(uint32_t nibbles, uint64_t table, uint32_t sf_sign) {
    uint32_t spread=(nibbles | nibbles<<8) & 0x00ff00ffu;
    spread=(spread | spread<<4) & 0x0f0f0f0fu;
    uint32_t selector=spread & 0x07070707u;
    uint32_t signs=((spread & 0x08080808u)<<4)^sf_sign;
    return __builtin_amdgcn_perm(uint32_t(table>>32),uint32_t(table),selector) | signs;
}
__device__ __forceinline__ uint64_t expand_eight(uint32_t pairs,uint8_t sf) {
    if ((sf&127)==127) {
        uint64_t legacy=0;
        #pragma unroll
        for(int i=0;i<8;++i)
            legacy |= uint64_t(msa2::indexer::expand4((pairs>>(4*i))&15,sf))<<(8*i);
        return legacy;
    }
    uint64_t table=decode_table.row[sf&127];
    uint32_t sign=(sf&128)*0x01010101u;
    uint32_t lo=expand_four(pairs&65535,table,sign);
    uint32_t hi=expand_four(pairs>>16,table,sign);
    return uint64_t(lo) | uint64_t(hi)<<32;
}
#endif
} // namespace msa2_decode
