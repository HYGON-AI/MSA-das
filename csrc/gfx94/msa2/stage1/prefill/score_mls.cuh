// Matrix-load descriptor, address swizzle and DS operand layout adapted from
// Hygon gfx946/include/decode/f8/fp8_qk_gemm_utils_gfx946.h.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace msa2::indexer {
namespace mls {
#if defined(__gfx946__)
using Quad = uint32_t __attribute__((ext_vector_type(4)));

// A 16x128 operand writes 1024 bytes at offset and at offset+4096.
__device__ __forceinline__ int slot(int group) {
    return (group/4)*8192 + (group%4)*1024;
}
__device__ __forceinline__ void load_operand(const uint8_t* ptr, uint32_t addr) {
    const uintptr_t base=uintptr_t(ptr);
    Quad descriptor={uint32_t(base),uint32_t(base>>32),128,0};
    addr |= 0x80000000U;
    asm volatile("s_nop 0\n\tmatrix_load_128x16_b8 %0, %1, moffset:0 t bps lds"
                 :: "s"(descriptor),"s"(addr) : "memory");
}
__device__ __forceinline__ Quad read_operand(uint32_t addr) {
    Quad value;
    asm volatile("ds_read_matrix_trans_format %0, %1 offset:0 element:1 row:3 col:1 alt:0"
                 : "=v"(value) : "s"(addr) : "memory");
    return value;
}
__device__ __forceinline__ uint64_t pair(Quad v, int n) {
    return uint64_t(v[n*2]) | (uint64_t(v[n*2+1])<<32);
}
#endif
} // namespace mls

// 16 queries x 128 sparse blocks. Eight waves consume disjoint groups of 16
// centers and share all 16 queries. The four key slabs recycle the same LDS.
__global__ void score_mls(const uint8_t* q, const uint8_t* cache, const float* scales,
        const int* table, const int* request, const int* position, int rows,
        int64_t cols, int64_t pages, int stride, int init, int recent, float alpha,
        const float* qscale, float* out, int* lengths, int stripe) {
#if defined(__gfx946__)
    __shared__ __align__(256) uint8_t operands[49152];
    __shared__ int row_end[16];
    const int r0=(blockIdx.y*stripe+blockIdx.x%stripe)*16;
    if(r0>=rows) return;
    const int wave=__builtin_amdgcn_readfirstlane(threadIdx.x/64),lane=threadIdx.x%64;
    const int first_page=(blockIdx.x/stripe)*16;
    const int count=min(16, rows-r0);
    if(threadIdx.x<count) {
        int r=r0+threadIdx.x;
        int visible=position[r]<0 ? 0 : position[r]/16+1;
        row_end[threadIdx.x]=request[r]==0 ? visible-max(1,recent) : 0;
        if(first_page==0) lengths[r]=visible;
    }
    const uint32_t lds=uint32_t(uintptr_t(operands));
    #pragma unroll
    for (int i=0;i<2;++i){
        int r=wave+8*i;
        if (r<count) mls::load_operand(q+int64_t(r0+r)*2048,lds+mls::slot(r));
    }
    const float qf=qscale ? *qscale : 1.f;
    const float mask=scales ? -INFINITY : -1.e30f;
    const uint32_t key_slot=lds+32768+mls::slot(wave);
    for (int tile=0;tile<4;++tile) {
        // Every wave observes the same page-range termination condition.
        if (int64_t(first_page+tile*4)*8>=stride) break;
        int page=first_page+tile*4+wave/2;
        int b0=page*8+(wave%2)*4;
        int phys=page<cols ? __builtin_amdgcn_readfirstlane(table[page]) : -1;
        bool mapped=phys>=0 && phys<pages;
        int64_t center0=int64_t(phys)*32+(wave%2)*16;
        if(mapped) mls::load_operand(cache+center0*128,key_slot);
        asm volatile("s_waitcnt_vbcnt 0" ::: "memory");
        __syncthreads();
        mls::Quad keys[2]{};
        if(mapped) {
            keys[0]=mls::read_operand(key_slot);
            keys[1]=mls::read_operand(key_slot+4096);
        }
        float sf=mapped && scales ? scales[center0+lane%16] : 1.f;
        for (int r=0; r<count; ++r) {
            int end=row_end[r];
            fragment::Acc a{};
            if(mapped && b0<end && b0+3>=init) {
                int query_slot=lds+mls::slot(r);
                mls::Quad query[2]={mls::read_operand(query_slot),mls::read_operand(query_slot+4096)};
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                #pragma unroll
                for(int k=0;k<4;++k)
                    a=fragment::dot(mls::pair(keys[k/2],k%2),mls::pair(query[k/2],k%2),a);
            }
            float z=fragment::block_max(a,sf);
            int b=b0+(lane%16)/4;
            if(lane<16 && !(lane%4) && b<stride)
                out[int64_t(r0+r)*stride+b]=mapped && b>=init && b<end ? (z*alpha)*qf : mask;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __syncthreads();
    }
#endif
}
} // namespace msa2::indexer
