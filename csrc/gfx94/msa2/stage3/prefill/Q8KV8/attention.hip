#include "../../common/q8kv8.h"
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

namespace msa2::stage3 {
namespace {
using Bytes = unsigned char;
using Pair = int __attribute__((ext_vector_type(2)));
using Fragment = int __attribute__((ext_vector_type(4)));
using Acc = float __attribute__((ext_vector_type(4)));
constexpr int TwoSlotBytes=2*(128*256+256); // 256-byte-aligned ring slots
struct Params {
    const Bytes *q, *kv;
    const int *tokens, *lengths, *request, *position, *seq, *table;
    void *out;
    float *lse;
    int64_t stride, table_width, capacity, requests;
    float scale, alpha, margin;
    int splits;
    bool paged;
};

#if defined(__gfx946__)
template<int Id>
__device__ __forceinline__ void meet() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int state = __builtin_hcu_s_abarrier_arrive_cnt(Id, 1);
    while (!__builtin_hcu_s_abarrier_test_wait(Id, state)) {
        asm volatile("s_nop 1" ::: "memory");
    }
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ Pair load8(const Bytes* ptr) {
    Pair result;
    __builtin_memcpy(&result, ptr, sizeof(result));
    return result;
}
__device__ __forceinline__ Acc mma(Pair a, Pair b, Acc c) {
    using Eight = signed char __attribute__((ext_vector_type(8)));
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        __builtin_bit_cast(Eight,a),__builtin_bit_cast(Eight,b),c,1,0);
}
__device__ __forceinline__ unsigned short bf16(float value) {
    const auto bits = __float_as_uint(value);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
struct Tile {
    alignas(256) Bytes data[4][4][2048]; // 4 N32 groups x 4 D64 panels
    uint32_t valid[4];
};

// MSA1 prefill_fp8_layout_probe: one rearranged 64x32 B8 LDS panel serves
// both orientations. ALT2 yields adjacent parity fragments in the same read.
template<bool Transpose>
__device__ __forceinline__ Fragment read_panel(uint32_t address) {
    Fragment result;
    if constexpr (Transpose) {
        asm volatile("s_nop 0\n\t"
                     "ds_read_matrix_trans_format %0, %1 offset:0 element:1 row:2 col:2 alt:1"
                     : "=v"(result) : "s"(address) : "memory");
    } else {
        asm volatile("s_nop 0\n\t"
                     "ds_read_matrix_format %0, %1 offset:0 element:1 row:2 col:2 alt:1"
                     : "=v"(result) : "s"(address) : "memory");
    }
    return result;
}

__device__ __forceinline__ Pair parity_operand(Fragment f, int parity) {
    return Pair{f[2*parity], f[2*parity+1]};
}

__device__ __forceinline__ uint32_t panel_address(const Tile& tile, int group, int panel) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&tile.data[group][panel][0]));
}

// Use the MSA1 load_fp8_64x16 R0/T1 descriptor. Each load fills 16 rows of
// one D64 panel; two independent sparse blocks form the N32 DS fragment.
__device__ __forceinline__ void load_dense_block(const Bytes* source, const Tile& tile,
                                                  int group, int half) {
    using Descriptor = unsigned __attribute__((ext_vector_type(4)));
    #pragma unroll
    for (int panel=0; panel<4; ++panel) {
        const uint64_t base=reinterpret_cast<uintptr_t>(source+64*panel) & 0xffffffffffffull;
        const Descriptor descriptor={uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(base))),
                                     uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(base>>32))),256u,0u};
        const uint32_t dst=__builtin_amdgcn_readfirstlane(panel_address(tile,group,panel)+1024*half);
        asm volatile("matrix_load_64x16_b8 %0, %1, moffset:0 t lds"
                     :: "s"(descriptor), "s"(dst) : "memory");
    }
}

__device__ __forceinline__ const Bytes* block_source(const Params& p, int req, int first) {
    if (p.paged) {
        if (first/128>=p.table_width) return nullptr;
        const int page=p.table[int64_t(req)*p.table_width+first/128];
        if (page<0 || page>=p.capacity) return nullptr;
        return p.kv + page*p.stride + (first%128)*256;
    }
    const int64_t physical=int64_t(p.table[req])+first;
    if (physical<0 || physical+16>p.capacity) return nullptr;
    return p.kv + physical*256;
}
__device__ __forceinline__ void gather(const Params& p, Tile& buf, int row, int step,
                                        int length, int pos, int req, int writer) {
    const int lane = writer & 63;
    const int group=writer/64;
    const int start=(step*4+group)*32;
    if (start+32<=length*16 && req>=0 && req<p.requests) {
        const int id=p.tokens[int64_t(row)*2048 + start + (lane&31)];
        const int first=__builtin_amdgcn_readlane(id,0);
        const int second=__builtin_amdgcn_readlane(id,16);
        const int block=(lane&16) ? second : first;
        const bool ok=block>=0 && (block&15)==0 && int64_t(id)==int64_t(block)+(lane&15)
                      && id<=pos && id<p.seq[req];
        if (__ballot(ok)==~0ull) {
            const Bytes* a=block_source(p,req,first);
            const Bytes* b=block_source(p,req,second);
            if (a && b && ((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(b))&15)==0) {
                load_dense_block(a,buf,group,0);
                load_dense_block(b,buf,group,1);
                if (lane==0) buf.valid[group]=~0u;
                // The non-BPS matrix_load writes LDS in the VM completion domain.
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                return;
            }
        }
    }
    // Unaligned, arbitrary or partially valid lists remain exact token gathers.
    uint32_t mask=0;
    for (int sub=0;sub<2;++sub) {
        const int token=group*32+sub*16+lane/4;
        const int slot = step * 128 + token;
        int t = slot < length*16 ? p.tokens[int64_t(row)*2048 + slot] : -1;
        bool valid = t >= 0 && t <= pos && req >= 0 && req < p.requests;
        valid = valid && t < p.seq[req];
        int64_t base = 0;
        if (valid && p.paged) {
            int page = (t/128 < p.table_width) ? p.table[req*p.table_width+t/128] : -1;
            valid = page >= 0 && page < p.capacity;
            if (valid) base = page*p.stride + (t%128)*256;
        } else if (valid) {
            const int64_t physical = int64_t(p.table[req])+t;
            valid = physical >= 0 && physical < p.capacity;
            if (valid) base = physical*256;
        }
        // Four lanes read one token. Pack their flags in slot order for the
        // QK consumer, including noncontiguous holes and masked tail tokens.
        const int bit=__shfl(int(valid),(lane&15)*4,64);
        mask |= (uint32_t(__ballot(bit))&0xffffu) << (16*sub);
        const int panel = lane & 3;
        const uint32_t panel_base = panel_address(buf, token/32, panel);
        #pragma unroll
        for (int b=0; b<64; b+=16) {
            Fragment values{};
            if (valid) __builtin_memcpy(&values, p.kv + base + panel*64 + b, 16);
            const uint32_t logical = panel_base + (token%32)*64 + b;
            const uint32_t physical = logical ^ ((logical >> 4) & 0xf0u);
            asm volatile("ds_write_b128 %0, %1" :: "v"(physical), "v"(values) : "memory");
        }
    }
    if (lane==0) buf.valid[group]=mask;
}

__device__ __forceinline__ void consume(const Tile& buf, const Pair (&q)[8], Acc (&o)[6][2],
                                         int lane, float alpha, float margin, float& m, float& l) {
    const int quarter = lane>>4;
    Acc scores[4][2]{};
    #pragma unroll
    for (int group=0; group<4; ++group) {
        Fragment low[4], high[4];
        #pragma unroll
        for (int panel=0; panel<4; ++panel) {
            const auto address = panel_address(buf,group,panel);
            low[panel]=read_panel<true>(address);
            high[panel]=read_panel<true>(address+32);
        }
        asm volatile("s_waitcnt lgkmcnt(0)"
                     : "+v"(low[0]),"+v"(high[0]),"+v"(low[1]),"+v"(high[1]),
                       "+v"(low[2]),"+v"(high[2]),"+v"(low[3]),"+v"(high[3]) :: "memory");
        #pragma unroll
        for (int panel=0; panel<4; ++panel) {
            #pragma unroll
            for (int parity=0;parity<2;++parity) {
                auto acc=mma(q[2*panel],parity_operand(low[panel],parity),scores[group][parity]);
                scores[group][parity]=mma(q[2*panel+1],parity_operand(high[panel],parity),acc);
            }
        }
    }
    float high=-INFINITY;
    #pragma unroll
    for (int g=0;g<4;++g) {
        const uint32_t valid=buf.valid[g]>>(quarter*8);
        #pragma unroll
        for (int i=0;i<8;++i) {
            if (!(valid&(1u<<i))) scores[g][i%2][i/2]=-INFINITY;
            high=fmaxf(high,scores[g][i%2][i/2]);
        }
    }
    high=fmaxf(high,__shfl_xor(high,16));
    high=fmaxf(high,__shfl_xor(high,32));
    if (high==-INFINITY) return;
    const float next = high > m+margin ? high : m;
    const float rho = m==-INFINITY ? 0.f : exp2f(alpha*(m-next));
    m=next;
    const float offset=fmaf(-m,alpha,4.f);
    float sum=0;
    #pragma unroll
    for (int v=0;v<6;++v) {
        o[v][0]*=rho;
        o[v][1]*=rho;
    }
    #pragma unroll
    for (int g=0;g<4;++g) {
        Pair packed{};
        #pragma unroll
        for (int j=0;j<4;++j) {
            float a=exp2f(fmaf(scores[g][0][j],alpha,offset));
            float b=exp2f(fmaf(scores[g][1][j],alpha,offset));
            sum+=a+b;
            if (j%2==0) packed[j/2]=__builtin_hcu_cvt_pk_fp8_f32(a,b,0,false);
            else packed[j/2]=__builtin_hcu_cvt_pk_fp8_f32(a,b,packed[j/2],true);
        }
        Fragment low[3], high[3];
        #pragma unroll
        for (int panel=0; panel<3; ++panel) {
            const auto address=panel_address(buf,g,panel+1);
            low[panel]=read_panel<false>(address);
            high[panel]=read_panel<false>(address+32);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(low[0]),"+v"(high[0]),"+v"(low[1]),
                     "+v"(high[1]),"+v"(low[2]),"+v"(high[2]) :: "memory");
        #pragma unroll
        for (int panel=0;panel<3;++panel) {
            const int v=2*panel;
            #pragma unroll
            for (int parity=0;parity<2;++parity) {
                o[v][parity]=mma(packed,parity_operand(low[panel],parity),o[v][parity]);
                o[v+1][parity]=mma(packed,parity_operand(high[panel],parity),o[v+1][parity]);
            }
        }
    }
    sum+=__shfl_xor(sum,16);
    sum+=__shfl_xor(sum,32);
    l=l*rho+sum;
}
#endif

__global__ __launch_bounds__(768,1) void attention(Params p) {
#if defined(__gfx946__)
    static_assert(2*sizeof(Tile)==TwoSlotBytes, "update the launch reservation with the LDS layout");
    extern __shared__ __align__(256) unsigned char storage[];
    Tile* tiles=reinterpret_cast<Tile*>(storage);
    const int row=blockIdx.x, split=blockIdx.y;
    const int wave=threadIdx.x/64, lane=threadIdx.x%64;
    const bool producer=wave>=4 && wave<8;
    const int head=(wave<4 ? wave : wave-4)*16+(lane&15);
    const int length=min(max(p.lengths[row],0),128);
    const int n=(length+7)/8, begin=n*split/p.splits, end=n*(split+1)/p.splits;
    const int pos=p.position[row], req=p.request[row];
    const bool rotate=(length%8)!=0 || (pos&15)!=15;
    Pair q[8];
    Acc o[6][2]{};
    float l=0, m=-INFINITY;
    if (!producer) {
        #pragma unroll
        for (int k=0;k<8;++k) q[k]=load8(p.q+(int64_t(row)*128+head)*256+k*32+(lane>>4)*8);
    }
    if (wave==0) {
        __builtin_hcu_s_abarrier_init(1,12);
    }
    __syncthreads();
    if (begin<end) {
        const int first=rotate ? (begin==0 ? n-1 : begin-1) : begin;
        if (producer) gather(p,tiles[0],row,first,length,pos,req,threadIdx.x-256);
        meet<1>();
        for (int s=begin; s<end; ++s) {
            const int slot=(s-begin)&1;
            if (producer) {
                if (s+1<end) {
                    const int next=rotate ? s : s+1;
                    gather(p,tiles[slot^1],row,next,length,pos,req,threadIdx.x-256);
                }
            } else {
                consume(tiles[slot],q,o,lane,p.alpha,p.margin,m,l);
            }
            // Complete reads on slot and writes on its opposite before the
            // next iteration can refill slot. All twelve waves participate.
            meet<1>();
        }
    }
    __syncthreads();
    if (wave==0) {
        __builtin_hcu_s_abarrier_inv(1);
    }
    if (!producer) {
        const int64_t entry=(int64_t(row)*p.splits+split)*128+head;
        if (lane<16) p.lse[entry]=l>0 ? p.scale*m+logf(l)-4.f*0.6931471805599453f : -INFINITY;
        #pragma unroll
        for (int v=0;v<6;++v) {
            #pragma unroll
            for (int i=0;i<8;++i) {
                int64_t index=entry*192+v*32+(lane>>4)*8+i;
                float value=l>0 ? o[v][i%2][i/2]/l : 0.f;
                if (p.splits==1) static_cast<unsigned short*>(p.out)[index]=bf16(value);
                else static_cast<float*>(p.out)[index]=value;
            }
        }
    }
#else
    __builtin_trap();
#endif
}
} // namespace

std::tuple<at::Tensor,at::Tensor> q8kv8_attention(const at::Tensor& q,const at::Tensor& kv,
    const at::Tensor& tokens,const at::Tensor& lengths,const at::Tensor& request,
    const at::Tensor& position,const at::Tensor& seq,const at::Tensor& table,double scale,int64_t splits) {
    TORCH_CHECK(q.is_cuda() && q.dim()==3 && q.size(1)==128 && q.size(2)==256 &&
                q.is_contiguous() && q.scalar_type()==at::kFloat8_e4m3fn,"expected contiguous E4M3FN Q[R,128,256]");
    c10::DeviceGuard guard(q.device());
    auto check_gpu=[&](const at::Tensor& t) {TORCH_CHECK(t.device()==q.device(),"device mismatch");};
    check_gpu(kv);
    TORCH_CHECK(kv.dim()==3 && kv.size(2)==256 && (kv.size(1)==1 || kv.size(1)==128) &&
                kv.stride(2)==1 && kv.scalar_type()==q.scalar_type(),"invalid KV cache");
    bool paged=kv.size(1)==128;
    TORCH_CHECK(paged ? kv.stride(1)==256 && kv.stride(0)>=32768 : kv.is_contiguous(),"invalid KV stride");
    int64_t rows=q.size(0);
    TORCH_CHECK(splits==1 || splits==2 || splits==4 || splits==8,"unsupported split count");
    for (auto t:{tokens,lengths,request,position,seq,table}) {
        check_gpu(t);
        TORCH_CHECK(t.is_contiguous() && t.scalar_type()==at::kInt,"metadata must be contiguous int32");
    }
    TORCH_CHECK(rows<=INT_MAX && tokens.dim()==2 && tokens.size(0)==rows && tokens.size(1)==2048,"expected indices[R,2048]");
    for (auto t:{lengths,request,position}) TORCH_CHECK(t.dim()==1 && t.numel()==rows,"invalid row metadata");
    TORCH_CHECK(seq.dim()==1 && (paged ? table.dim()==2 && table.size(0)==seq.numel() :
                table.dim()==1 && table.numel()==seq.numel()+1),"invalid address table");
    const float sm=static_cast<float>(scale),alpha=sm*1.4426950408889634f, margin=4.6f/alpha;
    TORCH_CHECK(alpha>0 && std::isfinite(margin) && margin>0 && double(alpha)*134217728.0<FLT_MAX,"unsupported sm_scale");
    auto result=at::empty(splits==1 ? std::vector<int64_t>{rows,128,192} : std::vector<int64_t>{rows,splits,128,192},
                          q.options().dtype(splits==1 ? at::kBFloat16 : at::kFloat));
    auto lse=at::empty(splits==1 ? std::vector<int64_t>{rows,128} : std::vector<int64_t>{rows,splits,128},q.options().dtype(at::kFloat));
    if (rows) {
        hipDeviceProp_t device{};
        C10_HIP_CHECK(hipGetDeviceProperties(&device,q.get_device()));
        TORCH_CHECK(std::string(device.gcnArchName).rfind("gfx946",0)==0,"Q8KV8 stage3 requires gfx946");
        Params p{static_cast<const Bytes*>(q.data_ptr()),static_cast<const Bytes*>(kv.data_ptr()),
                 tokens.data_ptr<int>(),lengths.data_ptr<int>(),request.data_ptr<int>(),position.data_ptr<int>(),
                 seq.data_ptr<int>(),table.data_ptr<int>(),result.data_ptr(),lse.data_ptr<float>(),kv.stride(0),
                 paged?table.size(1):0,kv.size(0),seq.numel(),sm,alpha,margin,int(splits),paged};
        // gfx946 has 128 KiB of LDS per CU. The driver requires an explicit
        // opt-in for allocations larger than 64 KiB.
        static thread_local int configured_device=-1;
        if (configured_device!=q.get_device()) {
            C10_HIP_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(attention),
                hipFuncAttributeMaxDynamicSharedMemorySize,TwoSlotBytes));
            configured_device=q.get_device();
        }
        attention<<<dim3(rows,splits),768,TwoSlotBytes,c10::cuda::getCurrentCUDAStream()>>>(p);
        C10_HIP_CHECK(hipGetLastError());
    }
    return {result,lse};
}
} // namespace msa2::stage3

TORCH_LIBRARY_FRAGMENT(msa2, m) {
    m.def("stage3_q8kv8(Tensor q, Tensor kv, Tensor tokens, Tensor lengths, Tensor request, Tensor position, Tensor seq_lens, Tensor address_table, float sm_scale=0.0625, int splits=1) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(msa2, CUDA, m) {
    m.impl("stage3_q8kv8",TORCH_FN(msa2::stage3::q8kv8_attention));
}
