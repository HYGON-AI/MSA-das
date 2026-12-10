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
using Acc = float __attribute__((ext_vector_type(4)));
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
    alignas(16) Bytes k[128][256];
    alignas(16) Bytes v[192][128];
    int valid[128];
};
__device__ __forceinline__ void gather(const Params& p, Tile& buf, int row, int step,
                                        int length, int pos, int req, int writer) {
    const int lane = writer & 63;
    // Four lanes span the entire token row, 64 channels per lane.
    for (int token = writer / 4; token < 128; token += 64) {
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
        if ((lane&3)==0) buf.valid[token] = valid;
        int channel = (lane&3)*64;
        #pragma unroll
        for (int b=0;b<64;b+=8) {
            Pair chunk{};
            if (valid) chunk = load8(p.kv+base+channel+b);
            __builtin_memcpy(&buf.k[token][channel+b], &chunk, 8);
            if (channel>=64) {
                const Bytes* bytes = reinterpret_cast<const Bytes*>(&chunk);
                #pragma unroll
                for (int j=0;j<8;++j) buf.v[channel-64+b+j][token] = bytes[j];
            }
        }
    }
}

__device__ __forceinline__ void consume(const Tile& buf, const Pair (&q)[8], Acc (&o)[6][2],
                                         int lane, float alpha, float margin, float& m, float& l) {
    const int h = lane&15, quarter = lane>>4;
    Acc scores[4][2]{};
    #pragma unroll
    for (int half=0;half<2;++half) {
        #pragma unroll
        for (int g=0;g<2;++g) {
            int group=half*2+g;
            #pragma unroll
            for (int parity=0;parity<2;++parity) {
                #pragma unroll
                for (int k=0;k<8;++k) {
                    Pair b=load8(&buf.k[group*32+2*h+parity][32*k+quarter*8]);
                    scores[group][parity]=mma(q[k],b,scores[group][parity]);
                }
            }
        }
    }
    float high=-INFINITY;
    #pragma unroll
    for (int g=0;g<4;++g) {
        #pragma unroll
        for (int i=0;i<8;++i) {
            if (!buf.valid[g*32+quarter*8+i]) scores[g][i%2][i/2]=-INFINITY;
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
        #pragma unroll
        for (int v=0;v<6;++v) {
            #pragma unroll
            for (int parity=0;parity<2;++parity) {
                Pair b=load8(&buf.v[v*32+2*h+parity][g*32+quarter*8]);
                o[v][parity]=mma(packed,b,o[v][parity]);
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
    __shared__ Tile tile;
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
        __builtin_hcu_s_abarrier_init(2,12);
    }
    __syncthreads();
    for (int s=begin;s<end;++s) {
        const int step=rotate ? (s==0 ? n-1 : s-1) : s;
        if (producer) gather(p,tile,row,step,length,pos,req,threadIdx.x-256);
        meet<1>();
        if (!producer) consume(tile,q,o,lane,p.alpha,p.margin,m,l);
        meet<2>();
    }
    __syncthreads();
    if (wave==0) {
        __builtin_hcu_s_abarrier_inv(1);
        __builtin_hcu_s_abarrier_inv(2);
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
        attention<<<dim3(rows,splits),768,0,c10::cuda::getCurrentCUDAStream()>>>(p);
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
