#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "../common/center_codec.cuh"
#include <torch/library.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <climits>

namespace msa2_decode {
using at::Tensor;
using namespace msa2::indexer;
using BF = c10::BFloat16;

struct Params {
    const int *cu, *seq, *pages;
    const BF *key, *u;
    BF *ring;
    uint8_t *cache;
    void *scale;
    const uint8_t *q;
    float *scores;
    int *visible;
    int batch, rows, width, stride, init, local, page_count;
    int64_t code_pitch, scale_pitch;
    float alpha;
    const float *q_scale;
    bool split_layout;
};

__device__ int request_for(const Params& p, int row) {
    int low = 0, high = p.batch;
    while (low + 1 < high) {
        int mid = low + (high - low) / 2;
        if (p.cu[mid] <= row) low = mid;
        else high = mid;
    }
    return low;
}

__device__ int page_of(const Params& p, int b, int block) {
    return block/8 < p.width ? p.pages[int64_t(b)*p.width+block/8] : -1;
}

// One wave owns four pooled tokens, with two adjacent dimensions per lane.
template<bool K4>
__global__ void compress(Params p) {
    int row = blockIdx.x, b = request_for(p,row);
    int prefix = p.seq[b] - (p.cu[b+1] - p.cu[b]);
    int pos = prefix + row - p.cu[b];
    if ((pos & 15) != 15) return;
    int page = page_of(p,b,pos/16);
    if (page < 0 || page >= p.page_count) return;
    int c = threadIdx.x/64, lane = threadIdx.x%64, d = lane*2;
    int center = ((pos/16)%8)*4+c;
    float keys[4][2], logits[4], mx = -INFINITY;
    for (int t = 0; t < 4; ++t) {
        int token = pos-15+4*c+t;
        const BF *src = token < prefix ? p.ring+(int64_t(b)*32+(token%32))*128 :
            p.key+(int64_t(p.cu[b])+token-prefix)*128;
        keys[t][0] = float(src[d]);
        keys[t][1] = float(src[d+1]);
        float z = fmaf(keys[t][0],float(p.u[d]), keys[t][1]*float(p.u[d+1]));
        for (int n=32;n;n>>=1) z += __shfl_xor(z,n,64);
        logits[t] = z*0.08838834764831844f;
        mx = fmaxf(mx,logits[t]);
    }
    float denom = 0;
    for (float& z : logits) { z = expf(z-mx); denom += z; }
    float value[2] = {};
    for (int t=0;t<4;++t) {
        float prob = logits[t]/denom;
        for(int i=0;i<2;++i) value[i] = fmaf(prob,keys[t][i],value[i]);
    }
    for(float& x : value) x = float(BF(x));
    float peak = fmaxf(fabsf(value[0]),fabsf(value[1]));
    for (int n = K4 ? 4 : 32;n;n>>=1) peak = fmaxf(peak,__shfl_xor(peak,n,64));
    uint8_t* out = p.cache+int64_t(page)*p.code_pitch+center*(K4?64:128);
    if constexpr (K4) {
        uint8_t sc = pack8(peak*(1.f/6.f));
        if (!(lane%8)) static_cast<uint8_t*>(p.scale)[int64_t(page)*p.scale_pitch+
            sf_index(center,lane/8,p.split_layout)] = sc;
        float s = unpack8(sc);
        out[lane] = pack4(value[0],s) | (pack4(value[1],s)<<4);
    } else {
        float sc = peak==0 ? 1.f : fmaxf(peak/448.f,0x1p-126f);
        if (!lane) static_cast<float*>(p.scale)[int64_t(page)*p.scale_pitch+center] = sc;
        out[d] = peak==0 ? 0 : pack8(value[0]/sc);
        out[d+1] = peak==0 ? 0 : pack8(value[1]/sc);
    }
}

__global__ void retain_tail(Params p) {
    int row = blockIdx.x, b = request_for(p,row);
    if (row < p.cu[b+1]-32) return;
    int token = p.seq[b]-(p.cu[b+1]-row);
    int d = threadIdx.x;
    p.ring[(int64_t(b)*32+(token%32))*128+d] = p.key[int64_t(row)*128+d];
}

using Word2 = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));

template<bool K4>
__global__ void score(Params p) {
#if defined(__gfx946__)
    const int lane = threadIdx.x%64;
    int row = blockIdx.y;
    int b = request_for(p,row);
    int local_block = (p.seq[b]-(p.cu[b+1]-row))/16;
    if (threadIdx.x==0 && blockIdx.x==0) p.visible[row] = local_block+1;
    int first = blockIdx.x*16+(threadIdx.x/64)*4;
    if (first >= p.stride) return;
    int end = local_block+1-max(p.local,1);
    int src_block = first+(lane%16)/4;
    bool valid = src_block>=p.init && src_block<end && src_block<p.stride;
    int page = valid ? page_of(p,b,src_block) : -1;
    valid &= page>=0 && page<p.page_count;
    int center = (src_block%8)*4+lane%4;
    Acc acc = {};
    if (first+3>=p.init && first<end) {
        for (int k=0;k<128;k+=32) {
            int d = k+(lane/16)*8;
            Word2 qv,kv = {};
            __builtin_memcpy(&qv,p.q+(int64_t(row)*16+lane%16)*128+d,8);
            if (valid) {
                const uint8_t* src = p.cache+int64_t(page)*p.code_pitch+center*(K4?64:128);
                if constexpr (K4) {
                    uint8_t sc = static_cast<uint8_t*>(p.scale)[int64_t(page)*p.scale_pitch+
                        sf_index(center,d/16,p.split_layout)];
                    uint8_t bytes[8];
                    for(int i=0;i<8;i+=2) {
                        int pair = src[(d+i)/2];
                        bytes[i] = expand4(pair&15,sc);
                        bytes[i+1] = expand4(pair>>4,sc);
                    }
                    __builtin_memcpy(&kv,bytes,8);
                } else __builtin_memcpy(&kv,src+d,8);
            }
            asm("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0"
                : "+v"(acc) : "v"(qv), "v"(kv));
        }
    }
    for(int j=0;j<4;++j) {
        int block = first+j;
        float z = acc[j];
        for(int n=8;n;n>>=1) z=fmaxf(z,__shfl_xor(z,n,16));
        int output_page = block>=p.init && block<end && block<p.stride ? page_of(p,b,block) : -1;
        bool live = output_page>=0 && output_page<p.page_count;
        if constexpr (!K4) {
            if(live) z *= static_cast<float*>(p.scale)[int64_t(output_page)*p.scale_pitch+
                (block%8)*4+lane/16];
        }
        z=fmaxf(z,__shfl_xor(z,16,64));
        z=fmaxf(z,__shfl_xor(z,32,64));
        if (!lane && block<p.stride) {
            z *= p.alpha;
            if(p.q_scale) z *= *p.q_scale;
            p.scores[int64_t(row)*p.stride+block] = live ? z : (K4 ? -1.e30f : -INFINITY);
        }
    }
#endif
}

std::tuple<Tensor,Tensor> run(const Tensor& q, const Tensor& key,const Tensor& u,
    const Tensor& ring,const Tensor& cache,const Tensor& scales,const Tensor& cu,
    const Tensor& seq,const Tensor& pages,int64_t stride,int64_t init,int64_t local,
    double sm_scale,const c10::optional<Tensor>& q_scale) {
    const bool k4 = cache.scalar_type()==at::kByte;
    auto check = [&](const Tensor& t,at::ScalarType type) {
        TORCH_CHECK(t.is_cuda() && t.device()==q.device() && t.scalar_type()==type && t.is_contiguous(),
            "invalid device, dtype or strides in Stage1 decode");
    };
    check(q,at::kFloat8_e4m3fn); check(key,at::kBFloat16); check(u,at::kBFloat16);
    check(ring,at::kBFloat16); check(cu,at::kInt); check(seq,at::kInt); check(pages,at::kInt);
    int64_t rows=q.size(0), batch=seq.numel();
    TORCH_CHECK(seq.dim()==1 && pages.dim()==2 && pages.size(0)==batch && cu.dim()==1 &&
        cu.numel()==batch+1 && q.dim()==3 && q.size(1)==16 && q.size(2)==128 &&
        ((key.dim()==2 && key.size(1)==128) || (key.dim()==3 && key.size(1)==1 && key.size(2)==128)) &&
        key.size(0)==rows && u.dim()==1 && u.numel()==128 &&
        ring.dim()==3 && ring.size(0)==batch && ring.size(1)==32 && ring.size(2)==128,
        "invalid query/cache metadata shapes");
    TORCH_CHECK(cache.dim()==3 && cache.size(1)==32 && cache.size(2)==(k4?64:128) &&
        cache.is_cuda() && cache.device()==q.device() && (k4 || cache.scalar_type()==at::kFloat8_e4m3fn) &&
        cache.stride(2)==1 && cache.stride(1)==cache.size(2) && cache.stride(0)>=32*cache.size(2),
        "invalid cache layout");
    const bool split = k4 && scales.dim()==4;
    const auto np = cache.size(0);
    TORCH_CHECK(scales.is_cuda() && scales.device()==q.device() && scales.size(0)==np &&
        scales.scalar_type()==(k4?at::kByte:at::kFloat) &&
        ((!k4 && scales.dim()==2 && scales.size(1)==32 && scales.stride(1)==1) ||
         (k4 && !split && scales.dim()==3 && scales.size(1)==32 && scales.size(2)==8 &&
          scales.stride(1)==8 && scales.stride(2)==1) ||
         (split && scales.size(1)==2 && scales.size(2)==32 && scales.size(3)==4 &&
          scales.stride(1)==128 && scales.stride(2)==4 && scales.stride(3)==1)) &&
        scales.stride(0)>=(k4?256:32), "invalid scale cache layout");
    TORCH_CHECK(pages.size(1)<=INT_MAX/16 && stride>=pages.size(1)*8 && stride<=INT_MAX-16 &&
        init>=0 && init<=INT_MAX && local>=0 && local<=INT_MAX && batch<INT_MAX &&
        np<=INT_MAX && rows<=65535 && (!rows || batch>0) && std::isfinite(sm_scale) &&
        sm_scale>0 && std::isfinite(float(sm_scale)*1.4426950408889634f),
        "unsupported decode capacity or scale");
    if(q_scale) { check(*q_scale,at::kFloat); TORCH_CHECK(q_scale->dim()==1 && q_scale->numel()==1); }
    c10::cuda::CUDAGuard guard(q.device());
    hipDeviceProp_t props{};
    TORCH_CHECK(hipGetDeviceProperties(&props,q.get_device())==hipSuccess &&
        std::string(props.gcnArchName).substr(0,6)=="gfx946","Stage1 decode requires gfx946");
    auto out=at::empty({rows,stride},q.options().dtype(at::kFloat));
    auto vis=at::empty({rows},seq.options());
    if(!rows) return {out,vis};
    TORCH_CHECK(stride>0);
    Params p{cu.data_ptr<int>(),seq.data_ptr<int>(),pages.data_ptr<int>(),key.data_ptr<BF>(),
        u.data_ptr<BF>(),ring.data_ptr<BF>(),static_cast<uint8_t*>(cache.data_ptr()),scales.data_ptr(),
        static_cast<const uint8_t*>(q.data_ptr()),out.data_ptr<float>(),vis.data_ptr<int>(),
        int(batch),int(rows),int(pages.size(1)),int(stride),int(init),int(local),int(np),
        cache.stride(0),scales.stride(0),float(sm_scale)*1.4426950408889634f,
        q_scale ? q_scale->data_ptr<float>() : nullptr,split};
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if(k4) {
        compress<true><<<rows,256,0,stream>>>(p);
    } else {
        compress<false><<<rows,256,0,stream>>>(p);
    }
    auto check_launch=[](){auto e=hipGetLastError(); TORCH_CHECK(e==hipSuccess,hipGetErrorString(e));};
    check_launch();
    retain_tail<<<rows,128,0,stream>>>(p);
    check_launch();
    dim3 grid((stride+15)/16,rows);
    if(k4) {
        score<true><<<grid,256,0,stream>>>(p);
    } else {
        score<false><<<grid,256,0,stream>>>(p);
    }
    check_launch();
    return {out,vis};
}

TORCH_LIBRARY_FRAGMENT(msa2,m) {
    m.def("stage1_decode(Tensor q, Tensor key, Tensor u, Tensor(a!) ring, Tensor(b!) cache, Tensor(c!) scales, Tensor cu, Tensor seq, Tensor pages, int stride, int init=1, int local=9, float sm_scale=0.08838834764831844, Tensor? q_scale=None) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(msa2,CUDA,m) {
    m.impl("stage1_decode", TORCH_FN(run));
}
}  // namespace msa2_decode

