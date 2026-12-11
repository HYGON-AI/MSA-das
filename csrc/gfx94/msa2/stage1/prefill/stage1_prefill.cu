#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPGuard.h>
#include <torch/library.h>
#include "../common/center_codec.cuh"
#include "../common/score_fragment.cuh"
#include "score_mls.cuh"
#include <limits.h>
#include <cmath>
#include <string>

namespace msa2::indexer {
using at::Tensor;
using Pair = std::tuple<Tensor, Tensor>;
using Words = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));

template<bool Packed>
__global__ void compress_kernel(const uint16_t* raw, const uint16_t* u,
        const int64_t* tasks, int64_t rows, int64_t blocks, uint8_t* cache,
        void* scales, bool split) {
    int64_t src = tasks[2LL*blockIdx.x], dst = tasks[2LL*blockIdx.x + 1];
    if (src < 0 || src > rows - 16 || dst < 0 || dst >= blocks) return;
    int window = threadIdx.x / 64, lane = threadIdx.x % 64, d = 2*lane;
    int64_t center = dst*4 + window;
    float x[4][2], logits[4], max_logit = -INFINITY;
    float u0 = bf16_value(u[d]), u1 = bf16_value(u[d+1]);
    for (int j = 0; j < 4; ++j) {
        auto row = raw + (src + window*4 + j)*128;
        x[j][0] = bf16_value(row[d]);
        x[j][1] = bf16_value(row[d+1]);
        logits[j] = wave_sum(fmaf(x[j][0], u0, x[j][1]*u1)) * 0x1.6a09e6p-4f;
        max_logit = fmaxf(max_logit, logits[j]);
    }
    float sum = 0.f;
    for (float& val : logits) { val = expf(val - max_logit); sum += val; }
    float a = 0.f, b = 0.f;
    for (int j = 0; j < 4; ++j) {
        float weight = logits[j]/sum;
        a = fmaf(weight, x[j][0], a);
        b = fmaf(weight, x[j][1], b);
    }
    a = round_bf16(a);
    b = round_bf16(b);
    float peak = fmaxf(fabsf(a), fabsf(b));
    for (int mask = Packed ? 4 : 32; mask; mask >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, mask, 64));
    if constexpr (Packed) {
        uint8_t sf = pack8(peak * 0x1.555556p-3f);
        if (!(lane % 8)) static_cast<uint8_t*>(scales)[sf_index(center, lane/8, split)] = sf;
        float s = unpack8(sf);
        cache[center*64 + lane] = pack4(a,s) | (pack4(b,s) << 4);
    } else {
        float s = peak == 0.f ? 1.f : fmaxf(peak/448.f, FLT_MIN);
        if (lane == 0) static_cast<float*>(scales)[center] = s;
        cache[center*128 + d] = peak == 0.f ? 0 : pack8(a/s);
        cache[center*128 + d+1] = peak == 0.f ? 0 : pack8(b/s);
    }
}

__global__ void expand_kernel(const uint8_t* packed, const uint8_t* scales,
        const int64_t* tasks, int64_t src_blocks, int64_t dst_blocks, bool split, uint8_t* out) {
    // Each task converts one complete physical block to a caller-owned workspace block.
    int64_t src = tasks[2LL*blockIdx.x], dst = tasks[2LL*blockIdx.x+1];
    if (src < 0 || src >= src_blocks || dst < 0 || dst >= dst_blocks) return;
    int lane = threadIdx.x % 64, w = threadIdx.x / 64;
    int64_t center = src*4+w;
    uint8_t byte = packed[center*64+lane], sf = scales[sf_index(center,lane/8,split)];
    auto target = out + (dst*4+w)*128 + 2*lane;
    target[0] = expand4(byte & 15, sf);
    target[1] = expand4(byte >> 4, sf);
}

__global__ void score_kernel(const uint8_t* q, const uint8_t* cache, const float* scale,
        const int* page, const int* request, const int* position, int64_t batch,
        int64_t cols, int64_t pages, int stride, int init, int recent, float alpha,
        const float* qscale, float* out, int* length) {
#if defined(__gfx946__)
    // One wave covers four sparse blocks. A holds 16 heads, B holds 16 centers.
    int lane = threadIdx.x % 64;
    int tile = blockIdx.x*16 + (threadIdx.x/64)*4;
    int64_t row = blockIdx.y;
    int req = request[row], visible = position[row] < 0 ? 0 : position[row]/16 + 1;
    if (!blockIdx.x && !threadIdx.x) length[row] = visible;
    if (tile >= stride) return;
    int end = visible - max(1,recent);
    int b = tile + (lane % 16)/4;
    int phys = (req >= 0 && req < batch && b >= init && b < end && b < stride && b/8 < cols)
        ? page[int64_t(req)*cols+b/8] : -1;
    bool valid = phys >= 0 && phys < pages;
    int64_t center = valid ? (int64_t(phys)*8 + b%8)*4 + lane%4 : 0;
    Acc logits = {};
    if (tile < end && tile+3 >= init) {
        for (int k = 0; k < 4; ++k) {
            int d = k*32 + (lane/16)*8;
            Words a, operand = {};
            __builtin_memcpy(&a, q+(row*16+lane%16)*128+d, 8);
            if (valid) __builtin_memcpy(&operand,cache+center*128+d,8);
            using Bytes = signed char __attribute__((ext_vector_type(8)));
            logits = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                __builtin_bit_cast(Bytes,a),__builtin_bit_cast(Bytes,operand),logits,0,0);
        }
    }
    for (int j = 0; j < 4; ++j) {
        int block = tile+j;
        if (block >= stride) break;
        float best = logits[j];
        for (int d = 8; d; d >>= 1) best = fmaxf(best,__shfl_xor(best,d,64));
        // B fragment row = 4*j+c. C fragment column = lane/16 + 4*j.
        int src_lane = 4*j + lane/16;
        int page_j = __shfl(phys,src_lane,64);
        if (page_j >= 0 && page_j < pages && scale)
            best *= scale[(int64_t(page_j)*8+block%8)*4+lane/16];
        best = fmaxf(best,__shfl_xor(best,16,64));
        best = fmaxf(best,__shfl_xor(best,32,64));
        if (lane == 0) {
            float val = best * alpha;
            if (qscale) val *= qscale[0];
            out[row*stride+block] = page_j >= 0 && page_j < pages ? val : (scale ? -INFINITY : -1e30f);
        }
    }
#endif
}

// Four independent waves each keep a full physical page in registers across
// Rows queries. Adjacent workgroups cover the same pages for another query tile.
// A physical page may be sparse or shared; only the single-request path launches
// this specialization, and each row still observes its own position and request.
template<int Rows>
__global__ void score_pages(const uint8_t* q, const uint8_t* cache, const float* scales,
        const int* table, const int* request, const int* position, int rows,
        int64_t cols, int64_t pages, int stride, int init, int recent, float alpha,
        const float* qscale, float* output, int* lengths, int stripe) {
#if defined(__gfx946__)
    int row0 = (blockIdx.y * stripe + blockIdx.x % stripe) * Rows;
    int logical_page = (blockIdx.x / stripe) * 4 + threadIdx.x / 64;
    if (row0 >= rows || logical_page > (stride-1)/8) return;
    int first = logical_page*8;
    int lane = threadIdx.x % 64;
    int center = lane % 16;
    int physical = logical_page < cols ? table[logical_page] : -1;
    bool mapped = physical >= 0 && physical < pages;
    fragment::Word key[2][4];
    float scale[2];
    int visible[Rows], end[Rows];
    int max_end = 0;
    const int count = min(Rows, rows-row0);
    #pragma unroll
    for (int r=0; r<Rows; ++r) {
        int pos = r<count ? position[row0+r] : -1;
        visible[r] = pos < 0 ? 0 : pos/16+1;
        end[r] = r<count && request[row0+r]==0 ? visible[r]-max(1,recent) : 0;
        max_end = max(max_end,end[r]);
        if (r<count && !logical_page && !lane) lengths[row0+r] = visible[r];
    }
    bool has_centers = mapped && first<max_end && first+7>=init;
    const float mask = scales ? -INFINITY : -1e30f;
    if (!has_centers) {
        #pragma unroll
        for (int r=0; r<Rows; ++r)
            if (r<count && lane<8 && first+lane<stride)
                output[int64_t(row0+r)*stride+first+lane] = mask;
        return;
    }
    #pragma unroll
    for (int half=0; half<2; ++half) {
        int64_t physical_center = int64_t(physical)*32+half*16+center;
        scale[half] = scales ? scales[physical_center] : 1.f;
        #pragma unroll
        for (int k=0; k<4; ++k)
            key[half][k] = fragment::load(cache+physical_center*128+k*32+(lane/16)*8);
    }
    const float qf = qscale ? *qscale : 1.f;
    #pragma unroll 1
    for (int r=0; r<count; ++r) {
        int row = row0+r;
        fragment::Acc accum[2] = {};
        if (first<end[r]) {
            #pragma unroll
            for (int k=0; k<4; ++k) {
                auto a = fragment::load(q+(int64_t(row)*16+center)*128+k*32+(lane/16)*8);
                #pragma unroll
                for (int half=0; half<2; ++half)
                    accum[half] = fragment::dot(key[half][k],a,accum[half]);
            }
        }
        #pragma unroll
        for (int half=0; half<2; ++half) {
            float z = fragment::block_max(accum[half],scale[half]);
            int b = first+half*4+center/4;
            if (lane<16 && !(center%4) && b<stride)
                output[int64_t(row)*stride+b] = b>=init && b<end[r] ? (z*alpha)*qf : mask;
        }
    }
#endif
}

static void check_tensor(const Tensor& t, const Tensor& anchor, at::ScalarType dtype) {
    TORCH_CHECK(t.is_cuda() && t.device() == anchor.device() && t.scalar_type() == dtype &&
                t.is_contiguous(), "expected contiguous ", dtype, " on ", anchor.device());
}
static void check_cache(const Tensor& k, const Tensor& sf, bool k4, bool split) {
    check_tensor(k,k,k4 ? at::kByte : at::kFloat8_e4m3fn);
    TORCH_CHECK(k.dim()==3 && k.size(1)==32 && k.size(2)==(k4?64:128), "center cache shape");
    check_tensor(sf,k,k4 ? at::kByte : at::kFloat);
    if (!k4) { TORCH_CHECK((sf.sizes()==at::IntArrayRef({k.size(0),32})), "K8 scales shape"); }
    else if (split) { TORCH_CHECK((sf.sizes()==at::IntArrayRef({k.size(0),2,32,4})), "K4 split scales shape"); }
    else { TORCH_CHECK((sf.sizes()==at::IntArrayRef({k.size(0),32,8})), "K4 natural scales shape"); }
}
static void check_tasks(const Tensor& t, const Tensor& anchor) {
    check_tensor(t,anchor,at::kLong);
    TORCH_CHECK(t.dim()==2 && t.size(1)==2 && t.size(0)<=INT_MAX, "expected tasks[N,2]");
}
static hipStream_t current_stream() {
    int dev; hipDeviceProp_t props{};
    TORCH_CHECK(hipGetDevice(&dev)==hipSuccess && hipGetDeviceProperties(&props,dev)==hipSuccess &&
                std::string(props.gcnArchName).find("gfx946")==0,"Stage1 Prefill requires gfx946");
    return c10::cuda::getCurrentCUDAStream().stream();
}
static void launch_check() {
    auto error = hipGetLastError(); TORCH_CHECK(error==hipSuccess,hipGetErrorString(error));
}
void compress(const Tensor& raw, const Tensor& u, const Tensor& tasks,
              Tensor k, Tensor sf, bool split) {
    bool k4 = k.scalar_type() == at::kByte;
    check_cache(k,sf,k4,split);
    check_tasks(tasks,k);
    check_tensor(raw,k,at::kBFloat16); check_tensor(u,k,at::kBFloat16);
    TORCH_CHECK((raw.dim()==2 || (raw.dim()==3 && raw.size(1)==1)) &&
                raw.size(-1)==128 && u.dim()==1 && u.size(0)==128, "raw K / pooling vector shape");
    c10::cuda::CUDAGuard guard(k.device());
    auto stream=current_stream();
    if (!tasks.size(0)) return;
    auto r = reinterpret_cast<const uint16_t*>(raw.data_ptr());
    auto weights = reinterpret_cast<const uint16_t*>(u.data_ptr());
    auto cache = reinterpret_cast<uint8_t*>(k.data_ptr());
    if (k4) {
        compress_kernel<true><<<tasks.size(0),256,0,stream>>>(r,weights,tasks.data_ptr<int64_t>(),
            raw.size(0),k.size(0)*8,cache,sf.data_ptr(),split);
    } else {
        compress_kernel<false><<<tasks.size(0),256,0,stream>>>(r,weights,tasks.data_ptr<int64_t>(),
            raw.size(0),k.size(0)*8,cache,sf.data_ptr(),false);
    }
    launch_check();
}
void expand(const Tensor& k, const Tensor& sf, const Tensor& tasks, Tensor out, bool split) {
    check_cache(k,sf,true,split); check_tasks(tasks,k); check_tensor(out,k,at::kFloat8_e4m3fn);
    TORCH_CHECK(out.dim()==3 && out.size(1)==32 && out.size(2)==128,"K8 workspace shape");
    c10::cuda::CUDAGuard guard(k.device()); auto stream=current_stream();
    if (!tasks.size(0)) return;
    expand_kernel<<<tasks.size(0),256,0,stream>>>(k.data_ptr<uint8_t>(),sf.data_ptr<uint8_t>(),
        tasks.data_ptr<int64_t>(),k.size(0)*8,out.size(0)*8,split,(uint8_t*)out.data_ptr());
    launch_check();
}
Pair score(const Tensor& q,const Tensor& k,const std::optional<Tensor>& sf,
           const Tensor& pages,const Tensor& req,const Tensor& pos,int64_t stride,
           int64_t init,int64_t recent,double sm,const std::optional<Tensor>& qs) {
    check_tensor(q,k,at::kFloat8_e4m3fn); check_tensor(k,q,at::kFloat8_e4m3fn);
    for (auto t : {pages,req,pos}) check_tensor(t,q,at::kInt);
    TORCH_CHECK(q.dim()==3 && q.size(1)==16 && q.size(2)==128 && k.dim()==3 &&
                k.size(1)==32 && k.size(2)==128 && pages.dim()==2 && req.dim()==1 &&
                req.size(0)==q.size(0) && pos.sizes()==req.sizes(),"score tensor shape");
    if (sf) check_cache(k,*sf,false,false);
    if (qs) {check_tensor(*qs,q,at::kFloat); TORCH_CHECK(qs->dim()==1 && qs->numel()==1,"q_scale shape");}
    float alpha=float(sm)*0x1.715476p+0f;
    TORCH_CHECK(stride>0 && stride<=INT_MAX-16 && init>=0 && init<=INT_MAX &&
                recent>=0 && recent<=INT_MAX && alpha>0 && std::isfinite(alpha),"invalid score settings");
    c10::cuda::CUDAGuard guard(q.device()); auto stream=current_stream();
    auto out=at::empty({q.size(0),stride},q.options().dtype(at::kFloat));
    auto lengths=at::empty_like(req);
    for (int64_t first=0; first<q.size(0); first+=65535) {
        int n=std::min<int64_t>(65535,q.size(0)-first);
        if (pages.size(0)==1 && n>=16 && stride>=32 && stride<=INT_MAX-128 &&
            ((uintptr_t(q.data_ptr())|uintptr_t(k.data_ptr()))&15)==0) {
            int groups=(n+15)/16, stripe=std::min(groups,8);
            dim3 grid(((stride+127)/128)*stripe,(groups+stripe-1)/stripe);
            score_mls<<<grid,512,0,stream>>>(
                (const uint8_t*)q.data_ptr()+first*2048,(const uint8_t*)k.data_ptr(),
                sf ? sf->data_ptr<float>() : nullptr,pages.data_ptr<int>(),req.data_ptr<int>()+first,
                pos.data_ptr<int>()+first,n,pages.size(1),k.size(0),stride,init,recent,
                alpha,qs ? qs->data_ptr<float>() : nullptr,out.data_ptr<float>()+first*stride,
                lengths.data_ptr<int>()+first,stripe);
            launch_check();
            continue;
        }
        if (pages.size(0)==1 && n>=4) {
            constexpr int rows_per_wave=8;
            int groups=(n+rows_per_wave-1)/rows_per_wave;
            int stripe=std::min(groups,8);
            dim3 grid(((stride+31)/32)*stripe,(groups+stripe-1)/stripe);
            score_pages<rows_per_wave><<<grid,256,0,stream>>>(
                (const uint8_t*)q.data_ptr()+first*2048,(const uint8_t*)k.data_ptr(),
                sf ? sf->data_ptr<float>() : nullptr,pages.data_ptr<int>(),req.data_ptr<int>()+first,
                pos.data_ptr<int>()+first,n,pages.size(1),k.size(0),stride,init,recent,
                alpha,qs ? qs->data_ptr<float>() : nullptr,out.data_ptr<float>()+first*stride,
                lengths.data_ptr<int>()+first,stripe);
            launch_check();
            continue;
        }
        score_kernel<<<dim3((stride+15)/16,n),256,0,stream>>>(
            (const uint8_t*)q.data_ptr()+first*2048,(const uint8_t*)k.data_ptr(),
            sf ? sf->data_ptr<float>() : nullptr,pages.data_ptr<int>(),req.data_ptr<int>()+first,
            pos.data_ptr<int>()+first,pages.size(0),pages.size(1),k.size(0),stride,init,recent,
            alpha,qs ? qs->data_ptr<float>() : nullptr,out.data_ptr<float>()+first*stride,
            lengths.data_ptr<int>()+first);
        launch_check();
    }
    return {out,lengths};
}
TORCH_LIBRARY_FRAGMENT(msa2, m) {
    m.def("stage1_compress(Tensor raw, Tensor u, Tensor tasks, Tensor(a!) k, Tensor(b!) sf, bool split=True) -> ()");
    m.def("stage1_expand_k4(Tensor k, Tensor sf, Tensor tasks, Tensor(a!) workspace, bool split=True) -> ()");
    m.def("stage1_prefill_score(Tensor q, Tensor k, Tensor? sf, Tensor pages, Tensor request, Tensor position, int stride, int init=1, int recent=9, float sm_scale=0.08838834764831845, Tensor? q_scale=None) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(msa2, CUDA, m) {
    m.impl("stage1_compress",TORCH_FN(compress));
    m.impl("stage1_expand_k4",TORCH_FN(expand));
    m.impl("stage1_prefill_score",TORCH_FN(score));
}
}  // namespace msa2::indexer
