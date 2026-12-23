// SPDX-License-Identifier: MIT
#pragma once

#include <cfloat>
#include <climits>

#include "msa128_stage2_topk_plain.cuh"

namespace msa128_stage2::gfx938 {

using namespace msa128_stage2::topk;

constexpr int kMaxGroupedPages = 2048;

struct ScoreRow {
    const float* data;
    int stride, force_begin, force_end_start, nvp;

    __device__ __forceinline__ float load(int k, int limit) const {
        return k < limit ? data[static_cast<int64_t>(k) * stride] : -INFINITY;
    }

    __device__ __forceinline__ float force(int k, float value) const {
        const bool suffix = static_cast<unsigned>(k - force_end_start) <
                            static_cast<unsigned>(nvp - force_end_start);
        return k < force_begin || suffix ? FLT_MAX : value;
    }

    __device__ __forceinline__ float operator[](int k) const {
        return (k < force_begin || (k >= force_end_start && k < nvp))
                   ? FLT_MAX
                   : data[static_cast<int64_t>(k) * stride];
    }
};

struct Params {
    const float* scores;
    const int* ends;
    int* output;
    int K, Q, H, nvp, force_begin, force_end_start;
    bool transposed;

    __device__ __forceinline__ ScoreRow row(int h, int q) const {
        const float* head = scores + static_cast<int64_t>(h) * K * Q;
        if (transposed)
            return {head + static_cast<int64_t>(q) * K, 1, 0, nvp, nvp};
        return {head + q, Q, force_begin, force_end_start, nvp};
    }

    __device__ __forceinline__ int limit(int q) const {
        if (!ends) return K;
        // Retain all possible forced prefix pages. Avoid overflow at INT_MAX.
        int pages = (static_cast<unsigned>(max(ends[q], 0)) + 127u) / 128u;
        return min(K, max(kTopK, pages));
    }
};

// A grouped producer writes [Q/G,H,K,G]. Positions beyond each live bound
// need no initialization. Apply forced scores after masking, including
// during a legacy tie replay.
struct BoundedRow : ScoreRow {
    int live;
    __device__ __forceinline__ float load(int k, int limit) const {
        return ScoreRow::load(k, min(live, limit));
    }
    __device__ __forceinline__ float operator[](int k) const {
        return force(k, load(k, live));
    }
};

struct GroupedParams : Params {
    int pitch, width;
    __device__ __forceinline__ BoundedRow row(int h, int q) const {
        const int first = q & -pitch;
        const int64_t off = (int64_t(first) * H + h * pitch) * width + q - first;
        const int live = (unsigned(max(ends[q], 0)) + 127u) / 128u;
        return {{scores + off, pitch, force_begin, force_end_start, nvp}, min(live, width)};
    }
    __device__ __forceinline__ int limit(int q) const {
        return force_end_start < nvp ? K : Params::limit(q);
    }
};

// The result occupies one DPP row. Keep all ten compare/exchange steps
// within that row, including the final merge across the two 8-lane halves.
template<int Size, int Stride>
__device__ __forceinline__ int id_step(int id, int lane) {
    int other;
    if constexpr (Stride <= 2) {
        other = sorting::mov_dpp<int, Stride>(id);
    } else if constexpr (Stride == 8) {
        other = dpp::mov_dpp_i<int, 0x128>(id);
    } else {
        other = sorting::upd_dpp<int, 4, true>(id, id);
        other = sorting::upd_dpp<int, 4, false>(other, id);
    }
    bool take_min = ((lane & Size) != 0) == ((lane & Stride) != 0);
    return take_min ? min(id, other) : max(id, other);
}

__device__ __forceinline__ void write_id(Params p, int q, int h, int lane, int id) {
    if (static_cast<unsigned>(id) >= static_cast<unsigned>(p.nvp))
        id = INT_MAX;
    id = id_step<2, 1>(id, lane);
    id = id_step<4, 2>(id, lane);
    id = id_step<4, 1>(id, lane);
    id = id_step<8, 4>(id, lane);
    id = id_step<8, 2>(id, lane);
    id = id_step<8, 1>(id, lane);
    id = id_step<16, 8>(id, lane);
    id = id_step<16, 4>(id, lane);
    id = id_step<16, 2>(id, lane);
    id = id_step<16, 1>(id, lane);
    p.output[(static_cast<int64_t>(q) * p.H + h) * kTopK + lane] = id == INT_MAX ? -1 : id;
}

// Merge A descending with B reversed. In the original 64-lane merge the
// first two strides reduce lanes i, i+16, i+32, i+48 into lane i. A[i]
// dominates the three later A entries and wins equalities, so only the
// comparison with B[15-i] and the final four strides affect the first 16.
__device__ __forceinline__ void merge16(
    float& score, int& id, float other, int other_id, bool last) {
    if (other > score) {
        score = other;
        id = other_id;
    }
    // The final compare has fixed the winning set. write_id sorts by ID
    // anyway. Retain the original score network for unordered comparisons.
    if (last && !__any(isnan(score))) return;
    sorting::merge_step<false, float, int, 8>(&score, &id);
    sorting::merge_step<false, float, int, 4>(&score, &id);
    sorting::merge_step<false, float, int, 2>(&score, &id);
    sorting::merge_step<false, float, int, 1>(&score, &id);
}

template<int Waves>
struct MergeStorage {
    float values[Waves / 2][kTopK];
    int ids[Waves / 2][kTopK];
};

template<int Waves>
__device__ __forceinline__ void reduce_waves(
    MergeStorage<Waves>& tmp, float& score, int& id) {
    const int lane = threadIdx.x % kWarpSize, wave = threadIdx.x / kWarpSize;
    #pragma unroll
    for (int half = Waves / 2; half > 0; half /= 2) {
        if (wave >= half && wave < 2 * half && lane < kTopK) {
            tmp.values[wave - half][kTopK - 1 - lane] = score;
            tmp.ids[wave - half][kTopK - 1 - lane] = id;
        }
        __syncthreads();
        if (wave < half && lane < kTopK)
            merge16(score, id, tmp.values[wave][lane], tmp.ids[wave][lane], half == 1);
        if (half > 1) __syncthreads();
    }
}

// Match BlockTopkSort's full-K partition, even when k_end is much shorter.
// Whole chunks beyond the bound are -inf and cannot change a sorted wave.
template<typename Row>
__device__ __forceinline__ int legacy_id(
    Row input, int K, int limit, MergeStorage<4>& tmp) {
    const int lane = threadIdx.x % kWarpSize;
    const int span = ((K + kNumThreads - 1) / kNumThreads) * kWarpSize;
    const int start = (threadIdx.x / kWarpSize) * span;
    const int end = min(start + span, limit);
    int id = start + lane;
    float score = id < end ? input[id] : -INFINITY;
    sorting::BitonicSort<64, false, float, int>::sort(&score, &id);
    for (int base = start + kWarpSize; base < end; base += kWarpSize) {
        int next_id = base + lane;
        float next = next_id < end ? input[next_id] : -INFINITY;
        // The old merge keeps the incumbent on equality. If the entire
        // chunk loses to lane 15 it cannot displace any of the first 16.
        float threshold = __shfl(score, kTopK - 1);
        if (!__any(next > threshold || isnan(next))) continue;
        sorting::BitonicSort<64, true, float, int>::sort(&next, &next_id);
        if (next > score) {
            score = next;
            id = next_id;
        }
        sorting::BitonicMerge<64, false, float, int>::merge(&score, &id);
    }
    reduce_waves(tmp, score, id);
    return id;
}

// A wave processes four adjacent queries. Each 16-lane DPP row owns
// four 16-page runs per 64-page chunk. Strides 16 and 32 exchange
// registers in the same lane. The other strides stay inside a DPP row.
struct Page {
    float score;
    int id;
};

template<bool Ascending>
__device__ __forceinline__ void merge_run(Page& page) {
    sorting::merge_step<Ascending, float, int, 8>(&page.score, &page.id);
    sorting::merge_step<Ascending, float, int, 4>(&page.score, &page.id);
    sorting::merge_step<Ascending, float, int, 2>(&page.score, &page.id);
    sorting::merge_step<Ascending, float, int, 1>(&page.score, &page.id);
}

template<bool Ascending>
__device__ __forceinline__ void sort_run(Page& page) {
    sorting::sort_step<float, int, 0, 1>(&page.score, &page.id);
    sorting::sort_step<float, int, 1, 2>(&page.score, &page.id);
    sorting::sort_step<float, int, 1, 1>(&page.score, &page.id);
    sorting::sort_step<float, int, 2, 4>(&page.score, &page.id);
    sorting::sort_step<float, int, 2, 2>(&page.score, &page.id);
    sorting::sort_step<float, int, 2, 1>(&page.score, &page.id);
    merge_run<Ascending>(page);
}

// Use the same operand order, guard and ID selection as the original
// network. Equal scores keep the ID local to each side of the exchange.
template<bool Ascending>
__device__ __forceinline__ Page select_page(Page a, Page b) {
    const float score = dpp::dev_med3_(a.score, b.score, sorting::get_guard<float>(Ascending));
    return {score, score == a.score ? a.id : b.id};
}

template<bool Ascending>
__device__ __forceinline__ void sort_pair(Page& a, Page& b) {
    sort_run<false>(a);
    sort_run<true>(b);
    const Page left = select_page<Ascending>(a, b);
    b = select_page<!Ascending>(b, a);
    a = left;
    merge_run<Ascending>(a);
    merge_run<Ascending>(b);
}

__device__ __forceinline__ Page chunk_top16(Page (&x)[4]) {
    sort_pair<false>(x[0], x[1]);
    sort_pair<true>(x[2], x[3]);
    Page a = select_page<false>(x[0], x[2]);
    Page b = select_page<false>(x[1], x[3]);
    Page winner = select_page<false>(a, b);
    merge_run<false>(winner);
    return winner;
}

template<int Chunks, typename Input>
__global__ __launch_bounds__(kWarpSize) void grouped_small_kernel(Input p) {
    constexpr int rows = kWarpSize / kTopK;
    const int lane = threadIdx.x, col = lane % kTopK;
    const int base = blockIdx.x * rows, h = blockIdx.y;
    const int q = base + lane / kTopK;
    p.transposed = false;
    // Load consecutive Qs, then transpose into four independent DPP rows.
    const auto input = p.row(h, min(base + lane % rows, p.Q - 1));
    Page pages[Chunks][4];
    #pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int start = c * kWarpSize + j * kTopK;
            pages[c][j] = {input.load(start + lane / rows, p.K), start + col};
        }
    }
    bool tail = false, upper = false;
    #pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            Page& x = pages[c][j];
            const float v = __shfl(x.score, col * rows + lane / kTopK);
            x.score = input.force(x.id, v);
            if (c != 0) tail |= x.score != -INFINITY;
            else {
                tail |= isnan(x.score);
                if (j >= 2) upper |= x.score != -INFINITY;
            }
        }
    }
    Page winner;
    // Check the actual scores, including forced pages. A masked suffix
    // cannot displace a tied incumbent in the original strict merge.
    if (!__any(tail)) {
        if (!__any(upper)) {
            Page a = pages[0][0], b = pages[0][1];
            sort_run<false>(a);
            sort_run<true>(b);
            winner = select_page<false>(a, b);
        } else {
            winner = chunk_top16(pages[0]);
        }
    } else {
        Page top[Chunks];
        #pragma unroll
        for (int c = 0; c < Chunks; ++c) top[c] = chunk_top16(pages[c]);
        // Preserve the (0+2)+(1+3) merge order for four chunks.
        #pragma unroll
        for (int half = Chunks / 2; half > 0; half /= 2) {
            #pragma unroll
            for (int j = 0; j < half; ++j) {
                const Page other = top[j + half];
                merge16(top[j].score, top[j].id, dpp::mov_dpp_i<float, 0x140>(other.score),
                        dpp::mov_dpp_i<int, 0x140>(other.id), half == 1);
            }
        }
        winner = top[0];
    }
    if (q < p.Q) write_id(p, q, h, col, winner.id);
}

// For K <= 256 each original wave has at most one 64-page chunk.
// Preserve the exact network and (0 + 2) + (1 + 3) merge order.
template<int Waves, bool CheckTail = false, typename Input>
__global__ __launch_bounds__(Waves * kWarpSize) void small_top16_kernel(Input p) {
    const int tid = threadIdx.x, lane = tid % kWarpSize;
    const int q = blockIdx.x, h = blockIdx.y;
    p.transposed = false;
    auto input = p.row(h, q);
    int id = tid;
    float score = input.force(id, input.load(id, p.K));
    if constexpr (Waves == 1) {
        int next_id = tid + kWarpSize;
        float next = input.force(next_id, input.load(next_id, p.K));
        if constexpr (CheckTail) {
            // One wave can check the entire suffix before deciding which
            // network to run. num_valid_pages is only a dispatch hint.
            if (__all(next == -INFINITY && !isnan(score))) {
                if (__all(lane < 32 || score == -INFINITY)) {
                    sorting::BitonicSort<64, false, float, int>::sort_quarters(&score, &id);
                } else {
                    sorting::BitonicSort<64, false, float, int>::sort_halves(&score, &id);
                    sorting::merge_step<false, float, int, 32>(&score, &id);
                }
                sorting::merge_step<false, float, int, 16>(&score, &id);
                if (lane < kTopK) write_id(p, q, h, lane, id);
                return;
            }
        }
        sorting::BitonicSort<64, false, float, int>::sort(&score, &id);
        sorting::BitonicSort<64, false, float, int>::sort(&next, &next_id);
        merge16(score, id, dpp::mov_dpp_i<float, 0x140>(next),
                dpp::mov_dpp_i<int, 0x140>(next_id), true);
    } else {
        __shared__ MergeStorage<Waves> tmp;
        sorting::BitonicSort<64, false, float, int>::sort(&score, &id);
        reduce_waves(tmp, score, id);
    }
    if (tid < kTopK) write_id(p, q, h, lane, id);
}

// Each bit represents one 64-page chunk for the lane. Only partitions
// 0 and 2 of the four-way legacy reduction are inspected here. At K <=
// 2048 they end at chunk 23, leaving room for the two flags below.
constexpr unsigned kFirstAbove = 1u << 30;
constexpr unsigned kNeedsFullSort = 1u << 31;

// All scores after chunk zero must be <= cut. If partitions 0 and 2
// supply 16 hits, the strict (0+2)+(1+3) merge cannot replace any of
// them with scores from 1 or 3. Otherwise use the full legacy network.
__device__ __forceinline__ bool resolve_ties(unsigned mask, int K, int lane, int* ids) {
    if (__any((mask & kNeedsFullSort) != 0)) return false;
    const int span = (K + kNumThreads - 1) / kNumThreads;
    int count = 0, prior = 0;
    for (int j = 0; j < 2 * span; ++j) {
        if (j == span) prior = count;
        const int chunk = j < span ? j : j + span;
        int id = chunk * kWarpSize + lane;
        const bool hit = (mask >> chunk) & 1u;
        const unsigned long long live = __ballot(hit);
        const int n = __popcll(live);
        if (count + n < kTopK) {
            // Keep every earlier hit. The final ID sort removes lane order.
            if (hit) ids[count + __popcll(live & ((1ull << lane) - 1))] = id;
            count += n;
            continue;
        }

        // Only this chunk needs a tie break. There are at most 15 strictly
        // higher scores (distinct groups in chunk zero). All are selected,
        // so their internal order cannot affect which equal scores survive.
        float score = hit ? 1.f : 0.f;
        const int held = count - prior;
        if (j == 0 || j == span) {
            if (j == 0 && (mask & kFirstAbove)) score = 2.f;
            sorting::BitonicSort<64, false, float, int>::sort(&score, &id);
        } else {
            sorting::BitonicSort<64, true, float, int>::sort(&score, &id);
            // The incumbent prefix wins every equality. Its IDs have
            // already been saved. Replay the original full-width merge.
            if (lane < held) score = 2.f;
            sorting::BitonicMerge<64, false, float, int>::merge(&score, &id);
        }
        if (held <= lane && lane < kTopK - prior) ids[prior + lane] = id;
        return true;
    }
    return false;
}

struct Candidates {
    float score[kWarpSize];
    int id[kWarpSize];
    float cut;
    int count;
};

template<int Rows, int Waves, bool TrackTies>
struct SelectionStorage {
    // Cooperative rows that track ties have no barrier after reading
    // the maxima. Use separate storage for their per-wave hit masks.
    float high[Rows == 1 && TrackTies ? 2 * Waves : Waves][kWarpSize + 1];
    Candidates rows[Rows];
    unsigned redo;
};

// One CTA either cooperates on a short-Q row or reads eight adjacent
// queries together. Each row has 64 disjoint groups (page ID modulo 64).
// The 16th largest group maximum is a lower bound on the 16th score.
// Keep every score >= that bound, including ties, without quantization.
template<int Rows, int Items, bool TrackTies, int Waves, typename Input>
__device__ __forceinline__ void select_candidates(
    Input p, int q, int h, int limit, SelectionStorage<Rows, Waves, TrackTies>& s) {
    const int tid = threadIdx.x + threadIdx.y * kNumThreads;
    const int lane = tid % kWarpSize, wave = tid / kWarpSize;
    const int row = tid % Rows, first = tid / Rows;
    constexpr int step = Rows == 1 ? Waves * kWarpSize : kWarpSize;
    const auto input = p.row(h, min(q + row, p.Q - 1));
    float values[Items];
    // Keep independent reads in flight. Wide strided rows can saturate
    // the memory queues, so limit reordering as the column stride grows.
    int interval = 0;  // Zero permits unrestricted reordering.
    if constexpr (Rows == 8) {
        if (Items == 32 && p.Q >= 4096) interval = 1;
        else if (p.Q > 4096) interval = 2;
        else if (p.Q >= 3072) interval = 4;
    } else if (Items == 24 && p.Q >= 64 && !p.transposed) {
        interval = 2;
    }
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        int i = first + step * j;
        values[j] = input.load(i, limit);
        if (interval != 0 && (j & (interval - 1)) == 0)
            asm volatile("" : "+v"(values[j]) : : "memory");
    }
    float tail = -INFINITY;
    bool nan = false;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        values[j] = input.force(first + step * j, values[j]);
        if (j) tail = fmaxf(tail, values[j]);
        nan |= isnan(values[j]);
    }
    float high = fmaxf(values[0], tail);
    if constexpr (Rows > 1 || !TrackTies) {
        if (first < kTopK) s.rows[row].score[first] = values[0];
    }
    if (tid == 0) s.redo = 0;
    if (tid < Rows) s.rows[tid].count = 0;
    if constexpr (Rows == 1)
        s.high[wave][lane] = high;
    else
        s.high[row][first] = high;
    __syncthreads();
    if (nan) atomicOr(&s.redo, 1u << row);

    if constexpr (Rows == 1) {
        #pragma unroll
        for (int w = 0; w < Waves; ++w)
            high = fmaxf(high, s.high[w][lane]);
    } else {
        high = s.high[wave][lane];
    }
    int unused = 0;
    float cut;
    if constexpr (Rows == 1 && TrackTies) {
        // Each wave has the same maxima. For a short grid, duplicating
        // the cutoff calculation avoids a block barrier and LDS round trip.
        sorting::BitonicSort<64, false, float, int>::sort(&high, &unused);
        cut = __shfl(high, kTopK - 1);
        if (wave == 0) {
            const float best = __shfl(high, 0);
            const bool identity = __all(lane >= kTopK || values[0] == best);
            if (lane == 0) s.rows[0].cut = identity ? NAN : cut;
        }
    } else {
        static_assert(Rows == 1 || Rows == Waves);
        if (Rows == Waves || wave < Rows) {
            sorting::BitonicSort<64, false, float, int>::sort(&high, &unused);
            Candidates& target = s.rows[wave];
            const float best = __shfl(high, 0);
            // The first 16 IDs win if they all reach the global maximum.
            // A NaN marker bypasses sorting for an identity row.
            if (__all(lane >= kTopK || target.score[lane] == best)) {
                if (lane == 0) target.cut = NAN;
            } else if (lane == kTopK - 1) {
                target.cut = high;
            }
        }
        __syncthreads();
        cut = s.rows[row].cut;
    }
    Candidates& pool = s.rows[row];
    // Count candidates and preserve the legacy tie-break information.
    int count = 0;
    if constexpr (TrackTies) {
        constexpr int stride = step / kWarpSize;
        static_assert(Items * stride <= 32);
        unsigned mask = 0;
        #pragma unroll
        for (int j = 0; j < Items; ++j)
            mask |= unsigned(values[j] >= cut) << (j * stride);
        count = __popc(mask);
        // The upper two bits still count toward the pool. They are
        // outside the partitions examined by resolve_ties.
        if constexpr (Rows == 1) mask <<= wave;
        mask &= ~(kFirstAbove | kNeedsFullSort);
        if (values[0] > cut) mask |= first < kWarpSize ? kFirstAbove : kNeedsFullSort;
        if (nan || tail > cut) mask |= kNeedsFullSort;
        if constexpr (Rows == 1)
            s.high[Waves + wave][lane] = __builtin_bit_cast(float, mask);
        else
            s.high[row][first] = __builtin_bit_cast(float, mask);
    } else {
        #pragma unroll
        for (int j = 0; j < Items; ++j) count += values[j] >= cut;
    }
    int pos = 0;
    if constexpr (Rows == 1 && Items == 5) {
        // For five scores per lane, three ballots give both the wave
        // count and each lane's exclusive prefix. Reserve once per wave.
        int n = 0;
        const unsigned long long prev = (1ull << lane) - 1;
        #pragma unroll
        for (int bit = 1; bit <= Items; bit *= 2) {
            const unsigned long long live = __ballot(count & bit);
            n += bit * __popcll(live);
            pos += bit * __popcll(live & prev);
        }
        const int start = lane == 0 ? atomicAdd(&pool.count, n) : 0;
        pos += __shfl(start, 0);
    } else if (count) {
        pos = atomicAdd(&pool.count, count);
    }
    // An overflowing pool is discarded in full by the tie path.
    if (count && pos + count <= kWarpSize) {
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (values[j] >= cut) {
                pool.score[pos] = values[j];
                pool.id[pos] = first + step * j;
                ++pos;
            }
        }
    }
    __syncthreads();
}

template<int Rows, int Items, int Waves = (Rows == 1 ? 4 : 8), typename Input>
__global__ __launch_bounds__(Waves * kWarpSize) void select_top16_kernel(Input p) {
    static_assert(Rows == 1 || Rows == 8);
    constexpr int chunks = Rows == 8 ? Items : Items * Waves;
    constexpr bool track_ties = chunks * kWarpSize <= kMaxGroupedPages;
    if constexpr (track_ties) p.transposed = false;
    const int h = blockIdx.y, q = blockIdx.x * Rows;
    const int tid = threadIdx.x + threadIdx.y * kNumThreads;
    const int lane = tid % kWarpSize, wave = tid / kWarpSize;
    __shared__ union {
        SelectionStorage<Rows, Waves, track_ties> selection;
        MergeStorage<4> legacy[Waves / 4];
    } storage;
    auto& s = storage.selection;

    // With several queries per CTA all pages are read. The upstream mask
    // already sets scores outside each live interval to -inf.
    int limit = Rows == 1 ? p.limit(q) : p.K;
    if constexpr (Rows == 1 && Items > 5) {
        constexpr int small = Waves == 4 ? 5 : 3;
        if (limit <= small * Waves * kWarpSize)
            select_candidates<1, small, false>(p, q, h, limit, s);
        else
            select_candidates<1, Items, false>(p, q, h, limit, s);
    } else {
        select_candidates<Rows, Items, track_ties>(p, q, h, limit, s);
    }

    int id = 0;
    if (wave < Rows) {
        Candidates& pool = s.rows[wave];
        bool ambiguous = pool.count < kTopK || pool.count > kWarpSize;
        if (isnan(pool.cut)) {
            id = lane;
            ambiguous = false;
        } else if (!ambiguous) {
            float score = lane < pool.count ? pool.score[lane] : -INFINITY;
            id = lane < pool.count ? pool.id[lane] : 0;
            sorting::BitonicSort<64, false, float, int>::sort_halves(&score, &id);
            if (pool.count > kWarpSize / 2)
                sorting::BitonicMerge<64, false, float, int>::merge(&score, &id);
            // Atomic reservation order cannot affect a unique winning set.
            ambiguous = __shfl(score, kTopK - 1) == __shfl(score, kTopK);
        }
        if constexpr (track_ties) {
            if (ambiguous) {
                const int first_mask = Rows == 1 ? Waves : wave;
                unsigned mask = __builtin_bit_cast(unsigned, s.high[first_mask][lane]);
                if constexpr (Rows == 1) {
                    #pragma unroll
                    for (int w = 1; w < Waves; ++w)
                        mask |= __builtin_bit_cast(unsigned, s.high[Waves + w][lane]);
                }
                if (resolve_ties(mask, p.K, lane, pool.id)) {
                    __syncwarp();
                    if (lane < kTopK) id = pool.id[lane];
                    ambiguous = false;
                }
            }
        }
        if (ambiguous && lane == 0) atomicOr(&s.redo, 1u << wave);
    }
    __syncthreads();
    unsigned redo = s.redo & ((1u << min(Rows, p.Q - q)) - 1);
    if (wave < Rows && q + wave < p.Q && lane < kTopK && !(redo & (1u << wave)))
        write_id(p, q + wave, h, lane, id);
    if (!redo) return;

    // blockDim.x stays 256. Both halves of a 512-thread block participate
    // in every barrier and independently run the old four-wave sorter.
    __syncthreads();
    auto& tmp = storage.legacy[threadIdx.y];
    while (redo) {
        int first = __ffs(redo) - 1;
        int last = 31 - __clz(redo);
        int r = threadIdx.y == 0 ? first : last;
        int end = limit;
        if (threadIdx.y && first == last) end = 0;
        int winner = legacy_id(p.row(h, q + r), p.K, end, tmp);
        if (threadIdx.x < kTopK && (threadIdx.y == 0 || first != last))
            write_id(p, q + r, h, lane, winner);
        __syncthreads();
        redo &= ~((1u << first) | (1u << last));
    }
}

}  // namespace msa128_stage2::gfx938
