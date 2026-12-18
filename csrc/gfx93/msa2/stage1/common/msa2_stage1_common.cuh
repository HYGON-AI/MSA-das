#pragma once

#include <hip/hip_runtime.h>

#include "msa2_stage1_launch.h"

namespace msa2_stage1 {

// Every request uses logical 128-token pages and four centers per logical block.
__device__ __forceinline__ int physical_page(PageTable pages, int request, int block) {
    const int logical = block / kBlocksPerPage;
    if (logical >= pages.width) __builtin_trap();
    const int physical = pages.ids[static_cast<int64_t>(request) * pages.width + logical];
    if (physical < 0 || physical >= pages.physical_pages) __builtin_trap();
    return physical;
}

__device__ __forceinline__ int64_t center_index(int physical, int block, int center = 0) {
    return static_cast<int64_t>(physical) * kCentersPerPage +
        (block % kBlocksPerPage) * kCentersPerBlock + center;
}

}  // namespace msa2_stage1
