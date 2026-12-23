#pragma once

#include <hip/hip_runtime.h>

// Fixed-length Stage1 stores only width pages. Top16 must still use the
// padded K for tie ordering. A null score pointer requests the <=16 shortcut.
void msa128_select_top16(const float* scores, const int* ends, int* out, int K, int Q,
                         int nvp, int begin, int last, int width, int pitch, hipStream_t stream);
