#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace cml {

enum class TransposeVariant {
  kNaive,
  kPadded,
  kSwizzled,
};

const char* variant_name(TransposeVariant variant);

void launch_transpose128(
    TransposeVariant variant,
    const __half* d_in,
    __half* d_out,
    cudaStream_t stream = nullptr);

}  // namespace cml
