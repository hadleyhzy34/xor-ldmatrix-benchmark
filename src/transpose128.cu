#include "cuda_memory_layout/transpose128.hpp"

#include "cuda_memory_layout/cuda_check.hpp"
#include "cuda_memory_layout/swizzle.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace cml {
namespace {

__device__ __forceinline__ int device_swizzle_col_half_pair(int row, int col) {
  // Same transformation as the host constexpr helper, duplicated as a tiny
  // device function so the kernel can inline it without host/device annotation
  // noise in the testable header.
  const int pair_col = col >> 1;
  const int lane_half = col & 1;
  const int swizzled_pair = pair_col ^ (row & (kSharedBanks - 1));
  return (swizzled_pair << 1) | lane_half;
}

template <int RowStride, bool UseSwizzle>
__global__ __launch_bounds__(kBlockThreads) void transpose128_kernel(
    const __half* __restrict__ d_in,
    __half* __restrict__ d_out) {
  // RowStride is 128 for naive/swizzled and 129 for the padded comparison.
  // The 16-byte alignment keeps uint4-style vector accesses naturally aligned
  // at the start of the shared tile.
  __shared__ __align__(16) __half tile[kMatrixDim][RowStride];

  // Thread tid owns input row tid during the first phase. With 128 threads and
  // a 128-row tile, there is no row loop and no inter-block coordination.
  const int tid = threadIdx.x;

#pragma unroll
  for (int i = 0; i < kMatrixDim / kHalfElementsPerVector; ++i) {
    // kHalfElementsPerVector is 8 because uint4 is 16 bytes and __half is
    // 2 bytes. Each loop iteration copies one 8-element slice of this row:
    // [0..7], [8..15], ..., [120..127].
    const int col_base = i * kHalfElementsPerVector;

    // d_in is row-major. For thread tid, these 8 values are contiguous in
    // global memory, so the reinterpret_cast asks the compiler for one 128-bit
    // load instead of eight scalar half loads.
    const int global_read_idx = tid * kMatrixDim + col_base;
    const uint4 packed = *reinterpret_cast<const uint4*>(&d_in[global_read_idx]);

    // Treat the 16 bytes in packed as eight __half values for scalar placement
    // into shared memory. The vectorization is for global memory only; shared
    // memory placement still needs per-element swizzled columns.
    const __half* values = reinterpret_cast<const __half*>(&packed);

#pragma unroll
    for (int v = 0; v < kHalfElementsPerVector; ++v) {
      const int logical_col = col_base + v;

      // logical_col is the mathematical column. shared_col is where that value
      // physically lives in shared memory. Naive/padded use identity mapping;
      // swizzled maps the 32-bit half-pair column through XOR(row).
      const int shared_col =
          UseSwizzle ? device_swizzle_col_half_pair(tid, logical_col) : logical_col;
      tile[tid][shared_col] = values[v];
    }
  }

  // Every output row reads from all input rows, so all shared stores must be
  // visible before any thread begins the transposed read phase.
  __syncthreads();

  // Thread tid now owns output row tid. Since output is row-major, each thread
  // writes contiguous chunks of d_out[tid][0..127].
  const int output_row = tid;

#pragma unroll
  for (int i = 0; i < kMatrixDim / kHalfElementsPerVector; ++i) {
    // The output row is one original input column. This loop gathers eight
    // consecutive original rows at a time so the final global store is uint4.
    const int input_row_base = i * kHalfElementsPerVector;

    // alignas(16) is required because this stack array is later reinterpreted
    // as uint4 for a 128-bit global store.
    alignas(16) __half values[kHalfElementsPerVector];

#pragma unroll
    for (int v = 0; v < kHalfElementsPerVector; ++v) {
      const int input_row = input_row_base + v;

      // We are reading original element (input_row, output_row). If it was
      // swizzled during the store phase, reconstruct the same physical column.
      const int shared_col =
          UseSwizzle ? device_swizzle_col_half_pair(input_row, output_row) : output_row;
      values[v] = tile[input_row][shared_col];
    }

    // d_out is also row-major, but it stores the mathematical transpose:
    // d_out[output_row][input_row] = d_in[input_row][output_row].
    const int global_write_idx = output_row * kMatrixDim + input_row_base;
    *reinterpret_cast<uint4*>(&d_out[global_write_idx]) =
        *reinterpret_cast<const uint4*>(values);
  }
}

}  // namespace

const char* variant_name(TransposeVariant variant) {
  switch (variant) {
    case TransposeVariant::kNaive:
      return "naive";
    case TransposeVariant::kPadded:
      return "padded";
    case TransposeVariant::kSwizzled:
      return "swizzled";
  }
  return "unknown";
}

void launch_transpose128(
    TransposeVariant variant,
    const __half* d_in,
    __half* d_out,
    cudaStream_t stream) {
  // This sample intentionally launches one block for one 128 x 128 tile. A
  // production batched version would add a grid dimension and offset d_in/d_out
  // by blockIdx.x * 128 * 128 elements.
  dim3 grid(1);
  dim3 block(kBlockThreads);

  switch (variant) {
    case TransposeVariant::kNaive:
      transpose128_kernel<kMatrixDim, false><<<grid, block, 0, stream>>>(d_in, d_out);
      break;
    case TransposeVariant::kPadded:
      transpose128_kernel<kMatrixDim + 1, false><<<grid, block, 0, stream>>>(d_in, d_out);
      break;
    case TransposeVariant::kSwizzled:
      transpose128_kernel<kMatrixDim, true><<<grid, block, 0, stream>>>(d_in, d_out);
      break;
  }

  CML_CUDA_CHECK(cudaGetLastError());
}

}  // namespace cml
