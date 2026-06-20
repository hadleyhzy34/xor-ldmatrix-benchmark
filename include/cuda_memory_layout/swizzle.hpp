#pragma once

#include <array>
#include <cstdint>

namespace cml {

// The whiteboard contract is one fixed 128 x 128 FP16 tile per CUDA block.
inline constexpr int kMatrixDim = 128;

// One thread owns one logical input row during the global-load/shared-store
// phase, so 128 rows require exactly 128 threads.
inline constexpr int kBlockThreads = 128;

// Shared-memory bank math for Ampere: bank = (byte_address / 4) % 32.
// Because __half is 2 bytes, two neighboring __half elements share one
// 4-byte bank word. The swizzle must therefore operate on col / 2.
inline constexpr int kHalfBytes = 2;
inline constexpr int kBankBytes = 4;
inline constexpr int kSharedBanks = 32;

// uint4 is 16 bytes. 16 bytes / 2 bytes per __half = 8 FP16 elements.
// A 128-element row is therefore copied as 16 vector chunks.
inline constexpr int kHalfElementsPerVector = 8;

constexpr int swizzle_col_half_pair(int row, int col) {
  // pair_col is the 32-bit shared-memory word index within the row.
  // lane_half preserves which 16-bit half of that 32-bit word we mean.
  const int pair_col = col >> 1;
  const int lane_half = col & 1;

  // XOR only the bank-word coordinate. For any fixed logical column, rows
  // 0..31 become pair_col^0, pair_col^1, ..., pair_col^31, which covers all
  // 32 shared-memory banks once.
  const int swizzled_pair = pair_col ^ (row & (kSharedBanks - 1));
  return (swizzled_pair << 1) | lane_half;
}

constexpr int shared_bank_for_element(int row, int col, int row_stride = kMatrixDim) {
  const int half_index = row * row_stride + col;
  const int byte_offset = half_index * kHalfBytes;
  return (byte_offset / kBankBytes) % kSharedBanks;
}

constexpr int shared_bank_for_swizzled_element(int row, int logical_col) {
  return shared_bank_for_element(row, swizzle_col_half_pair(row, logical_col));
}

constexpr bool swizzle_is_permutation_for_row(int row) {
  std::array<bool, kMatrixDim> seen{};
  for (int col = 0; col < kMatrixDim; ++col) {
    const int swizzled_col = swizzle_col_half_pair(row, col);
    if (swizzled_col < 0 || swizzled_col >= kMatrixDim || seen[swizzled_col]) {
      return false;
    }
    seen[swizzled_col] = true;
  }
  return true;
}

constexpr bool swizzle_spreads_column_warp(int logical_col) {
  std::array<bool, kSharedBanks> seen{};
  for (int row = 0; row < kSharedBanks; ++row) {
    const int bank = shared_bank_for_swizzled_element(row, logical_col);
    if (seen[bank]) {
      return false;
    }
    seen[bank] = true;
  }
  return true;
}

}  // namespace cml
