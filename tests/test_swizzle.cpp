#include "cuda_memory_layout/swizzle.hpp"

#include <array>
#include <iostream>

namespace {

bool naive_column_has_32_way_conflict(int col) {
  const int first_bank = cml::shared_bank_for_element(0, col);
  for (int row = 1; row < cml::kSharedBanks; ++row) {
    if (cml::shared_bank_for_element(row, col) != first_bank) {
      return false;
    }
  }
  return true;
}

bool all_banks_seen_once_for_swizzled_column(int col) {
  std::array<int, cml::kSharedBanks> counts{};
  for (int row = 0; row < cml::kSharedBanks; ++row) {
    ++counts[cml::shared_bank_for_swizzled_element(row, col)];
  }
  for (int count : counts) {
    if (count != 1) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  static_assert(cml::swizzle_is_permutation_for_row(0));
  static_assert(cml::swizzle_is_permutation_for_row(31));
  static_assert(cml::swizzle_is_permutation_for_row(127));
  static_assert(cml::swizzle_spreads_column_warp(0));
  static_assert(cml::swizzle_spreads_column_warp(63));
  static_assert(cml::swizzle_spreads_column_warp(127));

  for (int row = 0; row < cml::kMatrixDim; ++row) {
    if (!cml::swizzle_is_permutation_for_row(row)) {
      std::cerr << "swizzle is not a row permutation for row " << row << '\n';
      return 1;
    }
  }

  for (int col = 0; col < cml::kMatrixDim; ++col) {
    if (!naive_column_has_32_way_conflict(col)) {
      std::cerr << "expected naive 32-way conflict for column " << col << '\n';
      return 1;
    }
    if (!all_banks_seen_once_for_swizzled_column(col)) {
      std::cerr << "swizzle does not spread column " << col << " across banks\n";
      return 1;
    }
  }

  std::cout << "swizzle invariants passed\n";
  return 0;
}
