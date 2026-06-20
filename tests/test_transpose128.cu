#include "cuda_memory_layout/cuda_check.hpp"
#include "cuda_memory_layout/swizzle.hpp"
#include "cuda_memory_layout/transpose128.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr int kElements = cml::kMatrixDim * cml::kMatrixDim;

std::vector<__half> make_input(int case_id) {
  std::vector<__half> input(kElements);
  if (case_id == 0) {
    for (int i = 0; i < kElements; ++i) {
      input[i] = __float2half(static_cast<float>(i));
    }
    return input;
  }
  if (case_id == 1) {
    for (int i = 0; i < kElements; ++i) {
      input[i] = __float2half(static_cast<float>((i * 37) % 2048 - 1024) / 31.0f);
    }
    return input;
  }

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
  for (auto& value : input) {
    value = __float2half(dist(rng));
  }
  return input;
}

std::vector<__half> cpu_reference(const std::vector<__half>& input) {
  std::vector<__half> output(kElements);
  for (int row = 0; row < cml::kMatrixDim; ++row) {
    for (int col = 0; col < cml::kMatrixDim; ++col) {
      output[row * cml::kMatrixDim + col] = input[col * cml::kMatrixDim + row];
    }
  }
  return output;
}

uint16_t bits(const __half& value) {
  return *reinterpret_cast<const uint16_t*>(&value);
}

bool check_variant(cml::TransposeVariant variant, const std::vector<__half>& host_in) {
  const auto host_ref = cpu_reference(host_in);
  std::vector<__half> host_out(kElements);

  __half* d_in = nullptr;
  __half* d_out = nullptr;
  CML_CUDA_CHECK(cudaMalloc(&d_in, kElements * sizeof(__half)));
  CML_CUDA_CHECK(cudaMalloc(&d_out, kElements * sizeof(__half)));
  CML_CUDA_CHECK(cudaMemcpy(
      d_in, host_in.data(), kElements * sizeof(__half), cudaMemcpyHostToDevice));
  CML_CUDA_CHECK(cudaMemset(d_out, 0, kElements * sizeof(__half)));

  cml::launch_transpose128(variant, d_in, d_out);
  CML_CUDA_CHECK(cudaDeviceSynchronize());
  CML_CUDA_CHECK(cudaMemcpy(
      host_out.data(), d_out, kElements * sizeof(__half), cudaMemcpyDeviceToHost));

  CML_CUDA_CHECK(cudaFree(d_in));
  CML_CUDA_CHECK(cudaFree(d_out));

  for (int i = 0; i < kElements; ++i) {
    if (bits(host_out[i]) != bits(host_ref[i])) {
      std::cerr << cml::variant_name(variant) << " mismatch at flat index " << i
                << ": got bits=0x" << std::hex << bits(host_out[i])
                << " expected bits=0x" << bits(host_ref[i]) << std::dec << '\n';
      return false;
    }
  }

  return true;
}

}  // namespace

int main() {
  try {
    const cml::TransposeVariant variants[] = {
        cml::TransposeVariant::kNaive,
        cml::TransposeVariant::kPadded,
        cml::TransposeVariant::kSwizzled,
    };

    for (int case_id = 0; case_id < 3; ++case_id) {
      const auto input = make_input(case_id);
      for (const auto variant : variants) {
        if (!check_variant(variant, input)) {
          return 1;
        }
      }
    }

    std::cout << "transpose128 correctness passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
