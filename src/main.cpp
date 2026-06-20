#include "cuda_memory_layout/cuda_check.hpp"
#include "cuda_memory_layout/swizzle.hpp"
#include "cuda_memory_layout/transpose128.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kElements = cml::kMatrixDim * cml::kMatrixDim;

cml::TransposeVariant parse_variant(const std::string& name) {
  if (name == "naive") {
    return cml::TransposeVariant::kNaive;
  }
  if (name == "padded") {
    return cml::TransposeVariant::kPadded;
  }
  if (name == "swizzled") {
    return cml::TransposeVariant::kSwizzled;
  }
  throw std::runtime_error("unknown variant: " + name);
}

std::vector<__half> make_input() {
  std::vector<__half> input(kElements);
  for (int i = 0; i < kElements; ++i) {
    input[i] = __float2half(static_cast<float>((i * 13) % 997) / 17.0f);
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

bool bitwise_equal(const std::vector<__half>& lhs, const std::vector<__half>& rhs) {
  return std::equal(lhs.begin(), lhs.end(), rhs.begin(), [](const __half& a, const __half& b) {
    return *reinterpret_cast<const unsigned short*>(&a) ==
           *reinterpret_cast<const unsigned short*>(&b);
  });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string variant_name = argc > 1 ? argv[1] : "swizzled";
    const cml::TransposeVariant variant = parse_variant(variant_name);

    const auto host_in = make_input();
    const auto host_ref = cpu_reference(host_in);
    std::vector<__half> host_out(kElements);

    __half* d_in = nullptr;
    __half* d_out = nullptr;
    CML_CUDA_CHECK(cudaMalloc(&d_in, kElements * sizeof(__half)));
    CML_CUDA_CHECK(cudaMalloc(&d_out, kElements * sizeof(__half)));
    CML_CUDA_CHECK(cudaMemcpy(
        d_in, host_in.data(), kElements * sizeof(__half), cudaMemcpyHostToDevice));

    cml::launch_transpose128(variant, d_in, d_out);
    CML_CUDA_CHECK(cudaDeviceSynchronize());
    CML_CUDA_CHECK(cudaMemcpy(
        host_out.data(), d_out, kElements * sizeof(__half), cudaMemcpyDeviceToHost));

    CML_CUDA_CHECK(cudaFree(d_in));
    CML_CUDA_CHECK(cudaFree(d_out));

    if (!bitwise_equal(host_out, host_ref)) {
      std::cerr << cml::variant_name(variant) << ": transpose mismatch\n";
      return 1;
    }

    std::cout << cml::variant_name(variant) << ": transpose correct\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
