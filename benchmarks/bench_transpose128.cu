#include "cuda_memory_layout/cuda_check.hpp"
#include "cuda_memory_layout/swizzle.hpp"
#include "cuda_memory_layout/transpose128.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

constexpr int kElements = cml::kMatrixDim * cml::kMatrixDim;
constexpr double kGlobalBytesPerLaunch = static_cast<double>(kElements * sizeof(__half) * 2);

void fill_input(std::vector<__half>& input) {
  for (int i = 0; i < static_cast<int>(input.size()); ++i) {
    input[i] = __float2half(static_cast<float>((i * 7) % 4096) / 19.0f);
  }
}

float benchmark_variant(
    cml::TransposeVariant variant,
    const __half* d_in,
    __half* d_out,
    int iterations) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CML_CUDA_CHECK(cudaEventCreate(&start));
  CML_CUDA_CHECK(cudaEventCreate(&stop));

  for (int i = 0; i < 50; ++i) {
    cml::launch_transpose128(variant, d_in, d_out);
  }
  CML_CUDA_CHECK(cudaDeviceSynchronize());

  CML_CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iterations; ++i) {
    cml::launch_transpose128(variant, d_in, d_out);
  }
  CML_CUDA_CHECK(cudaEventRecord(stop));
  CML_CUDA_CHECK(cudaEventSynchronize(stop));

  float elapsed_ms = 0.0f;
  CML_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  CML_CUDA_CHECK(cudaEventDestroy(start));
  CML_CUDA_CHECK(cudaEventDestroy(stop));
  return elapsed_ms / static_cast<float>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 10000;
    if (iterations <= 0) {
      throw std::runtime_error("iterations must be positive");
    }

    std::vector<__half> host_in(kElements);
    fill_input(host_in);

    __half* d_in = nullptr;
    __half* d_out = nullptr;
    CML_CUDA_CHECK(cudaMalloc(&d_in, kElements * sizeof(__half)));
    CML_CUDA_CHECK(cudaMalloc(&d_out, kElements * sizeof(__half)));
    CML_CUDA_CHECK(cudaMemcpy(
        d_in, host_in.data(), kElements * sizeof(__half), cudaMemcpyHostToDevice));

    const cml::TransposeVariant variants[] = {
        cml::TransposeVariant::kNaive,
        cml::TransposeVariant::kPadded,
        cml::TransposeVariant::kSwizzled,
    };

    std::cout << "variant,avg_us,global_gib_per_s\n";
    for (const auto variant : variants) {
      const float avg_ms = benchmark_variant(variant, d_in, d_out, iterations);
      const double avg_s = static_cast<double>(avg_ms) / 1000.0;
      const double gib_per_s = (kGlobalBytesPerLaunch / avg_s) / (1024.0 * 1024.0 * 1024.0);
      std::cout << cml::variant_name(variant) << ',' << std::fixed << std::setprecision(3)
                << avg_ms * 1000.0f << ',' << std::setprecision(2) << gib_per_s << '\n';
    }

    CML_CUDA_CHECK(cudaFree(d_in));
    CML_CUDA_CHECK(cudaFree(d_out));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
