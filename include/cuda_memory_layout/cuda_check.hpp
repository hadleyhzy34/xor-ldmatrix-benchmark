#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>

namespace cml {

inline void cuda_check(cudaError_t status, const char* expr, const char* file, int line) {
  if (status == cudaSuccess) {
    return;
  }

  std::ostringstream message;
  message << file << ':' << line << ": CUDA call failed: " << expr << ": "
          << cudaGetErrorString(status);
  throw std::runtime_error(message.str());
}

}  // namespace cml

#define CML_CUDA_CHECK(expr) ::cml::cuda_check((expr), #expr, __FILE__, __LINE__)
