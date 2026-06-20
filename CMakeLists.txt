cmake_minimum_required(VERSION 3.24)

project(cuda_memory_layout LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Keep CUDA include paths visible in compile_commands.json. clangd is much
# better at CUDA navigation when it does not need to interpret nvcc rsp files.
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CUDA_ARCH "80" CACHE STRING "CUDA architecture, for example 80 for A100")

find_package(CUDAToolkit REQUIRED)

add_library(cuda_memory_layout
  src/transpose128.cu
)
target_include_directories(cuda_memory_layout
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(cuda_memory_layout
  PUBLIC
    CUDA::cudart
)
set_target_properties(cuda_memory_layout PROPERTIES
  CUDA_ARCHITECTURES "${CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(cuda_memory_layout PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

add_executable(transpose_demo src/main.cpp)
target_link_libraries(transpose_demo PRIVATE cuda_memory_layout)

add_executable(transpose_bench benchmarks/bench_transpose128.cu)
target_link_libraries(transpose_bench PRIVATE cuda_memory_layout)
set_target_properties(transpose_bench PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCH}")

add_executable(test_swizzle tests/test_swizzle.cpp)
target_include_directories(test_swizzle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_transpose128 tests/test_transpose128.cu)
target_link_libraries(test_transpose128 PRIVATE cuda_memory_layout)
set_target_properties(test_transpose128 PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCH}")

enable_testing()
add_test(NAME swizzle_invariants COMMAND test_swizzle)
add_test(NAME transpose128_correctness COMMAND test_transpose128)
