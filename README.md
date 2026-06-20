# CUDA Memory Layout: FP16 Shared-Memory Transpose

This project is a concrete CUDA/C++ implementation of a whiteboard challenge:
transpose one `128 x 128` FP16 matrix inside shared memory on an NVIDIA GPU,
while avoiding the classic shared-memory bank conflict trap.

The target case is an Ampere-class GPU such as A100:

- 32 shared-memory banks
- 4 bytes per bank word
- `__half` elements are 2 bytes
- two adjacent FP16 elements occupy one shared-memory bank word
- one thread block has exactly 128 threads
- each thread stages one logical input row

The project includes three variants:

- `naive`: plain `tile[128][128]`
- `padded`: `tile[128][129]`, included as a comparison case
- `swizzled`: XOR layout at FP16 half-pair granularity

## Why Swizzling Is Needed

For a plain `128 x 128` FP16 shared-memory tile, the bank for an element is:

```text
bank = ((row * 128 + col) * 2 / 4) % 32
     = (row * 64 + col / 2) % 32
```

When a warp accesses a fixed logical column across rows `0..31`, the
`row * 64` term is always `0 mod 32`. Every lane therefore lands on the same
bank word group, creating a 32-way conflict pattern.

The implemented swizzle treats two FP16 values as one 32-bit bank word:

```cpp
pair_col = col >> 1;
lane_half = col & 1;
swizzled_pair = pair_col ^ (row & 31);
swizzled_col = (swizzled_pair << 1) | lane_half;
```

For a fixed logical column, rows `0..31` now map to all 32 banks exactly once:

```text
bank = (row * 64 + (pair_col ^ row)) % 32
     = pair_col ^ row
```

See [docs/whiteboard_challenge.md](docs/whiteboard_challenge.md) for the full
interview-style explanation.

## Build

Requirements:

- CMake 3.24+
- CUDA Toolkit with `nvcc`
- NVIDIA GPU and driver

Configure for A100 / `sm_80`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=80
cmake --build build -j
```

For another architecture, change `CUDA_ARCH`, for example `-DCUDA_ARCH=90` for
Hopper.

## Run Correctness Checks

```bash
ctest --test-dir build --output-on-failure
```

Or run the executables directly:

```bash
./build/test_swizzle
./build/test_transpose128
./build/transpose_demo swizzled
```

`test_swizzle` verifies the layout math without requiring a GPU. It checks that
the naive layout has the expected column conflict and that the swizzled layout
maps a warp-column access across all 32 banks.

`test_transpose128` verifies all kernel variants against a CPU transpose
reference using bitwise FP16 comparison.

## Benchmark

```bash
./build/transpose_bench 10000
```

The benchmark prints:

```text
variant,avg_us,global_gib_per_s
```

This is a micro-benchmark around a tiny single-block kernel, so launch overhead
can dominate. Use it to compare variants locally, then use Nsight Compute for
the real bank-conflict evidence.

## Inspect SASS And Shared-Memory Conflicts

Helper scripts are provided:

```bash
tools/inspect_sass.sh build/transpose_bench
tools/profile_ncu.sh build/transpose_bench
```

Useful things to inspect:

- global vectorization: look for 128-bit global load/store instructions
- shared-memory conflicts: inspect `l1tex__data_bank_conflicts_pipe_lsu.sum`
- local-memory spills: confirm the kernel is not spilling registers

## Source Map

```text
include/cuda_memory_layout/swizzle.hpp       host-checkable swizzle math
include/cuda_memory_layout/transpose128.hpp  public kernel launch API
src/transpose128.cu                          naive, padded, swizzled kernels
src/main.cpp                                 small correctness demo
tests/test_swizzle.cpp                       bank-layout invariant tests
tests/test_transpose128.cu                   GPU correctness tests
benchmarks/bench_transpose128.cu             variant micro-benchmark
docs/whiteboard_challenge.md                 interview explanation
```
