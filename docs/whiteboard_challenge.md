# Whiteboard Challenge: Conflict-Free FP16 Shared-Memory Transpose

## Problem

Design a CUDA thread-block kernel that transposes a `128 x 128` matrix of
`__half` values.

Input:

```text
d_in[row * 128 + col]
```

Output:

```text
d_out[row * 128 + col] = d_in[col * 128 + row]
```

Constraints:

- one CUDA block
- `blockDim.x == 128`
- each thread owns one logical row during the global load phase
- shared memory stores one full `128 x 128` FP16 tile
- do not rely on padding as the primary bank-conflict fix
- preserve vectorized 128-bit global loads and stores

## The Trap

Ampere shared memory has 32 banks, and each bank word is 4 bytes. FP16 elements
are 2 bytes, so each bank word contains two adjacent FP16 elements.

For a naive shared tile:

```cpp
__shared__ __half tile[128][128];
```

the shared-memory bank is:

```text
bank = ((row * 128 + col) * 2 / 4) % 32
     = (row * 64 + col / 2) % 32
```

For a fixed column and warp rows `0..31`, `row * 64` contributes `0 mod 32`.
That means every lane maps to the same bank. This is the conflict pattern the
challenge is meant to expose.

Classic padding, such as `tile[128][129]`, changes the stride but creates an odd
FP16 row length. That is not a clean 128-bit vector layout and is a poor fit for
the stated goal of vectorized movement.

## Swizzle

The swizzle must operate on the 32-bit bank word coordinate, not directly on the
16-bit FP16 element coordinate.

```cpp
pair_col = col >> 1;
lane_half = col & 1;
swizzled_pair = pair_col ^ (row & 31);
swizzled_col = (swizzled_pair << 1) | lane_half;
```

This preserves the FP16 lane within a 32-bit word and only permutes the bank word
position.

For fixed logical column:

```text
bank = (row * 64 + (pair_col ^ (row & 31))) % 32
     = pair_col ^ row
```

Rows `0..31` therefore visit all banks exactly once.

## Kernel Flow

1. Each thread loads one input row from global memory.
2. Global loads use `uint4`, moving eight FP16 elements per instruction group.
3. Each element is stored into shared memory at its swizzled column.
4. The block synchronizes.
5. Each thread writes one output row.
6. The kernel reconstructs the same swizzled shared-memory address and writes
   eight FP16 values at a time back to global memory.

## Files To Study

- `include/cuda_memory_layout/swizzle.hpp`
- `src/transpose128.cu`
- `tests/test_swizzle.cpp`
- `tests/test_transpose128.cu`

## Interview Answer Outline

Say the key fact first:

```text
For FP16, the bank unit is not one element. It is a 32-bit word containing two
FP16 values, so the XOR must be applied to col >> 1, not blindly to col.
```

Then write the transformation:

```cpp
int pair = col >> 1;
int half = col & 1;
int swizzled_col = ((pair ^ (row & 31)) << 1) | half;
```

Then prove the bank invariant:

```text
bank(row, col) = (row * 64 + (pair ^ row)) % 32
               = pair ^ row
```

Since `row` covers `0..31` in a warp, the bank index also covers `0..31`.
