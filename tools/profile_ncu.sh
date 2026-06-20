#!/usr/bin/env bash
set -euo pipefail

binary="${1:-build/transpose_bench}"
iterations="${2:-10000}"

ncu \
  --metrics l1tex__data_bank_conflicts_pipe_lsu.sum \
  --target-processes all \
  "${binary}" "${iterations}"
