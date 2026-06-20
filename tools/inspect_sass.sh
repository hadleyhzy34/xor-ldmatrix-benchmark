#!/usr/bin/env bash
set -euo pipefail

binary="${1:-build/transpose_bench}"

cuobjdump --dump-sass "${binary}" | grep -E "LDG|STG|LDS|STS|transpose128" || true
