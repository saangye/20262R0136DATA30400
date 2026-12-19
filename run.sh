#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
bundle="${1:-artifacts/repro/v24-c1-scores.npz}"
output="${2:-2022320108_final.csv}"
if [[ ! -f "$bundle" ]]; then
    printf 'Missing score bundle: %s\nDownload the bundle described in README.md or build it from the archived caches.\n' "$bundle" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
exec "${PYTHON:-python}" -m tools.reproduce_v24 replay "$bundle" "$output"
