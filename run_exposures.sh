#!/usr/bin/env bash
# Exposure part only (networks already trained). Usage: ./run_exposures.sh [n_outer]
set -euo pipefail
N_OUTER=${1:-5000}
cd "$(dirname "$0")"
for s in 1 2 3; do
  ./build/nnxva exposure config/base.cfg  out base  $s $N_OUTER
  ./build/nnxva exposure config/joint.cfg out joint $s $N_OUTER
done
for sc in spot_only fx_stress spread_only; do
  ./build/nnxva exposure config/$sc.cfg out $sc 1 $N_OUTER
done
