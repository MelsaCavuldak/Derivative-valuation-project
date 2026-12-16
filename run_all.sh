#!/usr/bin/env bash
# Reproduces every number of the study. Usage: ./run_all.sh [n_outer]
set -euo pipefail
N_OUTER=${1:-5000}
cd "$(dirname "$0")"
mkdir -p out build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j >/dev/null
./build/test_pricers
./build/nnxva verify out
[ -f out/net_calm.txt ] || ./build/nnxva train out calm 500000 4000 80
[ -f out/net_wide.txt ] || ./build/nnxva train out wide 500000 4000 80
./build/nnxva bench out calm
./build/nnxva bench out wide
./build/nnxva copula out
./run_exposures.sh $N_OUTER
