#!/usr/bin/env bash
# V2 study: 3-currency validation runs, historical (ECB) stress scenarios, dimension study.
# Requires the networks of run_all.sh and config/hist_*.cfg (python/calibrate_ecb.py --csv data/eurofxref-hist.csv).
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j >/dev/null
./build/test_sobol
# 3 currencies: networks retrained with other seeds (training variability)
[ -f out/net_calm_seed2.txt ] || ./build/nnxva train out calm 500000 4000 80 2
[ -f out/net_calm_seed3.txt ] || ./build/nnxva train out calm 500000 4000 80 3
# base scenario re-run so that the seed-2/3 networks are evaluated on the same paths
for s in 1 2 3; do ./build/nnxva exposure config/base.cfg out base $s 5000; done
# historical stress, networks NOT retrained
for s in 1 2 3; do ./build/nnxva exposure config/hist_base.cfg  out hist_base  $s 5000; done
for s in 1 2 3; do ./build/nnxva exposure config/hist_joint.cfg out hist_joint $s 5000; done
for sc in hist_spot hist_fx hist_spread; do ./build/nnxva exposure config/$sc.cfg out $sc 1 5000; done
# dimension study
for n in 3 5 10; do
  ./build/nnxva_nd refcheck $n out
  [ -f out/nd${n}_net_100k.txt ] || ./build/nnxva_nd train $n out 100000 60 100k
  [ -f out/nd${n}_net_300k.txt ] || ./build/nnxva_nd train $n out 300000 60 300k
  [ -f out/nd${n}_net_1m.txt ]   || ./build/nnxva_nd train $n out 1000000 60 1m
  for s in 1 2 3; do ./build/nnxva_nd exposure $n out $s 2000; done
done
