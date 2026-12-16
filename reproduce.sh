#!/usr/bin/env bash
# One command to rebuild every number, figure, the notebook and the paper.
#   ./reproduce.sh            full study (about 1h30 on 4 cores)
# Trained networks in out/ are reused when present (delete out/ to retrain from scratch).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out figures
{ echo "date: $(date -u +%FT%TZ)"; uname -sr; (lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)') || true
  ${CXX:-g++} --version | head -1; cmake --version | head -1
  python3 -c "import sys,numpy,pandas,matplotlib;print('python',sys.version.split()[0],'numpy',numpy.__version__,'pandas',pandas.__version__,'matplotlib',matplotlib.__version__)"
  sha256sum data/eurofxref-hist.zip; } > out/environment.txt
# 1. build + unit tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j >/dev/null
./build/test_pricers && ./build/test_sobol
# 2. historical calibration from the ECB file shipped in data/
tmp=$(mktemp -d); unzip -q -o data/eurofxref-hist.zip -d "$tmp"
python3 python/calibrate_ecb.py --csv "$tmp/eurofxref-hist.csv"
# 3. 3-currency study (verification, training, per-price bench, exposures) then extended analysis
./run_all.sh
./run_extended_analysis.sh
# 4. tables, notebook, paper
python3 python/make_report_tables.py
python3 python/translate_tables_fr.py
python3 python/make_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
(cd report && for f in nnxva_paper nnxva_article_fr; do
   pdflatex -interaction=nonstopmode $f >/dev/null && bibtex $f >/dev/null \
   && pdflatex -interaction=nonstopmode $f >/dev/null && pdflatex -interaction=nonstopmode $f >/dev/null; done)
mv report/nnxva_paper.pdf report/Derivative_Valuation_Project.pdf
mv report/nnxva_article_fr.pdf report/Valorisation_des_produits_derives.pdf
echo "done: report/Derivative_Valuation_Project.pdf (EN), report/Valorisation_des_produits_derives.pdf (FR), notebooks/"
