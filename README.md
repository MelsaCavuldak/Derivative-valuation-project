# nnxva — Fast pricing for counterparty exposure: neural proxies vs classical numerics

A small, fully reproducible C++ study of a question that counterparty-risk teams face every day:

> **At equal accuracy on PFE, EEPE and CVA, which pricer is fastest, and in which market regime does it stop being reliable?**

Computing exposure metrics means repricing every trade of a netting set on every Monte Carlo scenario and every future date
(here 5,000 paths × 52 dates = 260,000 repricings of an exotic per run). This repository compares, **on identical outer scenarios**:

| Basket pricer | Idea |
|---|---|
| Nested Monte Carlo | antithetic inner simulation at each (path, date) |
| MC + control variate | geometric basket (closed form) as control variate |
| RQMC + control variate | Sobol' (Joe–Kuo directions) with random digital shift, geometric control variate, vectorised |
| Conditional quadrature | exact integration of one lognormal factor + Gauss–Hermite on the others (reference at 64×64 for 3 FX) |
| MLP (C++) | network trained on noisy MC labels, batched float32 inference, training cost reported separately |
| Hybrid | MLP inside its validated domain and no-arbitrage bounds, quadrature otherwise |

**Main findings (3 seeds, worst seed must meet the tolerance on CVA, peak PFE and EEPE; see the paper).**
- *3 currencies.* The network reprices about **100× faster than nested MC (4,000 inner paths)** with a CVA error below 0.2%, but exact conditioning with a 6×6 quadrature is about as fast and far more accurate. The network's error is a bias set by the training run (CVA error −0.3 to +7.5 USD across three training seeds).
- *Noisy MC prices bias EE/EEPE upwards* (Jensen); deterministic pricers do not.
- *Historical stress (ECB reference rates, realised vols and correlations, Feb–Apr 2020 vs the same window of 2019; a historical, not implied, calibration).* A network trained on calm parameters misprices CVA by about 0.8% out of domain; the hybrid rule falls back on every such state and loses the speed-up.
- *5 and 10 currencies vs RQMC + control variate.* At 1% the classical pricer (64 points) is faster in every dimension. At 0.1% the network is faster only for 3 currencies (1.1× vs quadrature) and 10 currencies (1.6× vs RQMC+CV with 512 points), with a break-even of about 12,600 and 2,500 runs after training. At 10 currencies its worst error is 0.099%, just inside the tolerance. The crossover exists but is narrow and fragile.

## Repository layout

```
include/xva/        C++20 header-only library
  common.hpp        market data, Cholesky, config reader
  gk.hpp            Garman–Kohlhagen
  copula.hpp        Gaussian / Student-t copula (tabulated t→normal map)
  basket.hpp        basket pricers: MC, MC+CV, conditional quadrature, bounds
  mlp.hpp           MLP: training (Adam, OpenMP) and fast batched inference
  exposure.hpp      netting set, outer simulation, EE / PFE95 / EEPE / CVA
  sobol.hpp         Sobol' sequence (Joe–Kuo directions), random digital shift
  nd.hpp            n-currency market, portfolio and vectorised pricers (MC, RQMC+CV, RQMC+cond., tensor quadrature)
apps/nnxva.cpp      driver: verify | train | bench | exposure | copula
apps/nnxva_nd.cpp   dimension study: train | refcheck | exposure (3, 5, 10 currencies)
tests/              unit tests (GK limit, parity, copula marginals, pricer agreement, Sobol' stratification and RQMC rate)
config/             stylised scenarios and historical ECB scenarios (hist_*.cfg, hist_market10.txt)
data/               eurofxref-hist.zip (ECB reference rates, as downloaded)
python/             ECB calibration, plotting, proxy spreads, notebook and table generators
report/references_verification.md   how each reference was checked
notebooks/          English complete study and thematic notebooks
report/             LaTeX papers, two-column: nnxva_paper (English) and nnxva_article_fr (French), with compiled PDFs
out/                CSV results used by the notebook and the paper
figures/            PDF/PNG figures
```

## Build and run

Requirements: a C++20 compiler with OpenMP (GCC ≥ 10 or Clang), CMake ≥ 3.16, Python 3 with the packages of `requirements.txt` and `jupyter`, and a LaTeX distribution for the papers (with French babel support, e.g. Debian/Ubuntu `texlive-lang-french`).

One command rebuilds everything (tests, ECB calibration from `data/eurofxref-hist.zip`, all experiments with fixed seeds, tables, notebook, paper) and writes software versions, hardware and the data checksum to `out/environment.txt`:

```bash
./reproduce.sh          # about 1h30 on 4 cores
```

Individual steps:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/test_pricers && ./build/test_sobol                  # unit tests
python3 python/calibrate_ecb.py --csv eurofxref-hist.csv    # writes config/hist_*.cfg, config/hist_market10.txt
./run_all.sh                                                # 3-currency study (V1)
./run_extended_analysis.sh                                                 # seeds, historical stress, 5/10 currencies
./build/nnxva exposure config/base.cfg out base 1 5000      # one exposure run
./build/nnxva_nd exposure 10 out 1 2000                     # one dimension-study run
python3 python/make_report_tables.py && python3 python/translate_tables_fr.py && python3 python/make_notebook.py
```

## Modelling choices and limits

- Correlated lognormal FX under the USD risk-neutral measure; PFE95 is computed under Q to compare pricers under identical dynamics (not a real-world forecast).
- Unilateral CVA, default independent of exposure, hazard rate from a **proxy** spread (rating × sector × region, illustrative grid).
- No collateral, margin period of risk or wrong-way risk; constant rates and vols (no Heston/LSV). The historical stress uses realised vols and correlations on short windows (44–46 daily returns), with bootstrap confidence intervals; the earlier stylised scenario *inspired by* March 2020 is kept in the appendix of the paper.
- Student-t copula implemented and compared statically; time-consistent dependence in the exposure engine is future work.

## License

MIT
