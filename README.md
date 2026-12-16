# Derivative Valuation Project

**Neural pricing and counterparty risk on FX basket options**

Fast and reliable repricing of derivatives inside counterparty-risk simulations: a C++ study that compares a neural-network pricer with classical numerical methods, at equal accuracy on the risk metrics that matter (EE, PFE, EEPE, CVA).

📄 Paper: [English](report/Derivative_Valuation_Project.pdf) · [Français](report/Valorisation_des_produits_derives.pdf)
📓 Notebooks: [`notebooks/`](notebooks/)

---

## Overview

To measure counterparty exposure, a bank simulates thousands of market scenarios and revalues its portfolio at every future date of every scenario. For an option on a basket of currencies there is no closed-form price, so each revaluation needs its own simulation. This *nested Monte Carlo* quickly reaches billions of draws.

Many of these revaluations are almost identical. The idea of this project is to train a neural network once and then use it to price all scenarios in batches. The question is whether the time saved is worth it, and where the network stops being reliable.

## Research question

> At equal accuracy on PFE, EEPE and CVA, which pricer is fastest, and in which market regime does it stop being reliable?

The network is not compared with a naive Monte Carlo only, but with the best classical alternatives, on exactly the same scenarios.

## Methods

**Market and portfolio**
- Correlated lognormal FX rates (Garman–Kohlhagen), EUR, GBP, AUD vs USD, extended to 5 and 10 currencies
- Netting set with a basket call and offsetting short vanilla calls
- Volatilities and correlations calibrated on ECB reference rates

**Pricers compared**
- Nested Monte Carlo
- Monte Carlo and randomised quasi-Monte Carlo (Sobol') with a geometric-basket control variate
- Conditional quadrature: one factor integrated analytically, Gauss–Hermite on the others
- Neural network (MLP) written in C++, with a hybrid mode that falls back to quadrature outside its validated domain
- Differential learning of prices and sensitivities (PyTorch)

**Risk metrics and tests**
- EE, PFE95, EEPE and unilateral CVA, with paired bootstrap over many seeds
- A common tolerance on all metrics to compare methods at equal accuracy, with training cost reported separately
- Historical stress (2019 vs March 2020), interest-rate shocks, wrong-way risk and collateral (CSA)
- Exploratory extensions: Student-t copula and Heston-type volatility

## Key takeaways

- For a small basket, conditional quadrature is as fast as the network and more accurate.
- With ten currencies, a well-validated network meets the accuracy target and is several times faster than quasi-Monte Carlo, once its training cost is amortised.
- Outside its training domain the network degrades quickly. Domain checks detect this, but the fallback removes most of the speed-up.

## Repository structure

```
include/xva/   C++20 header-only library: market model, pricers, Sobol', copulas, MLP, exposure engine
apps/          command-line drivers (3-currency study, dimension study)
tests/         unit tests (pricing limits, parity, convergence, Sobol')
python/        ECB calibration, plots, tables and notebook generation
config/        market scenarios (base, stress, historical)
data/          ECB reference rates
notebooks/     complete study and thematic notebooks
report/        papers (EN / FR) and LaTeX sources
out/, figures/ results and figures
```

## Getting started

Requirements: C++20 compiler with OpenMP, CMake ≥ 3.16, Python 3 (`requirements.txt`), Jupyter, LaTeX.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/test_pricers && ./build/test_sobol   # unit tests
./reproduce.sh                               # full study: experiments, tables, notebooks, papers
```

`run_all.sh` runs the 3-currency study and `run_extended_analysis.sh` the validation, stress and dimension studies.

## Limitations

Exposure is computed under the risk-neutral measure, the credit spread is a proxy, and rates and volatilities are constant in the main study. Results are measured on one machine and one calibrated market, so they should be validated again before being generalised to other portfolios.

## Author

**Melsa Cavuldak** · Quantitative Finance – Risk Management

## License

MIT
