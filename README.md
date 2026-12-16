# Neural Pricing and Counterparty Risk on FX Options

📄 Paper: [Derivative_Valuation_Project.pdf](report/Derivative_Valuation_Project.pdf)
📓 Notebooks: [`notebooks/`](notebooks/)

A comparative study of numerical methods and machine learning for derivative valuation and counterparty credit risk.

## 1. Background and motivation

In finance, the Monte Carlo method consists of simulating a very large number of possible scenarios for markets (exchange rates, equities, interest rates) and deriving an average or a distribution from them. Financial institutions use it wherever no simple formula exists: to value complex derivatives, to anticipate future market movements and, above all, to quantify financial risks.

Counterparty credit risk is one of these risks: the risk that a client defaults while owing money to the bank. The more favourable a transaction becomes to the bank, the more it stands to lose if the client defaults. To measure this risk, banks simulate how markets may evolve over several years and, at each future date of each scenario, revalue the portfolio held with that client. From these simulations they derive the key exposure measures: Expected Exposure (EE), Potential Future Exposure (PFE), Effective Expected Positive Exposure (EEPE) and the Credit Valuation Adjustment (CVA), which is the price of the client's default risk.

However, when a portfolio contains complex derivatives, such as options on multiple currencies, estimating future exposures becomes computationally expensive. These products have no closed-form price, so nested Monte Carlo simulations require an additional simulation at each future valuation point to estimate the remaining value of the derivative.

To illustrate the scale of this problem, in one of my experiments, 5,000 simulated paths across 52 valuation dates generate 260,000 market states. With 4,000 inner simulations per valuation, pricing a single option requires more than one billion simulated draws. Computing time thus becomes a real operational issue for banks.

What particularly interested me was the repetitive nature of these calculations. Two different simulated trajectories can lead to almost identical market conditions and, consequently, very similar derivative prices. Yet traditional nested simulations repeat the valuation process independently.

This observation led me to investigate whether previously computed valuations could be used to learn the underlying pricing function, rather than repeatedly solving the same numerical problem. The idea is to train a neural network once to map market conditions to an option price, then use it to value all scenarios in batches.

## 2. Research question

To what extent can neural networks reduce the computational cost of derivative valuation and counterparty risk estimation without compromising the reliability of financial risk measures?

Beyond accelerating pricing, I wanted to understand under which conditions machine learning becomes more relevant than conventional numerical methods, and in which market conditions it stops being reliable.

A neural network may produce accurate prices on average while generating significant errors in extreme market scenarios. From a risk management perspective, these errors can be particularly problematic, as they may affect the estimation of potential losses and counterparty exposures.

I therefore approached this problem from both a computational and a financial perspective, considering accuracy, robustness, scalability and the economic relevance of the resulting risk estimates.

## 3. Why it is interesting

This question matters first because it is a concrete issue for banks. Computing counterparty risk faster means it can be recomputed more often, under a wider range of stress scenarios, and that the bank can react more quickly when markets move.

I also wanted the comparison to be fair. Beating a naive Monte Carlo simulation is easy, so I compared the network with strong classical methods, namely quasi-Monte Carlo and quadrature. I judged them on the risk measures themselves rather than on prices alone, and I accepted from the start that the classical method might turn out to be the better choice.

Another important aspect is trust. A network can be very accurate on average and still be wrong precisely in the extreme scenarios that matter most for risk. Knowing where it stops being reliable is just as important as knowing whether it is fast.

Finally, this project brought together several fields that I enjoy working on: financial modelling, machine learning and high-performance implementation in C++, in a way that resembles the development of a real pricing library.

## 4. Methodology

I developed a quantitative framework combining stochastic modelling, numerical pricing methods and machine learning.

The approach consists of retaining the outer Monte Carlo simulation to generate future market scenarios while replacing the computationally expensive inner valuation process with a trained neural network.

I implemented and compared four valuation approaches:

- Classical nested Monte Carlo simulations.
- Randomised quasi-Monte Carlo using Sobol sequences and control variates.
- Conditional Gauss-Hermite quadrature.
- Neural network surrogate models, including differential machine learning.

The framework is based on correlated FX dynamics under the Garman-Kohlhagen model, using historical exchange rate data from the European Central Bank.

Rather than evaluating the models exclusively on pricing errors, I compared their ability to reproduce key counterparty risk measures:

- Expected Exposure (EE).
- Potential Future Exposure (PFE 95%).
- Effective Expected Positive Exposure (EEPE).
- Credit Valuation Adjustment (CVA).

All methods reprice exactly the same market states on the same machine. A method is accepted only if its largest relative error on CVA, peak PFE and EEPE stays below a common threshold on every simulation. Among the accepted methods, the fastest one wins. The cost of training the network is reported separately.

I also investigated the sensitivity of the models to interest rate changes, volatility, correlation structures, portfolio dimensionality and alternative market dynamics.

## 5. Main findings

For a ten-currency basket, the neural network trained on 300,000 market states achieved a 5.49× reduction in median repricing time compared with randomised quasi-Monte Carlo using 1,024 points, while satisfying the same predefined accuracy threshold.

| Metric | Result |
|---|---:|
| Neural network repricing time | 75.9 ms |
| RQMC repricing time | 416.6 ms |
| Computational speed-up | 5.49× |
| Risk metric error tolerance | 0.1% |
| Maximum observed relative error (neural network) | 0.0723% |
| Successful benchmark simulations | 30/30 |
| Estimated training cost break-even | 694 repricing runs |

I subsequently trained four additional neural networks to investigate the sensitivity of these results to training data and model initialisation. All five networks satisfied the predefined accuracy criterion across the thirty common simulation scenarios. They were all tested on the same market, so these are not fully independent trials.

However, the results also revealed an important limitation: for lower-dimensional problems, particularly three-currency baskets, conditional quadrature remains highly competitive and can provide a better balance between computational cost and accuracy.

Outside its training domain, the network degrades. When interest rates move away from the values seen in training, the consistency checks send the valuations back to quadrature. This protects accuracy, but the fallback then happens almost systematically and removes the speed-up.

Machine learning is therefore not systematically the optimal solution. Its relevance depends on the complexity of the instrument, the required accuracy and the frequency of repeated valuations.

## 6. Beyond pricing: financial reliability

To investigate the practical relevance of neural pricing for financial institutions, I extended the framework to several additional dimensions of counterparty risk:

- Differential learning of option prices and sensitivities (Greeks).
- Financial consistency checks, including monotonicity, convexity and pricing bounds.
- Hybrid valuation combining neural networks and numerical fallback mechanisms.
- Wrong-way risk through dependence between FX movements and counterparty default intensity.
- Collateral agreements, margin calls and margin period of risk.
- High-dimensional synthetic baskets involving up to 50 currencies.
- Alternative market dynamics using Student-t copulas and Heston-type stochastic volatility.

These experiments allowed me to investigate not only whether a neural network can approximate a derivative price, but also whether its predictions remain sufficiently reliable when used within a broader financial risk framework.

## 7. Research contribution

Neural networks have already been extensively studied in quantitative finance. The objective of this project is not to introduce neural pricing as an entirely new concept, but to contribute to the understanding of its practical limitations and advantages.

The main contribution of my research is to evaluate neural and conventional valuation methods under a common financial accuracy criterion, rather than comparing computational speed alone.

I also explicitly account for the initial cost of generating training data and fitting the neural network. This makes it possible to estimate when the computational investment becomes economically worthwhile.

Finally, by examining model uncertainty, pricing errors, financial constraints and counterparty risk measures, this project highlights the importance of model selection and validation before integrating machine learning into financial risk engines.

The findings suggest that neural networks can be particularly valuable for repeated, high-dimensional derivative valuations, while conventional numerical methods remain essential for lower-dimensional problems and for validating neural approximations.

Further validation across different market regimes and implied market parameters would be necessary before extending these conclusions to production environments.

## 8. Technical implementation

- C++: pricing engine, numerical simulations and computational benchmarks.
- Python & PyTorch: neural network training, differential learning and statistical analysis.
- Jupyter Notebooks: experimental validation, visualisation and reproducibility.
- LaTeX: research paper and mathematical documentation.
- ECB historical data: FX market parameter estimation.

## 9. Repository structure
## 10. Getting started
(identiques au README actuel)

## Author

Melsa Cavuldak

Independent research in quantitative finance, financial markets, machine learning and financial risk management.
