// gk.hpp - Garman-Kohlhagen closed form for FX vanilla options.
#pragma once
#include <cmath>

namespace xva {

inline double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// Price in domestic ccy of an option on 1 unit of foreign ccy.
// S: spot (dom per for), K: strike, tau: time to expiry, sigma: vol,
// rd / rf: domestic / foreign continuously compounded rates.
inline double garman_kohlhagen(double S, double K, double tau, double sigma, double rd, double rf, bool is_call) {
    if (tau <= 0.0) return is_call ? std::fmax(S - K, 0.0) : std::fmax(K - S, 0.0);
    const double sq = sigma * std::sqrt(tau);
    const double d1 = (std::log(S / K) + (rd - rf + 0.5 * sigma * sigma) * tau) / sq;
    const double d2 = d1 - sq;
    const double dfd = std::exp(-rd * tau), dff = std::exp(-rf * tau);
    return is_call ? S * dff * norm_cdf(d1) - K * dfd * norm_cdf(d2)
                   : K * dfd * norm_cdf(-d2) - S * dff * norm_cdf(-d1);
}

}  // namespace xva
