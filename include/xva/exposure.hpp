// exposure.hpp - netting set, outer Monte Carlo, exposure metrics and CVA.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "basket.hpp"
#include "gk.hpp"
#include "mlp.hpp"

namespace xva {

struct FxVanilla {
    int pair;          // 0 EURUSD, 1 GBPUSD, 2 AUDUSD
    bool is_call;
    double K, T, notional, sign;  // notional in foreign ccy, sign +1 long / -1 short
};

struct Portfolio {
    std::vector<FxVanilla> vanillas;
    BasketOption basket;
};

// The netting set used throughout the study (one corporate counterparty, no collateral).
inline Portfolio default_portfolio() {
    Portfolio p;
    // Short FX calls offset the long basket call (which is long the three currencies):
    // the net value changes sign across scenarios, so netting matters.
    p.vanillas = {
        {0, true, 1.14, 1.5, 15e6, -1},  // short EURUSD call
        {0, false, 1.08, 1.0, 10e6, +1}, // long EURUSD put
        {1, true, 1.33, 2.0, 6e6, -1},   // short GBPUSD call
        {2, true, 0.71, 1.0, 15e6, -1},  // short AUDUSD call
    };
    p.basket = BasketOption{{1.0 / 3, 1.0 / 3, 1.0 / 3}, 1.0, 2.0, 20e6, +1};
    return p;
}

// Neural-network input vector (11 features), shared by training and inference.
inline void nn_features(const BasketState& s, double* f) {
    f[0] = s.logx[0]; f[1] = s.logx[1]; f[2] = s.logx[2];
    f[3] = s.tau;
    f[4] = s.vol[0]; f[5] = s.vol[1]; f[6] = s.vol[2];
    f[7] = s.rho[0]; f[8] = s.rho[1]; f[9] = s.rho[2];
    f[10] = s.inv_nu;
}
constexpr int NN_IN = 11;

struct TimeGrid {
    std::vector<double> t;
    TimeGrid(double horizon, int n) { for (int k = 0; k <= n; ++k) t.push_back(horizon * k / n); }
};

// Outer scenarios: spots[p][k][i]. Same copula family on each time step as in pricing.
inline std::vector<double> simulate_fx(const Market& mk, const TimeGrid& g, int n_paths, unsigned long seed) {
    const int nd = (int)g.t.size();
    std::vector<double> S((size_t)n_paths * nd * NFX);
    auto table = mk.nu > 0 ? std::make_shared<TToNormalTable>(mk.nu) : nullptr;
#pragma omp parallel for schedule(static)
    for (int p = 0; p < n_paths; ++p) {
        std::mt19937_64 rng(seed * 1000003ULL + p);
        CopulaSampler cop(mk.rho, table);
        Vec3 s = mk.spot, z{};
        for (int i = 0; i < NFX; ++i) s[i] *= mk.spot_shock[i];
        for (int i = 0; i < NFX; ++i) S[((size_t)p * nd + 0) * NFX + i] = s[i];
        for (int k = 1; k < nd; ++k) {
            const double dt = g.t[k] - g.t[k - 1];
            cop.sample(rng, z);
            for (int i = 0; i < NFX; ++i) {
                s[i] *= std::exp((mk.rd - mk.rf[i] - 0.5 * mk.vol[i] * mk.vol[i]) * dt + mk.vol[i] * std::sqrt(dt) * z[i]);
                S[((size_t)p * nd + k) * NFX + i] = s[i];
            }
        }
    }
    return S;
}

// Mark-to-market of the vanilla part on every path/date (closed form, cheap).
inline std::vector<double> value_vanillas(const Portfolio& pf, const Market& mk, const TimeGrid& g,
                                          const std::vector<double>& S, int n_paths) {
    const int nd = (int)g.t.size();
    std::vector<double> V((size_t)n_paths * nd, 0.0);
#pragma omp parallel for schedule(static)
    for (int p = 0; p < n_paths; ++p)
        for (int k = 0; k < nd; ++k) {
            double v = 0;
            for (auto& o : pf.vanillas) {
                const double tau = o.T - g.t[k];
                if (tau <= 1e-12) continue;  // expired: settled, no more exposure
                const double s = S[((size_t)p * nd + k) * NFX + o.pair];
                v += o.sign * o.notional * garman_kohlhagen(s, o.K, tau, mk.vol[o.pair], mk.rd, mk.rf[o.pair], o.is_call);
            }
            V[(size_t)p * nd + k] = v;
        }
    return V;
}

inline BasketState basket_state(const Market& mk, const BasketOption& b, double t, const double* s) {
    BasketState st;
    for (int i = 0; i < NFX; ++i) st.logx[i] = std::log(s[i] / mk.spot[i]);
    st.tau = b.T - t;
    st.vol = mk.vol;
    st.rho = mk.rho;
    st.inv_nu = mk.nu > 0 ? 1.0 / mk.nu : 0.0;
    return st;
}

// Reference: nested Monte Carlo on every (path, date).
inline std::vector<double> value_basket_mc(const Portfolio& pf, const Market& mk, const TimeGrid& g,
                                           const std::vector<double>& S, int n_paths, int n_inner, unsigned long seed) {
    const int nd = (int)g.t.size();
    std::vector<double> V((size_t)n_paths * nd, 0.0);
    auto table = mk.nu > 0 ? std::make_shared<TToNormalTable>(mk.nu) : nullptr;
#pragma omp parallel for schedule(dynamic, 16)
    for (int p = 0; p < n_paths; ++p) {
        std::mt19937_64 rng(seed * 7919ULL + p);
        CopulaSampler cop(mk.rho, table);
        for (int k = 0; k < nd; ++k) {
            if (pf.basket.T - g.t[k] <= 1e-12) continue;
            BasketState st = basket_state(mk, pf.basket, g.t[k], &S[((size_t)p * nd + k) * NFX]);
            V[(size_t)p * nd + k] = pf.basket.sign * pf.basket.notional *
                                    basket_price_mc(st, pf.basket, mk.rd, mk.rf, n_inner, rng, cop);
        }
    }
    return V;
}

// Proxy: neural network, batched float inference on all (path, date) pairs.
inline std::vector<double> value_basket_nn(const Portfolio& pf, const Market& mk, const TimeGrid& g,
                                           const std::vector<double>& S, int n_paths, const FastMLP& net) {
    const int nd = (int)g.t.size();
    const size_t N = (size_t)n_paths * nd;
    std::vector<double> V(N, 0.0);
    const int B = 1024;
#pragma omp parallel
    {
        std::vector<float> X((size_t)NN_IN * B);
        std::vector<double> out(B), f(NN_IN);
        std::vector<size_t> ids(B);
#pragma omp for schedule(static)
        for (long start = 0; start < (long)N; start += B) {
            int nb = 0;
            for (size_t q = start; q < std::min(N, (size_t)start + B); ++q) {
                const int k = q % nd;
                if (pf.basket.T - g.t[k] <= 1e-12) continue;
                BasketState st = basket_state(mk, pf.basket, g.t[k], &S[q * NFX]);
                nn_features(st, f.data());
                for (int j = 0; j < NN_IN; ++j) X[(size_t)j * B + nb] = (float)f[j];
                ids[nb++] = q;
            }
            if (nb == 0) continue;
            // compact the feature-major buffer to width nb
            std::vector<float> Xc((size_t)NN_IN * nb);
            for (int j = 0; j < NN_IN; ++j) std::copy_n(&X[(size_t)j * B], nb, &Xc[(size_t)j * nb]);
            net.predict_batch(Xc.data(), nb, out.data());
            for (int b = 0; b < nb; ++b) V[ids[b]] = pf.basket.sign * pf.basket.notional * out[b];
        }
    }
    return V;
}

struct ExposureMetrics {
    std::vector<double> EE, ENE, PFE95, EEE, EPE_mtm;
    double EEPE = 0, CVA = 0, maxPFE = 0;
};

// EE, PFE(95%), effective EE, EEPE over the first year (Basel), unilateral CVA.
inline ExposureMetrics compute_metrics(const std::vector<double>& V, const TimeGrid& g, int n_paths, const Market& mk,
                                       double q = 0.95, double last_maturity = 2.0) {
    const int nd = (int)g.t.size();
    ExposureMetrics m;
    m.EE.resize(nd); m.ENE.resize(nd); m.PFE95.resize(nd); m.EEE.resize(nd);
    std::vector<double> e(n_paths);
    for (int k = 0; k < nd; ++k) {
        double ee = 0, ene = 0;
        for (int p = 0; p < n_paths; ++p) {
            const double v = V[(size_t)p * nd + k];
            e[p] = std::fmax(v, 0.0);
            ee += e[p];
            ene += std::fmin(v, 0.0);
        }
        m.EE[k] = ee / n_paths;
        m.ENE[k] = ene / n_paths;
        const size_t qi = std::min((size_t)n_paths - 1, (size_t)std::ceil(q * n_paths) - 1);
        std::nth_element(e.begin(), e.begin() + qi, e.end());
        m.PFE95[k] = e[qi];
        m.EEE[k] = k == 0 ? m.EE[0] : std::fmax(m.EEE[k - 1], m.EE[k]);
        m.maxPFE = std::fmax(m.maxPFE, m.PFE95[k]);
    }
    // EEPE: time-average of effective EE over the first year
    double acc = 0, tt = 0;
    const double h_eepe = std::min(1.0, last_maturity);  // Basel CRE53: 1 year or longest maturity if shorter
    for (int k = 1; k < nd && g.t[k] <= h_eepe + 1e-9; ++k) {
        const double dt = g.t[k] - g.t[k - 1];
        acc += m.EEE[k] * dt;
        tt += dt;
    }
    m.EEPE = acc / tt;
    // CVA = (1-R) sum DF(t_k) EE(t_k) PD(t_{k-1}, t_k), hazard from proxy spread (credit triangle)
    const double lambda = mk.spread_bp * 1e-4 / (1.0 - mk.recovery);
    double cva = 0;
    for (int k = 1; k < nd; ++k) {
        const double pd = std::exp(-lambda * g.t[k - 1]) - std::exp(-lambda * g.t[k]);
        const double ee_mid = 0.5 * (m.EE[k - 1] + m.EE[k]);
        const double t_mid = 0.5 * (g.t[k - 1] + g.t[k]);
        cva += std::exp(-mk.rd * t_mid) * ee_mid * pd;
    }
    m.CVA = (1.0 - mk.recovery) * cva;
    return m;
}

struct Timer {
    std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
    double sec() const { return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(); }
};

}  // namespace xva
