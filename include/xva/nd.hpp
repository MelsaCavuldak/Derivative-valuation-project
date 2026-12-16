// nd.hpp - n-currency version of the study (dimension study, n = 3, 5, 10).
//
// Market: n FX rates (USD per unit of foreign ccy), correlated lognormal under Q^USD.
// Netting set: long call on the equally weighted basket of performances + one short
// call per currency (on its performance), so that the net value changes sign.
//
// All classical pricers are written in "vectorised" form: the inner point set
// (pseudo-random, Sobol' or Gauss-Hermite) is generated once per run, the
// date-dependent factors exp(b_i Z_i - s_i^2 tau / 2) are precomputed once per date,
// and each (path, date) state then costs N x n multiply-adds. This is the strongest
// form of nested simulation we could think of, so that a speed-up of the network
// cannot come from a weak competitor.
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "basket.hpp"
#include "exposure.hpp"
#include "sobol.hpp"

namespace xva::nd {

struct MarketN {
    int n = 3;
    std::vector<double> vol, rf, corr;  // corr row-major n x n
    double rd = 0.015, spread_bp = 120, recovery = 0.4;
    std::string source;
};

// Currencies (in this order): EUR GBP AUD JPY CHF CAD NZD SEK NOK SGD.
// Default parameters are STYLISED (illustrative vols, one-factor correlation
// rho_ij = beta_i beta_j, foreign rates of the order of end-2019 levels). If the file
// config/hist_market10.txt (written by python/calibrate_ecb.py from ECB data) exists,
// realised vols and historical correlations replace the stylised ones.
inline MarketN make_market(int n, const std::string& hist_file = "") {
    static const double VOL[10] = {0.060, 0.085, 0.075, 0.070, 0.065, 0.060, 0.080, 0.080, 0.090, 0.040};
    static const double BETA[10] = {0.80, 0.70, 0.70, 0.45, 0.60, 0.55, 0.70, 0.75, 0.70, 0.65};
    static const double RF[10] = {-0.005, 0.0075, 0.0075, -0.001, -0.0075, 0.0175, 0.010, 0.000, 0.015, 0.015};
    MarketN m;
    m.n = n;
    m.vol.assign(VOL, VOL + n);
    m.rf.assign(RF, RF + n);
    m.corr.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) m.corr[i * n + j] = i == j ? 1.0 : BETA[i] * BETA[j];
    m.source = "stylised";
    if (!hist_file.empty()) {
        std::ifstream f(hist_file);
        if (f) {
            std::string line;
            std::vector<std::vector<double>> rows;
            while (std::getline(f, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::stringstream ss(line);
                std::vector<double> r;
                double x;
                while (ss >> x) r.push_back(x);
                rows.push_back(r);
            }
            for (int i = 0; i < n; ++i) m.vol[i] = rows[0][i];
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) m.corr[i * n + j] = rows[1 + i][j];
            m.source = "historical (ECB, " + hist_file + ")";
        }
    }
    return m;
}

inline std::vector<double> cholesky_n(const std::vector<double>& a, int n) {
    std::vector<double> l(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = a[i * n + j];
            for (int k = 0; k < j; ++k) s -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                if (s <= 1e-12) throw std::runtime_error("correlation matrix not PD");
                l[i * n + i] = std::sqrt(s);
            } else l[i * n + j] = s / l[j * n + j];
        }
    return l;
}

struct PortfolioN {
    int n;
    double basket_notional = 20e6, K = 1.0, T = 2.0;
    double call_K = 1.04, call_T = 1.0, call_notional_total = 18e6;  // short calls, USD notional split equally
};

// Unit price of the basket call, state given by log performances and tau (exact formula
// for the geometric basket, used as control variate).
inline double geo_call(const MarketN& m, const std::vector<double>& logx, double tau, double K) {
    const int n = m.n;
    const double w = 1.0 / n;
    double mu = 0, var = 0;
    for (int i = 0; i < n; ++i) {
        mu += w * (logx[i] + (m.rd - m.rf[i] - 0.5 * m.vol[i] * m.vol[i]) * tau);
        for (int j = 0; j < n; ++j) var += w * w * m.vol[i] * m.vol[j] * m.corr[i * n + j] * tau;
    }
    const double df = std::exp(-m.rd * tau), sd = std::sqrt(var);
    const double d1 = (mu - std::log(K) + var) / sd, d2 = d1 - sd;
    return df * (std::exp(mu + 0.5 * var) * norm_cdf(d1) - K * norm_cdf(d2));
}

// ---------------------------------------------------------------------------------
// Inner point sets.
enum class Kind { MC, RQMC_CV, RQMC_COND, QUAD_COND };

struct PointSet {
    Kind kind;
    int N = 0, d = 0;              // number of points, dimension
    std::vector<double> g;         // N x d iid standard normals (before correlation)
    std::vector<double> wgt;       // N weights (sum 1)
};

inline PointSet make_points(Kind kind, int n, int param, unsigned long seed) {
    PointSet P;
    P.kind = kind;
    std::mt19937_64 rng(seed);
    if (kind == Kind::MC) {  // antithetic pseudo-random normals
        P.d = n; P.N = param;
        P.g.resize((size_t)P.N * n);
        std::normal_distribution<double> nd(0, 1);
        for (int p = 0; p < P.N / 2; ++p)
            for (int i = 0; i < n; ++i) { double z = nd(rng); P.g[(size_t)(2 * p) * n + i] = z; P.g[(size_t)(2 * p + 1) * n + i] = -z; }
    } else if (kind == Kind::RQMC_CV || kind == Kind::RQMC_COND) {
        P.d = kind == Kind::RQMC_CV ? n : n - 1;
        P.N = param;
        Sobol s(P.d);
        auto U = rqmc_uniforms(s, P.N, rng);
        P.g.resize(U.size());
        for (size_t k = 0; k < U.size(); ++k) P.g[k] = U[k] < 0.5 ? norm_inv_lower(U[k]) : -norm_inv_lower(1.0 - U[k]);
    } else {  // tensor Gauss-Hermite with m = param nodes per direction
        P.d = n - 1;
        GaussHermite gh(param);
        P.N = 1;
        for (int k = 0; k < P.d; ++k) P.N *= param;
        P.g.resize((size_t)P.N * P.d);
        P.wgt.resize(P.N);
        for (int q = 0; q < P.N; ++q) {
            int r = q;
            double w = 1;
            for (int k = 0; k < P.d; ++k) { int a = r % param; r /= param; P.g[(size_t)q * P.d + k] = gh.x[a]; w *= gh.w[a]; }
            P.wgt[q] = w;
        }
    }
    if (P.wgt.empty()) P.wgt.assign(P.N, 1.0 / P.N);
    return P;
}

// Date-dependent precomputation for one tau.
struct DateTables {
    int N, n, m;            // m = number of factor columns stored
    std::vector<double> E;  // N x m : exp(b_i Z_i - s_i^2 tau/2)  (i < m)
    std::vector<double> G;  // N : geometric factor (RQMC_CV) or conditional C factor (COND)
    double sig = 0;         // conditional residual vol (COND)
};

inline DateTables tables_for(const MarketN& mk, const std::vector<double>& L, const PointSet& P, double tau) {
    const int n = mk.n;
    DateTables T;
    T.N = P.N; T.n = n;
    const bool cond = P.kind == Kind::RQMC_COND || P.kind == Kind::QUAD_COND;
    T.m = cond ? n - 1 : n;
    T.E.resize((size_t)P.N * T.m);
    T.G.resize(P.N);
    const double sq = std::sqrt(tau);
    std::vector<double> z(n);
    for (int p = 0; p < P.N; ++p) {
        const double* g = &P.g[(size_t)p * P.d];
        // Z = L g on the available coordinates
        for (int i = 0; i < n; ++i) {
            double s = 0;
            const int lim = std::min(i + 1, P.d);
            for (int k = 0; k < lim; ++k) s += L[i * n + k] * g[k];
            z[i] = s;  // for COND and i = n-1 this omits the L_nn g_n term (integrated analytically)
        }
        for (int i = 0; i < T.m; ++i) T.E[(size_t)p * T.m + i] = std::exp(mk.vol[i] * sq * z[i] - 0.5 * mk.vol[i] * mk.vol[i] * tau);
        if (cond) {
            // C factor: exp(vol_n sqrt(tau) * sum_{j<n} L_nj g_j - vol_n^2 tau / 2); the remaining
            // exp(vol_n sqrt(tau) L_nn g_n) is integrated analytically (its mean exp(sig^2/2) restores the drift)
            const double vn = mk.vol[n - 1];
            T.G[p] = std::exp(vn * sq * z[n - 1] - 0.5 * vn * vn * tau);
        } else {
            double lg = 0;
            for (int i = 0; i < n; ++i) lg += (mk.vol[i] * sq * z[i] - 0.5 * mk.vol[i] * mk.vol[i] * tau) / n;
            T.G[p] = std::exp(lg);
        }
    }
    T.sig = mk.vol[n - 1] * sq * L[(n - 1) * n + (n - 1)];
    return T;
}

// Unit basket price of one state with precomputed tables.
inline double price_state(const MarketN& mk, const PointSet& P, const DateTables& T, const double* logx, double tau,
                          double K, double geo_exact) {
    const int n = mk.n;
    const double w = 1.0 / n;
    double c[16];
    for (int i = 0; i < n; ++i) c[i] = w * std::exp(logx[i] + (mk.rd - mk.rf[i]) * tau);
    const double df = std::exp(-mk.rd * tau);
    double acc = 0;
    if (P.kind == Kind::MC) {
        for (int p = 0; p < P.N; ++p) {
            const double* e = &T.E[(size_t)p * n];
            double b = 0;
            for (int i = 0; i < n; ++i) b += c[i] * e[i];
            acc += std::fmax(b - K, 0.0);
        }
        return df * acc / P.N;
    }
    if (P.kind == Kind::RQMC_CV) {
        double cg = 0;
        for (int i = 0; i < n; ++i) cg += w * std::log(c[i] / w);
        cg = std::exp(cg);
        for (int p = 0; p < P.N; ++p) {
            const double* e = &T.E[(size_t)p * n];
            double b = 0;
            for (int i = 0; i < n; ++i) b += c[i] * e[i];
            acc += std::fmax(b - K, 0.0) - std::fmax(cg * T.G[p] - K, 0.0);
        }
        return df * acc / P.N + geo_exact;
    }
    // conditional (RQMC or Gauss-Hermite): last currency integrated analytically
    const int m = n - 1;
    const double sig = T.sig, h = 0.5 * sig * sig;
    for (int p = 0; p < P.N; ++p) {
        const double* e = &T.E[(size_t)p * m];
        double A = 0;
        for (int i = 0; i < m; ++i) A += c[i] * e[i];
        const double C = c[n - 1] * T.G[p];  // E[C e^{sig g}] = C e^{h}
        const double kk = K - A;
        double v;
        if (kk <= 0) v = A - K + C * std::exp(h);
        else {
            const double d = std::log(C / kk) / sig;
            v = C * std::exp(h) * norm_cdf(d + sig) - kk * norm_cdf(d);
        }
        acc += P.wgt[p] * v;
    }
    return df * acc;
}

}  // namespace xva::nd
