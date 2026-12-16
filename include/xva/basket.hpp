// basket.hpp - FX basket option: the "expensive" reference pricer.
//
// Payoff at T (in USD):  N * max( sum_i w_i S_i(T)/S_i(0) - K , 0 )
// No closed form exists (sum of lognormals, plus a non-Gaussian copula), so the
// reference price at a future date t is computed by an inner Monte Carlo over the
// remaining life tau = T - t. Inside an exposure simulation this inner MC must be
// repeated on every outer path and every date: this is the bottleneck that the
// neural network removes.
#pragma once
#include <cmath>
#include <random>

#include "copula.hpp"
#include "gk.hpp"

namespace xva {

struct BasketOption {
    Vec3 w{1.0 / 3, 1.0 / 3, 1.0 / 3};
    double K = 1.0;       // strike on the basket of performances
    double T = 2.0;       // maturity (years)
    double notional = 20e6;
    double sign = +1.0;   // +1 long, -1 short
};

// Pricing state used both by the MC reference and by the neural network.
// x_i = S_i(t)/S_i(0) are the basket performances already realised.
struct BasketState {
    Vec3 logx{};    // log performances
    double tau = 0; // time to maturity
    Vec3 vol{};
    Vec3 rho{};
    double inv_nu = 0;  // 1/nu, 0 = Gaussian copula
};

// Unit price (per 1 USD of notional) by Monte Carlo with antithetic variates.
// rd, rf: rates (fixed, part of the product/market set-up, not NN inputs).
template <class Rng>
inline double basket_price_mc(const BasketState& s, const BasketOption& opt, double rd, const Vec3& rf,
                              int n_paths, Rng& rng, CopulaSampler& cop, double* stderr_out = nullptr) {
    Vec3 x{};
    for (int i = 0; i < NFX; ++i) x[i] = std::exp(s.logx[i]);
    if (s.tau <= 1e-10) {
        double b = 0;
        for (int i = 0; i < NFX; ++i) b += opt.w[i] * x[i];
        if (stderr_out) *stderr_out = 0;
        return std::fmax(b - opt.K, 0.0);
    }
    // precompute deterministic parts: a_i = w_i x_i exp((rd-rf-0.5 s^2) tau), b_i = s_i sqrt(tau)
    Vec3 a{}, b{};
    for (int i = 0; i < NFX; ++i) {
        a[i] = opt.w[i] * x[i] * std::exp((rd - rf[i] - 0.5 * s.vol[i] * s.vol[i]) * s.tau);
        b[i] = s.vol[i] * std::sqrt(s.tau);
    }
    const int half = n_paths / 2;
    double sum = 0, sum2 = 0;
    Vec3 z{};
    for (int p = 0; p < half; ++p) {
        cop.sample(rng, z);
        double bp = 0, bm = 0;
        for (int i = 0; i < NFX; ++i) {
            bp += a[i] * std::exp(b[i] * z[i]);
            bm += a[i] * std::exp(-b[i] * z[i]);
        }
        double v = 0.5 * (std::fmax(bp - opt.K, 0.0) + std::fmax(bm - opt.K, 0.0));
        sum += v;
        sum2 += v * v;
    }
    const double df = std::exp(-rd * s.tau);
    const double mean = sum / half;
    if (stderr_out) *stderr_out = df * std::sqrt(std::fmax(sum2 / half - mean * mean, 0.0) / half);
    return df * mean;
}


// ---------------------------------------------------------------------------
// Geometric basket call in closed form (Gaussian dependence).
// G(T) = exp( sum_i w_i log(x_i S_i(T)/S_i(t)) ) is lognormal and G <= arithmetic basket,
// so its price is (i) an exact lower bound and (ii) an ideal control variate.
inline double geometric_basket_call(const BasketState& s, const BasketOption& opt, double rd, const Vec3& rf) {
    double mu = 0, var = 0;
    Mat3 c = Market{.rho = s.rho}.corr();
    for (int i = 0; i < NFX; ++i) {
        mu += opt.w[i] * (s.logx[i] + (rd - rf[i] - 0.5 * s.vol[i] * s.vol[i]) * s.tau);
        for (int j = 0; j < NFX; ++j) var += opt.w[i] * opt.w[j] * s.vol[i] * s.vol[j] * c[i][j] * s.tau;
    }
    const double df = std::exp(-rd * s.tau);
    if (var <= 1e-16) return df * std::fmax(std::exp(mu) - opt.K, 0.0);
    const double sd = std::sqrt(var);
    const double d1 = (mu - std::log(opt.K) + var) / sd, d2 = d1 - sd;
    return df * (std::exp(mu + 0.5 * var) * norm_cdf(d1) - opt.K * norm_cdf(d2));
}

// Model-free no-arbitrage bounds on the arithmetic basket call, used by the hybrid pricer.
inline void basket_bounds(const BasketState& s, const BasketOption& opt, double rd, const Vec3& rf, double& lo, double& hi) {
    const double df = std::exp(-rd * s.tau);
    double fwd = 0;
    for (int i = 0; i < NFX; ++i) fwd += opt.w[i] * std::exp(s.logx[i] - rf[i] * s.tau + rd * s.tau);
    lo = std::fmax(df * std::fmax(fwd - opt.K, 0.0), geometric_basket_call(s, opt, rd, rf));
    hi = df * fwd;
}

// Monte Carlo with antithetics AND the geometric basket as control variate (beta = 1).
// Gaussian copula only (the control variate mean is known in closed form only there).
template <class Rng>
inline double basket_price_cvmc(const BasketState& s, const BasketOption& opt, double rd, const Vec3& rf, int n_paths,
                                Rng& rng, CopulaSampler& cop, double* stderr_out = nullptr) {
    if (s.tau <= 1e-10) return basket_price_mc(s, opt, rd, rf, 2, rng, cop, stderr_out);
    Vec3 a{}, b{}, g0{};
    double lg0 = 0;
    for (int i = 0; i < NFX; ++i) {
        const double m = s.logx[i] + (rd - rf[i] - 0.5 * s.vol[i] * s.vol[i]) * s.tau;
        a[i] = opt.w[i] * std::exp(m);
        b[i] = s.vol[i] * std::sqrt(s.tau);
        lg0 += opt.w[i] * m;
    }
    const int half = n_paths / 2;
    double sum = 0, sum2 = 0;
    Vec3 z{};
    for (int p = 0; p < half; ++p) {
        cop.sample(rng, z);
        double bp = 0, bm = 0, gz = 0;
        for (int i = 0; i < NFX; ++i) {
            bp += a[i] * std::exp(b[i] * z[i]);
            bm += a[i] * std::exp(-b[i] * z[i]);
            gz += opt.w[i] * b[i] * z[i];
        }
        const double gp = std::exp(lg0 + gz), gm = std::exp(lg0 - gz);
        const double v = 0.5 * (std::fmax(bp - opt.K, 0.0) - std::fmax(gp - opt.K, 0.0) +
                                std::fmax(bm - opt.K, 0.0) - std::fmax(gm - opt.K, 0.0));
        sum += v;
        sum2 += v * v;
    }
    const double df = std::exp(-rd * s.tau), mean = sum / half;
    if (stderr_out) *stderr_out = df * std::sqrt(std::fmax(sum2 / half - mean * mean, 0.0) / half);
    return df * mean + geometric_basket_call(s, opt, rd, rf);
}

// ---------------------------------------------------------------------------
// Deterministic pricer: conditioning + 2-D Gauss-Hermite quadrature (Gaussian copula).
// Write Z = L g with g iid N(0,1). Conditional on (g1, g2) the basket is
//   A(g1,g2) + C(g1,g2) * exp(s g3),
// so the expectation over g3 is a Black-Scholes-type formula (this removes the payoff
// kink). The remaining smooth 2-D integral is done with tensor Gauss-Hermite nodes.
struct GaussHermite {
    std::vector<double> x, w;  // nodes/weights for E[f(g)], g ~ N(0,1)
    explicit GaussHermite(int n) {
        // physicists' Hermite nodes by Newton iteration (Numerical Recipes 'gauher')
        std::vector<double> xh(n), wh(n);
        const double PIM4 = 0.7511255444649425;
        double z = 0, z1, pp = 0;
        for (int i = 0; i < (n + 1) / 2; ++i) {
            if (i == 0) z = std::sqrt(2.0 * n + 1) - 1.85575 * std::pow(2.0 * n + 1, -0.16667);
            else if (i == 1) z -= 1.14 * std::pow((double)n, 0.426) / z;
            else if (i == 2) z = 1.86 * z - 0.86 * xh[0];
            else if (i == 3) z = 1.91 * z - 0.91 * xh[1];
            else z = 2.0 * z - xh[i - 2];
            for (int it = 0; it < 100; ++it) {
                double p1 = PIM4, p2 = 0.0;
                for (int j = 0; j < n; ++j) {
                    double p3 = p2;
                    p2 = p1;
                    p1 = z * std::sqrt(2.0 / (j + 1)) * p2 - std::sqrt((double)j / (j + 1)) * p3;
                }
                pp = std::sqrt(2.0 * n) * p2;
                z1 = z;
                z = z1 - p1 / pp;
                if (std::fabs(z - z1) <= 1e-14) break;
            }
            xh[i] = z; xh[n - 1 - i] = -z;
            wh[i] = 2.0 / (pp * pp); wh[n - 1 - i] = wh[i];
        }
        x.resize(n); w.resize(n);
        for (int i = 0; i < n; ++i) { x[i] = xh[i] * std::sqrt(2.0); w[i] = wh[i] / std::sqrt(M_PI); }
    }
};

inline double basket_price_quad(const BasketState& s, const BasketOption& opt, double rd, const Vec3& rf,
                                const GaussHermite& gh) {
    const double df = std::exp(-rd * s.tau);
    if (s.tau <= 1e-10) {
        double b = 0;
        for (int i = 0; i < NFX; ++i) b += opt.w[i] * std::exp(s.logx[i]);
        return std::fmax(b - opt.K, 0.0);
    }
    const Mat3 L = cholesky(Market{.rho = s.rho}.corr());
    Vec3 a{}, b{};
    for (int i = 0; i < NFX; ++i) {
        a[i] = opt.w[i] * std::exp(s.logx[i] + (rd - rf[i] - 0.5 * s.vol[i] * s.vol[i]) * s.tau);
        b[i] = s.vol[i] * std::sqrt(s.tau);
    }
    const double sig = b[2] * L[2][2];
    const double h = 0.5 * sig * sig;
    const int n = (int)gh.x.size();
    double acc = 0;
    for (int i = 0; i < n; ++i) {
        const double g1 = gh.x[i];
        const double t1 = a[0] * std::exp(b[0] * L[0][0] * g1);
        double inner = 0;
        for (int j = 0; j < n; ++j) {
            const double g2 = gh.x[j];
            const double A = t1 + a[1] * std::exp(b[1] * (L[1][0] * g1 + L[1][1] * g2));
            const double C = a[2] * std::exp(b[2] * (L[2][0] * g1 + L[2][1] * g2));
            const double kk = opt.K - A;
            double v;
            if (kk <= 0) v = A - opt.K + C * std::exp(h);
            else {
                const double d2 = std::log(C / kk) / sig;
                v = C * std::exp(h) * norm_cdf(d2 + sig) - kk * norm_cdf(d2);
            }
            inner += gh.w[j] * v;
        }
        acc += gh.w[i] * inner;
    }
    return df * acc;
}

}  // namespace xva
