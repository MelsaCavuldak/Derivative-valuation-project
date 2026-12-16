// copula.hpp - Gaussian and Student-t copulas with standard normal marginals.
//
// A Student-t copula keeps every FX marginal exactly lognormal (so each pair is
// still consistent with its Garman-Kohlhagen vanilla price) while adding tail
// dependence: joint extreme moves become more likely, which matters for a basket.
//
// Sampling the t-copula needs z_i = Phi^{-1}( T_nu(t_i) ) for every draw. Calling
// an incomplete-beta function each time is slow, so the map t -> z is tabulated once
// per nu and interpolated (a classic "copula acceleration" trick).
#pragma once
#include <cmath>
#include <memory>
#include <random>
#include <vector>

#include "common.hpp"

namespace xva {

// ---------- special functions ---------------------------------------------
// Continued fraction for the regularized incomplete beta function (Numerical Recipes).
inline double betacf(double a, double b, double x) {
    const int MAXIT = 300;
    const double EPS = 1e-14, FPMIN = 1e-300;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0, c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= MAXIT; ++m) {
        int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (std::fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (std::fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c; h *= del;
        if (std::fabs(del - 1.0) < EPS) break;
    }
    return h;
}

inline double betai(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log(1.0 - x));
    return (x < (a + 1.0) / (a + b + 2.0)) ? bt * betacf(a, b, x) / a : 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

// Lower tail of the Student-t cdf, P(T <= -|t|), accurate far in the tails.
inline double student_tail(double t, double nu) { return 0.5 * betai(0.5 * nu, 0.5, nu / (nu + t * t)); }

// Inverse standard normal cdf of a lower-tail probability p in (0, 0.5]:
// Acklam's rational approximation + one Halley refinement step.
inline double norm_inv_lower(double p) {
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                               1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                               6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                               -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                               3.754408661907416e+00};
    double x;
    if (p < 0.02425) {
        double q = std::sqrt(-2 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else {
        double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }
    double e = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
    double u = e * std::sqrt(2 * M_PI) * std::exp(x * x / 2);
    return x - u / (1 + x * u / 2);
}

// ---------- tabulated t -> z map -------------------------------------------
class TToNormalTable {
public:
    explicit TToNormalTable(double nu, double tmax = 60.0, int n = 24001) : nu_(nu), tmax_(tmax), n_(n) {
        h_ = tmax_ / (n_ - 1);
        z_.resize(n_);
        z_[0] = 0.0;
        for (int i = 1; i < n_; ++i) {
            double t = i * h_;
            double p = student_tail(t, nu_);
            z_[i] = p > 1e-300 ? -norm_inv_lower(p) : 37.5;
        }
    }
    // odd function: z(-t) = -z(t)
    inline double operator()(double t) const {
        double a = std::fabs(t) / h_;
        int i = static_cast<int>(a);
        double z;
        if (i >= n_ - 1) z = z_[n_ - 1];
        else { double w = a - i; z = (1.0 - w) * z_[i] + w * z_[i + 1]; }
        return t < 0 ? -z : z;
    }
    double nu() const { return nu_; }
private:
    double nu_, tmax_, h_;
    int n_;
    std::vector<double> z_;
};

// ---------- copula sampler ---------------------------------------------------
// Produces vectors of dependent standard normals (normal marginals) whose
// dependence is a Gaussian copula (nu <= 0) or a Student-t copula (nu > 0).
class CopulaSampler {
public:
    CopulaSampler(const Vec3& rho, double nu) : L_(cholesky(Market{.rho = rho}.corr())), nu_(nu) {
        if (nu_ > 0) table_ = std::make_shared<TToNormalTable>(nu_);
    }
    CopulaSampler(const Vec3& rho, std::shared_ptr<TToNormalTable> table)
        : L_(cholesky(Market{.rho = rho}.corr())), nu_(table ? table->nu() : 0.0), table_(std::move(table)) {}

    // Fills z (and its antithetic -z) from raw iid normals g and chi-square scale.
    template <class Rng>
    inline void sample(Rng& rng, Vec3& z) {
        Vec3 g{};
        for (int i = 0; i < NFX; ++i) g[i] = nd_(rng);
        Vec3 y{};
        for (int i = 0; i < NFX; ++i) {
            double s = 0;
            for (int k = 0; k <= i; ++k) s += L_[i][k] * g[k];
            y[i] = s;
        }
        if (nu_ > 0) {
            double w = chi_(rng);  // chi-square(nu)
            double scale = std::sqrt(nu_ / w);
            for (int i = 0; i < NFX; ++i) z[i] = (*table_)(y[i] * scale);
        } else {
            z = y;
        }
    }
    void reset_chi() { if (nu_ > 0) chi_ = std::chi_squared_distribution<double>(nu_); }
    double nu() const { return nu_; }

private:
    Mat3 L_;
    double nu_;
    std::shared_ptr<TToNormalTable> table_;
    std::normal_distribution<double> nd_{0.0, 1.0};
    std::chi_squared_distribution<double> chi_{nu_ > 0 ? nu_ : 1.0};
};

}  // namespace xva
