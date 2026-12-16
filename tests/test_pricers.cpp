// Sanity checks: (1) basket MC with weight on a single pair = Garman-Kohlhagen;
// (2) t-copula keeps marginals standard normal; (3) put-call parity of GK.
#include <cstdio>
#include "xva/exposure.hpp"
using namespace xva;
int test_basket_methods();
int main() {
    Market mk;
    int fails = 0;
    for (double nu : {0.0, 4.0}) {
        BasketOption b; b.w = {1.0, 0.0, 0.0}; b.K = 1.02; b.T = 1.0;
        BasketState s; s.logx = {0.01, 0, 0}; s.tau = 0.8; s.vol = {0.1, 0.1, 0.1}; s.rho = {0.6, 0.4, 0.4};
        auto tab = nu > 0 ? std::make_shared<TToNormalTable>(nu) : nullptr;
        CopulaSampler cop(s.rho, tab);
        std::mt19937_64 rng(1);
        double se;
        double mc = basket_price_mc(s, b, mk.rd, mk.rf, 2000000, rng, cop, &se);
        double gk = garman_kohlhagen(std::exp(0.01), 1.02, 0.8, 0.1, mk.rd, mk.rf[0], true);
        bool ok = std::fabs(mc - gk) < 4 * se;
        fails += !ok;
        std::printf("nu=%g  MC %.6f +- %.6f   GK %.6f   %s\n", nu, mc, se, gk, ok ? "OK" : "FAIL");
    }
    {   // marginal moments of the t-copula
        CopulaSampler cop({0.7, 0.5, 0.5}, std::make_shared<TToNormalTable>(3.0));
        std::mt19937_64 rng(3);
        double m = 0, v = 0, k4 = 0; const int n = 2000000; Vec3 z;
        for (int i = 0; i < n; ++i) { cop.sample(rng, z); m += z[1]; v += z[1] * z[1]; k4 += z[1] * z[1] * z[1] * z[1]; }
        m /= n; v /= n; k4 /= n;
        bool ok = std::fabs(m) < 5e-3 && std::fabs(v - 1) < 5e-3 && std::fabs(k4 - 3) < 3e-2;
        fails += !ok;
        std::printf("t-copula marginal: mean %.4f var %.4f kurt %.3f (expect 0,1,3)  %s\n", m, v, k4, ok ? "OK" : "FAIL");
    }
    {
        double c = garman_kohlhagen(1.1, 1.05, 0.5, 0.09, 0.015, -0.005, true);
        double p = garman_kohlhagen(1.1, 1.05, 0.5, 0.09, 0.015, -0.005, false);
        double par = 1.1 * std::exp(0.005 * 0.5) - 1.05 * std::exp(-0.015 * 0.5);
        bool ok = std::fabs(c - p - par) < 1e-12;
        fails += !ok;
        std::printf("GK put-call parity error %.2e  %s\n", c - p - par, ok ? "OK" : "FAIL");
    }
    fails += test_basket_methods();
    return fails;
}
// appended: quadrature vs CV-MC vs plain MC on a 3-asset basket
int test_basket_methods() {
    Market mk; BasketOption b;
    BasketState s; s.logx = {0.03, -0.02, 0.01}; s.tau = 1.3; s.vol = {0.08, 0.15, 0.12}; s.rho = {0.7, 0.3, 0.5};
    CopulaSampler cop(s.rho, nullptr);
    std::mt19937_64 rng(5);
    double se1, se2;
    double mc = basket_price_mc(s, b, mk.rd, mk.rf, 4000000, rng, cop, &se1);
    double cv = basket_price_cvmc(s, b, mk.rd, mk.rf, 400000, rng, cop, &se2);
    std::printf("basket: MC %.7f +- %.1e | CV-MC %.7f +- %.1e | geo %.7f\n", mc, se1, cv, se2, geometric_basket_call(s, b, mk.rd, mk.rf));
    int fails = 0;
    for (int n : {8, 12, 16, 24, 32, 64}) {
        double q = basket_price_quad(s, b, mk.rd, mk.rf, GaussHermite(n));
        std::printf("  quad n=%2d : %.9f  (diff to CV-MC %.1e)\n", n, q, q - cv);
        if (n >= 24 && std::fabs(q - cv) > 4 * se2) ++fails;
    }
    return fails;
}
