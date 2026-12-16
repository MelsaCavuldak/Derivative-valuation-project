// Sobol' checks: (1) 1-D stratification of every coordinate, (2) t-value of all 2-D
// projections for the first 2^m points, (3) RQMC error decay on a smooth integrand.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "xva/sobol.hpp"
using namespace xva;
int main() {
    const int D = 16, m = 12, N = 1 << m;
    Sobol s(D);
    auto P = s.points(N);
    int fails = 0;
    for (int j = 0; j < D; ++j) {
        std::vector<int> c(N, 0);
        for (int i = 0; i < N; ++i) c[P[i * D + j] >> (32 - m)]++;
        for (int k = 0; k < N; ++k) if (c[k] != 1) { ++fails; break; }
    }
    std::printf("1-D stratification: %s\n", fails ? "FAIL" : "OK");
    int tmax = 0;
    for (int j = 0; j < D; ++j)
        for (int l = j + 1; l < D; ++l) {
            int t = 0;
            for (; t <= m; ++t) {  // smallest t such that every elementary box of volume 2^(t-m) has 2^t points
                bool ok = true;
                for (int a = 0; a <= m - t && ok; ++a) {
                    int b = m - t - a;
                    std::vector<int> c(1 << (m - t), 0);
                    for (int i = 0; i < N; ++i) {
                        uint32_t hj = a ? P[i * D + j] >> (32 - a) : 0u, hl = b ? P[i * D + l] >> (32 - b) : 0u;
                        c[(hj << b) | hl]++;
                    }
                    for (int x : c) if (x != (1 << t)) { ok = false; break; }
                }
                if (ok) break;
            }
            tmax = std::max(tmax, t);
        }
    std::printf("max t-value over 2-D projections (m=%d): %d\n", m, tmax);
    for (int d : {5, 10}) {
        Sobol sd(d);
        for (int lg = 8; lg <= 16; lg += 4) {
            double se = 0;
            for (int r = 0; r < 20; ++r) {
                std::mt19937_64 rng(r + 1);
                auto U = rqmc_uniforms(sd, 1u << lg, rng);
                double acc = 0;
                for (size_t i = 0; i < (1u << lg); ++i) {
                    double f = 1;
                    for (int k = 0; k < d; ++k) f *= 1 + (U[i * d + k] - 0.5) / (k + 1);
                    acc += f;
                }
                acc /= (1u << lg);
                se += (acc - 1) * (acc - 1);
            }
            std::printf("d=%2d N=2^%d RMSE %.2e (MC would be ~%.1e)\n", d, lg, std::sqrt(se / 20), 0.2 / std::sqrt(double(1u << lg)));
        }
    }
    return fails;
}
