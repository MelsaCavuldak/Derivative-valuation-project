// common.hpp - basic types, market description, linear algebra helpers.
#pragma once
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xva {

constexpr int NFX = 3;                       // number of FX pairs (EURUSD, GBPUSD, AUDUSD)
using Vec3 = std::array<double, NFX>;
using Mat3 = std::array<std::array<double, NFX>, NFX>;

// Market / model parameters of one regime (base or stressed).
// Domestic currency is USD; each pair is quoted as USD per 1 unit of foreign ccy.
struct Market {
    Vec3 spot{1.12, 1.31, 0.70};             // inception spots (basket reference levels)
    Vec3 spot_shock{1.0, 1.0, 1.0};          // instantaneous shock: simulation starts at spot*spot_shock
    Vec3 vol{0.06, 0.085, 0.075};            // lognormal vols
    double rd = 0.015;                        // USD rate (cont. comp.)
    Vec3 rf{-0.005, 0.0075, 0.010};           // EUR, GBP, AUD rates
    Vec3 rho{0.60, 0.45, 0.45};               // (EG, EA, GA) pairwise correlations
    double nu = 0.0;                          // Student-t copula dof (<=0 : Gaussian copula, V1)
    // credit
    double spread_bp = 120.0;                 // proxy CDS spread of the counterparty
    double recovery = 0.40;

    Mat3 corr() const {
        Mat3 c{};
        for (int i = 0; i < NFX; ++i) c[i][i] = 1.0;
        c[0][1] = c[1][0] = rho[0];
        c[0][2] = c[2][0] = rho[1];
        c[1][2] = c[2][1] = rho[2];
        return c;
    }
};

// Lower Cholesky factor; throws if the matrix is not positive definite.
inline Mat3 cholesky(const Mat3& a) {
    Mat3 l{};
    for (int i = 0; i < NFX; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = a[i][j];
            for (int k = 0; k < j; ++k) s -= l[i][k] * l[j][k];
            if (i == j) {
                if (s <= 1e-12) throw std::runtime_error("correlation matrix not PD");
                l[i][i] = std::sqrt(s);
            } else
                l[i][j] = s / l[j][j];
        }
    return l;
}

inline bool is_pd(const Vec3& rho) {
    double a = rho[0], b = rho[1], c = rho[2];
    return 1.0 - a * a - b * b - c * c + 2.0 * a * b * c > 1e-6 && std::abs(a) < 1 && std::abs(b) < 1 && std::abs(c) < 1;
}

// Tiny "key = value" config reader (lines starting with # are comments).
inline std::map<std::string, std::string> read_cfg(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open config " + path);
    std::map<std::string, std::string> m;
    std::string line;
    while (std::getline(f, line)) {
        auto h = line.find('#');
        if (h != std::string::npos) line = line.substr(0, h);
        auto e = line.find('=');
        if (e == std::string::npos) continue;
        auto trim = [](std::string s) {
            s.erase(0, s.find_first_not_of(" \t"));
            s.erase(s.find_last_not_of(" \t\r") + 1);
            return s;
        };
        m[trim(line.substr(0, e))] = trim(line.substr(e + 1));
    }
    return m;
}

inline Vec3 parse3(const std::string& s) {
    std::stringstream ss(s);
    Vec3 v{};
    for (int i = 0; i < NFX; ++i) ss >> v[i];
    return v;
}

inline Market load_market(const std::string& path) {
    auto m = read_cfg(path);
    Market mk;
    if (m.count("spot")) mk.spot = parse3(m["spot"]);
    if (m.count("spot_shock")) mk.spot_shock = parse3(m["spot_shock"]);
    if (m.count("vol")) mk.vol = parse3(m["vol"]);
    if (m.count("rd")) mk.rd = std::stod(m["rd"]);
    if (m.count("rf")) mk.rf = parse3(m["rf"]);
    if (m.count("rho")) mk.rho = parse3(m["rho"]);
    if (m.count("nu")) mk.nu = std::stod(m["nu"]);
    if (m.count("spread_bp")) mk.spread_bp = std::stod(m["spread_bp"]);
    if (m.count("recovery")) mk.recovery = std::stod(m["recovery"]);
    return mk;
}

}  // namespace xva
