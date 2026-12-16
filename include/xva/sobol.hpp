// sobol.hpp - Sobol' low-discrepancy points (up to 16 dimensions) with a random
// digital shift (XOR), i.e. randomised QMC: each randomised point set gives an
// unbiased estimator, and independent shifts give an error estimate.
// Direction numbers: Joe & Kuo (2008), file new-joe-kuo-6.21201, dimensions 2..16.
#pragma once
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace xva {

class Sobol {
public:
    static constexpr int MAXDIM = 16, BITS = 32;
    explicit Sobol(int dim) : d_(dim), V_(dim, std::vector<uint32_t>(BITS)) {
        if (dim < 1 || dim > MAXDIM) throw std::runtime_error("Sobol: dimension out of range");
        // {s, a, m_1..m_s} for dimensions 2..16
        static const std::vector<std::vector<uint32_t>> JK = {
            {1, 0, 1},          {2, 1, 1, 3},        {3, 1, 1, 3, 1},       {3, 2, 1, 1, 1},
            {4, 1, 1, 1, 3, 3}, {4, 4, 1, 3, 5, 13}, {5, 2, 1, 1, 5, 5, 17}, {5, 4, 1, 1, 5, 5, 5},
            {5, 7, 1, 1, 7, 11, 19}, {5, 11, 1, 1, 5, 1, 1}, {5, 13, 1, 1, 1, 3, 11}, {5, 14, 1, 3, 5, 5, 31},
            {6, 1, 1, 3, 3, 9, 7, 49}, {6, 13, 1, 1, 1, 15, 21, 21}, {6, 16, 1, 3, 1, 13, 27, 49}};
        for (int i = 0; i < BITS; ++i) V_[0][i] = 1u << (BITS - 1 - i);
        for (int j = 1; j < d_; ++j) {
            const auto& e = JK[j - 1];
            const uint32_t s = e[0], a = e[1];
            for (uint32_t i = 0; i < s && i < (uint32_t)BITS; ++i) V_[j][i] = e[2 + i] << (BITS - 1 - i);
            for (int i = s; i < BITS; ++i) {
                uint32_t v = V_[j][i - s] ^ (V_[j][i - s] >> s);
                for (uint32_t k = 1; k < s; ++k)
                    if ((a >> (s - 1 - k)) & 1u) v ^= V_[j][i - k];
                V_[j][i] = v;
            }
        }
    }
    // First n points (Gray-code order), as 32-bit integers, row-major [n][dim].
    std::vector<uint32_t> points(size_t n) const {
        std::vector<uint32_t> X(n * d_);
        std::vector<uint32_t> x(d_, 0u);
        for (size_t i = 0; i < n; ++i) {
            for (int j = 0; j < d_; ++j) X[i * d_ + j] = x[j];
            int c = 0;
            size_t v = i;
            while (v & 1u) { v >>= 1; ++c; }
            for (int j = 0; j < d_; ++j) x[j] ^= V_[j][c];
        }
        return X;
    }
    int dim() const { return d_; }
private:
    int d_;
    std::vector<std::vector<uint32_t>> V_;
};

// Uniforms in (0,1) after a random digital shift.
inline std::vector<double> rqmc_uniforms(const Sobol& s, size_t n, std::mt19937_64& rng) {
    auto P = s.points(n);
    std::vector<uint32_t> shift(s.dim());
    for (auto& x : shift) x = (uint32_t)(rng() >> 32);
    std::vector<double> U(P.size());
    for (size_t i = 0; i < P.size(); ++i) U[i] = ((double)(P[i] ^ shift[i % s.dim()]) + 0.5) / 4294967296.0;
    return U;
}

}  // namespace xva
