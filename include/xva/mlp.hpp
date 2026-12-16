// mlp.hpp - a small fully-connected network written from scratch in C++:
// training (mini-batch Adam, OpenMP-parallel gradients) and fast batched inference.
//
// The network is a "pricing proxy": it learns the map
//   (log performances, time to maturity, vols, correlations, 1/nu) -> basket price
// from noisy Monte Carlo labels. Because the loss is a mean squared error, the
// network converges to the conditional expectation, i.e. it averages the MC noise
// away (the same principle as Longstaff-Schwartz regressions).
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace xva {

inline double silu(double x) { return x / (1.0 + std::exp(-x)); }
inline double silu_grad(double x) { double s = 1.0 / (1.0 + std::exp(-x)); return s * (1.0 + x * (1.0 - s)); }

struct Layer {
    int nin, nout;
    std::vector<double> W, b;  // W row-major [nout][nin]
};

class MLP {
public:
    MLP() = default;
    MLP(const std::vector<int>& sizes, unsigned seed = 42) {
        std::mt19937_64 rng(seed);
        for (size_t l = 0; l + 1 < sizes.size(); ++l) {
            Layer L{sizes[l], sizes[l + 1], std::vector<double>(sizes[l] * sizes[l + 1]), std::vector<double>(sizes[l + 1], 0.0)};
            std::normal_distribution<double> nd(0.0, std::sqrt(2.0 / sizes[l]));  // He init
            for (auto& w : L.W) w = nd(rng);
            layers.push_back(L);
        }
        in_mean.assign(sizes.front(), 0.0);
        in_std.assign(sizes.front(), 1.0);
    }

    std::vector<Layer> layers;
    std::vector<double> in_mean, in_std;  // input standardisation
    double out_mean = 0, out_std = 1;     // output standardisation

    int n_in() const { return layers.front().nin; }
    size_t n_params() const { size_t n = 0; for (auto& L : layers) n += L.W.size() + L.b.size(); return n; }

    // ---------- inference (double, single sample) ----------
    double predict(const double* x) const {
        thread_local std::vector<double> a, nxt;
        a.assign(x, x + n_in());
        for (int i = 0; i < n_in(); ++i) a[i] = (a[i] - in_mean[i]) / in_std[i];
        for (size_t l = 0; l < layers.size(); ++l) {
            const Layer& L = layers[l];
            nxt.assign(L.nout, 0.0);
            for (int o = 0; o < L.nout; ++o) {
                double s = L.b[o];
                const double* w = &L.W[o * L.nin];
                for (int i = 0; i < L.nin; ++i) s += w[i] * a[i];
                nxt[o] = (l + 1 < layers.size()) ? silu(s) : s;
            }
            a.swap(nxt);
        }
        return a[0] * out_std + out_mean;
    }

    // ---------- training ----------
    struct TrainLog { std::vector<double> train_rmse, val_rmse; };

    TrainLog fit(const std::vector<double>& X, const std::vector<double>& y, const std::vector<double>& Xv,
                 const std::vector<double>& yv, int epochs, int batch, double lr0, double lr_min, unsigned seed = 7,
                 bool verbose = true) {
        const int d = n_in();
        const size_t n = y.size();
        // standardisation from training data
        for (int j = 0; j < d; ++j) {
            double m = 0, v = 0;
            for (size_t i = 0; i < n; ++i) m += X[i * d + j];
            m /= n;
            for (size_t i = 0; i < n; ++i) v += (X[i * d + j] - m) * (X[i * d + j] - m);
            in_mean[j] = m;
            in_std[j] = std::sqrt(v / n) + 1e-12;
        }
        out_mean = std::accumulate(y.begin(), y.end(), 0.0) / n;
        double v = 0;
        for (double t : y) v += (t - out_mean) * (t - out_mean);
        out_std = std::sqrt(v / n);

        // flattened parameter / Adam state
        const size_t P = n_params();
        std::vector<double> m1(P, 0.0), m2(P, 0.0);
        const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
        std::vector<size_t> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::mt19937_64 rng(seed);
        TrainLog log;
        long step = 0;
        const long total_steps = (long)epochs * ((n + batch - 1) / batch);
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_max_threads();
#endif
        std::vector<std::vector<double>> gthr(nthreads, std::vector<double>(P));

        for (int ep = 0; ep < epochs; ++ep) {
            std::shuffle(idx.begin(), idx.end(), rng);
            double sse = 0;
            for (size_t start = 0; start < n; start += batch) {
                const size_t end = std::min(n, start + (size_t)batch);
                for (auto& g : gthr) std::fill(g.begin(), g.end(), 0.0);
                double batch_sse = 0;
#pragma omp parallel reduction(+ : batch_sse)
                {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    std::vector<double>& g = gthr[tid];
                    std::vector<std::vector<double>> pre(layers.size()), act(layers.size() + 1);
                    std::vector<double> delta, prev_delta;
#pragma omp for schedule(static)
                    for (long k = (long)start; k < (long)end; ++k) {
                        const size_t i = idx[k];
                        // forward
                        act[0].resize(d);
                        for (int j = 0; j < d; ++j) act[0][j] = (X[i * d + j] - in_mean[j]) / in_std[j];
                        for (size_t l = 0; l < layers.size(); ++l) {
                            const Layer& L = layers[l];
                            pre[l].resize(L.nout);
                            act[l + 1].resize(L.nout);
                            for (int o = 0; o < L.nout; ++o) {
                                double s = L.b[o];
                                const double* w = &L.W[o * L.nin];
                                for (int q = 0; q < L.nin; ++q) s += w[q] * act[l][q];
                                pre[l][o] = s;
                                act[l + 1][o] = (l + 1 < layers.size()) ? silu(s) : s;
                            }
                        }
                        const double target = (y[i] - out_mean) / out_std;
                        const double err = act.back()[0] - target;
                        batch_sse += err * err;
                        // backward
                        delta.assign(1, 2.0 * err);
                        size_t off = P;
                        for (int l = (int)layers.size() - 1; l >= 0; --l) {
                            const Layer& L = layers[l];
                            off -= L.W.size() + L.b.size();
                            double* gW = &g[off];
                            double* gb = gW + L.W.size();
                            prev_delta.assign(L.nin, 0.0);
                            for (int o = 0; o < L.nout; ++o) {
                                const double dl = delta[o];
                                gb[o] += dl;
                                const double* w = &L.W[o * L.nin];
                                double* gw = gW + o * L.nin;
                                for (int q = 0; q < L.nin; ++q) {
                                    gw[q] += dl * act[l][q];
                                    prev_delta[q] += dl * w[q];
                                }
                            }
                            if (l > 0)
                                for (int q = 0; q < L.nin; ++q) prev_delta[q] *= silu_grad(pre[l - 1][q]);
                            delta.swap(prev_delta);
                        }
                    }
                }
                sse += batch_sse;
                // reduce gradients and Adam update with cosine learning-rate decay
                const double bs = double(end - start);
                const double lr = lr_min + 0.5 * (lr0 - lr_min) * (1 + std::cos(M_PI * double(step) / total_steps));
                ++step;
                const double c1 = 1.0 - std::pow(b1, (double)step), c2 = 1.0 - std::pow(b2, (double)step);
                size_t off = 0;
                for (auto& L : layers) {
                    auto upd = [&](std::vector<double>& par) {
                        for (size_t p = 0; p < par.size(); ++p, ++off) {
                            double gr = 0;
                            for (int t = 0; t < nthreads; ++t) gr += gthr[t][off];
                            gr /= bs;
                            m1[off] = b1 * m1[off] + (1 - b1) * gr;
                            m2[off] = b2 * m2[off] + (1 - b2) * gr * gr;
                            par[p] -= lr * (m1[off] / c1) / (std::sqrt(m2[off] / c2) + eps);
                        }
                    };
                    upd(L.W);
                    upd(L.b);
                }
            }
            double tr = std::sqrt(sse / n) * out_std;
            double va = rmse(Xv, yv);
            log.train_rmse.push_back(tr);
            log.val_rmse.push_back(va);
            if (verbose && (ep % 5 == 0 || ep == epochs - 1))
                std::printf("  epoch %3d  train RMSE %.3e  val RMSE %.3e\n", ep, tr, va);
        }
        return log;
    }

    double rmse(const std::vector<double>& X, const std::vector<double>& y) const {
        const int d = n_in();
        double s = 0;
#pragma omp parallel for reduction(+ : s)
        for (long i = 0; i < (long)y.size(); ++i) {
            double e = predict(&X[i * d]) - y[i];
            s += e * e;
        }
        return std::sqrt(s / y.size());
    }

    // ---------- (de)serialisation ----------
    void save(const std::string& path) const {
        std::ofstream f(path);
        f.precision(17);
        f << layers.size() << "\n";
        for (auto& L : layers) {
            f << L.nin << " " << L.nout << "\n";
            for (double w : L.W) f << w << " ";
            f << "\n";
            for (double w : L.b) f << w << " ";
            f << "\n";
        }
        for (double m : in_mean) f << m << " ";
        f << "\n";
        for (double s : in_std) f << s << " ";
        f << "\n" << out_mean << " " << out_std << "\n";
    }
    static MLP load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open model " + path);
        MLP m;
        size_t nl;
        f >> nl;
        for (size_t l = 0; l < nl; ++l) {
            Layer L;
            f >> L.nin >> L.nout;
            L.W.resize(L.nin * L.nout);
            L.b.resize(L.nout);
            for (auto& w : L.W) f >> w;
            for (auto& w : L.b) f >> w;
            m.layers.push_back(L);
        }
        m.in_mean.resize(m.n_in());
        m.in_std.resize(m.n_in());
        for (auto& v : m.in_mean) f >> v;
        for (auto& v : m.in_std) f >> v;
        f >> m.out_mean >> m.out_std;
        return m;
    }
};

// Float32, batch-oriented inference engine built from a trained MLP.
// Standardisation is folded into the first layer, data is laid out so that the
// inner loop runs over the batch (contiguous, auto-vectorised by the compiler).
class FastMLP {
public:
    explicit FastMLP(const MLP& m) {
        for (size_t l = 0; l < m.layers.size(); ++l) {
            const Layer& L = m.layers[l];
            FL f{L.nin, L.nout, std::vector<float>(L.W.size()), std::vector<float>(L.nout)};
            for (int o = 0; o < L.nout; ++o) {
                double bb = L.b[o];
                for (int i = 0; i < L.nin; ++i) {
                    double w = L.W[o * L.nin + i];
                    if (l == 0) { bb -= w * m.in_mean[i] / m.in_std[i]; w /= m.in_std[i]; }
                    f.W[o * L.nin + i] = (float)w;
                }
                f.b[o] = (float)bb;
            }
            layers_.push_back(std::move(f));
        }
        out_mean_ = m.out_mean;
        out_std_ = m.out_std;
    }
    // X: [n_in][B] column layout (feature-major), out: B prices
    void predict_batch(const float* X, int B, double* out) const {
        thread_local std::vector<float> a, nxt;
        int nin = layers_.front().nin;
        a.assign(X, X + (size_t)nin * B);
        for (size_t l = 0; l < layers_.size(); ++l) {
            const FL& L = layers_[l];
            nxt.assign((size_t)L.nout * B, 0.f);
            const bool hidden = l + 1 < layers_.size();
            for (int o = 0; o < L.nout; ++o) {
                float* dst = &nxt[(size_t)o * B];
                const float bo = L.b[o];
                for (int k = 0; k < B; ++k) dst[k] = bo;
                for (int i = 0; i < L.nin; ++i) {
                    const float w = L.W[o * L.nin + i];
                    const float* src = &a[(size_t)i * B];
#pragma omp simd
                    for (int k = 0; k < B; ++k) dst[k] += w * src[k];
                }
                if (hidden)
#pragma omp simd
                    for (int k = 0; k < B; ++k) dst[k] = dst[k] / (1.f + std::exp(-dst[k]));
            }
            a.swap(nxt);
        }
        for (int k = 0; k < B; ++k) out[k] = std::fmax(a[k] * out_std_ + out_mean_, 0.0);
    }
private:
    struct FL { int nin, nout; std::vector<float> W, b; };
    std::vector<FL> layers_;
    double out_mean_, out_std_;
};

}  // namespace xva
