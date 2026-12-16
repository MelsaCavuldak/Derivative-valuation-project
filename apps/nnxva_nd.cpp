// nnxva_nd - dimension study (n = 3, 5, 10 currencies), fixed calibrated parameters.
//
//   nnxva_nd train    <n> <out> <n_train> <epochs> <tag>   MLP proxy (inputs: n log-performances + tau)
//   nnxva_nd refcheck <n> <out>                            convergence of the reference pricer
//   nnxva_nd exposure <n> <out> <seed> [n_outer]            all methods on the same outer states
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "xva/nd.hpp"

using namespace xva;
using namespace xva::nd;

static const std::string HIST = "config/hist_market10.txt";
static const int REF_N = 262144;  // reference: RQMC (Sobol', digital shift) + geometric control variate, 2^18 points

static double unit_basket_mc_fresh(const MarketN& mk, const std::vector<double>& L, const double* logx, double tau, int N,
                                   std::mt19937_64& rng) {
    const int n = mk.n;
    const double w = 1.0 / n, sq = std::sqrt(tau);
    std::vector<double> a(n), b(n), g(n);
    for (int i = 0; i < n; ++i) { a[i] = w * std::exp(logx[i] + (mk.rd - mk.rf[i] - 0.5 * mk.vol[i] * mk.vol[i]) * tau); b[i] = mk.vol[i] * sq; }
    std::normal_distribution<double> nd(0, 1);
    double acc = 0;
    for (int p = 0; p < N / 2; ++p) {
        for (int i = 0; i < n; ++i) g[i] = nd(rng);
        double bp = 0, bm = 0;
        for (int i = 0; i < n; ++i) {
            double z = 0;
            for (int k = 0; k <= i; ++k) z += L[i * n + k] * g[k];
            bp += a[i] * std::exp(b[i] * z);
            bm += a[i] * std::exp(-b[i] * z);
        }
        acc += 0.5 * (std::fmax(bp - 1.0, 0.0) + std::fmax(bm - 1.0, 0.0));
    }
    return std::exp(-mk.rd * tau) * acc / (N / 2);
}

// accurate price of one state with its own tables (used for labels of validation / checks)
static double price_one(const MarketN& mk, const std::vector<double>& L, const PointSet& P, const double* logx, double tau) {
    if (tau <= 1e-10) {
        double s = 0;
        for (int i = 0; i < mk.n; ++i) s += std::exp(logx[i]) / mk.n;
        return std::fmax(s - 1.0, 0.0);
    }
    auto T = tables_for(mk, L, P, tau);
    std::vector<double> lx(logx, logx + mk.n);
    return price_state(mk, P, T, logx, tau, 1.0, geo_call(mk, lx, tau, 1.0));
}

// training/validation states: drawn from the model itself, spread widened by 1.5
static void sample_states(const MarketN& mk, const std::vector<double>& L, int count, unsigned long seed, std::vector<double>& X) {
    const int n = mk.n;
    X.assign((size_t)count * (n + 1), 0.0);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> nd(0, 1);
    std::vector<double> g(n);
    for (int s = 0; s < count; ++s) {
        const double tau = std::max(1e-3, 2.0 * U(rng)), el = 2.0 - tau;
        for (int i = 0; i < n; ++i) g[i] = nd(rng);
        for (int i = 0; i < n; ++i) {
            double z = 0;
            for (int k = 0; k <= i; ++k) z += L[i * n + k] * g[k];
            X[(size_t)s * (n + 1) + i] = (mk.rd - mk.rf[i] - 0.5 * mk.vol[i] * mk.vol[i]) * el + 1.5 * mk.vol[i] * std::sqrt(el) * z +
                                         0.01 * (2 * U(rng) - 1);
        }
        X[(size_t)s * (n + 1) + n] = tau;
    }
}

int cmd_train(int argc, char** argv) {
    const int n = std::atoi(argv[2]);
    const std::string out = argv[3];
    const int n_train = std::atoi(argv[4]), epochs = std::atoi(argv[5]);
    const std::string tag = argv[6];
    MarketN mk = make_market(n, HIST);
    auto L = cholesky_n(mk.corr, n);
    std::vector<double> X, y(n_train), Xv, yv;
    Timer t1;
    sample_states(mk, L, n_train, 101, X);
#pragma omp parallel for schedule(dynamic, 256)
    for (int s = 0; s < n_train; ++s) {
        std::mt19937_64 rng(7777ULL * s + 13);
        y[s] = unit_basket_mc_fresh(mk, L, &X[(size_t)s * (n + 1)], X[(size_t)s * (n + 1) + n], 4000, rng);
    }
    const double t_gen = t1.sec();
    // validation: accurate labels
    const int nv = 3000;
    sample_states(mk, L, nv, 202, Xv);
    yv.resize(nv);
    auto Pref = make_points(Kind::RQMC_CV, n, 65536, 4242);
#pragma omp parallel for schedule(dynamic, 16)
    for (int s = 0; s < nv; ++s) yv[s] = price_one(mk, L, Pref, &Xv[(size_t)s * (n + 1)], Xv[(size_t)s * (n + 1) + n]);
    MLP net({n + 1, 64, 64, 64, 1}, 2024);
    Timer t2;
    auto log = net.fit(X, y, Xv, yv, epochs, 256, 2e-3, 1e-5, 7, false);
    const double t_fit = t2.sec();
    net.save(out + "/nd" + std::to_string(n) + "_net_" + tag + ".txt");
    std::ofstream mf(out + "/nd" + std::to_string(n) + "_train_" + tag + ".csv");
    mf << "n,tag,n_train,epochs,t_gen_s,t_fit_s,val_rmse\n" << n << "," << tag << "," << n_train << "," << epochs << "," << t_gen << ","
       << t_fit << "," << log.val_rmse.back() << "\n";
    std::printf("[n=%d %s] labels %.1fs, fit %.1fs, val RMSE %.2e\n", n, tag.c_str(), t_gen, t_fit, log.val_rmse.back());
    return 0;
}

// Reference convergence: conditional RQMC 2^12..2^18 (4 independent shifts) and RQMC+CV 2^18
int cmd_refcheck(int, char** argv) {
    const int n = std::atoi(argv[2]);
    const std::string out = argv[3];
    MarketN mk = make_market(n, HIST);
    auto L = cholesky_n(mk.corr, n);
    std::vector<double> X;
    const int ns = 200;
    sample_states(mk, L, ns, 303, X);
    std::ofstream f(out + "/nd" + std::to_string(n) + "_refcheck.csv");
    f << "method,N,shift,state,price\n";
    f.precision(12);
    for (auto [kind, name] : {std::pair{Kind::RQMC_COND, "rqmc_cond"}, std::pair{Kind::RQMC_CV, "rqmc_cv"}})
        for (int N : {4096, 16384, 65536, 262144}) {
                for (int sh = 0; sh < 4; ++sh) {
                auto P = make_points(kind, n, N, 9000 + sh);
                std::vector<double> pr(ns);
#pragma omp parallel for schedule(dynamic, 4)
                for (int s = 0; s < ns; ++s) pr[s] = price_one(mk, L, P, &X[(size_t)s * (n + 1)], X[(size_t)s * (n + 1) + n]);
                for (int s = 0; s < ns; ++s) f << name << "," << N << "," << sh << "," << s << "," << pr[s] << "\n";
            }
        }
    if (n == 3) {
        GaussHermite gh(64);
        BasketOption b; b.w = {1.0 / 3, 1.0 / 3, 1.0 / 3}; b.K = 1.0; b.T = 2.0;
        for (int s = 0; s < ns; ++s) {
            BasketState st;
            for (int i = 0; i < 3; ++i) st.logx[i] = X[(size_t)s * 4 + i];
            st.tau = X[(size_t)s * 4 + 3];
            st.vol = {mk.vol[0], mk.vol[1], mk.vol[2]};
            st.rho = {mk.corr[1], mk.corr[2], mk.corr[5]};
            f << "quad64,4096,0," << s << "," << basket_price_quad(st, b, mk.rd, {mk.rf[0], mk.rf[1], mk.rf[2]}, gh) << "\n";
        }
    }
    std::printf("[n=%d] refcheck written (%s market)\n", n, mk.source.c_str());
    return 0;
}

int cmd_exposure(int argc, char** argv) {
    const int n = std::atoi(argv[2]);
    const std::string out = argv[3];
    const unsigned long seed = std::strtoul(argv[4], nullptr, 10);
    const int P = argc > 5 ? std::atoi(argv[5]) : 2000;
    MarketN mk = make_market(n, HIST);
    auto L = cholesky_n(mk.corr, n);
    PortfolioN pf{n};
    TimeGrid g(2.0, 24);  // monthly
    const int nd = (int)g.t.size();
    const size_t NS = (size_t)P * nd;
    // outer scenarios (log performances)
    std::vector<double> LX(NS * n, 0.0);
    {
        std::mt19937_64 rng(seed * 100003ULL);
        std::normal_distribution<double> N01(0, 1);
        std::vector<double> gg(n);
        for (int p = 0; p < P; ++p)
            for (int k = 1; k < nd; ++k) {
                const double dt = g.t[k] - g.t[k - 1];
                for (int i = 0; i < n; ++i) gg[i] = N01(rng);
                for (int i = 0; i < n; ++i) {
                    double z = 0;
                    for (int q = 0; q <= i; ++q) z += L[i * n + q] * gg[q];
                    LX[((size_t)p * nd + k) * n + i] = LX[((size_t)p * nd + k - 1) * n + i] +
                                                       (mk.rd - mk.rf[i] - 0.5 * mk.vol[i] * mk.vol[i]) * dt + mk.vol[i] * std::sqrt(dt) * z;
                }
            }
    }
    // vanillas: short calls on each performance
    std::vector<double> Vvan(NS, 0.0);
    const double cn = pf.call_notional_total / n;
    for (size_t q = 0; q < NS; ++q) {
        const int k = q % nd;
        const double tau = pf.call_T - g.t[k];
        if (tau <= 1e-12) continue;
        double v = 0;
        for (int i = 0; i < n; ++i) v -= cn * garman_kohlhagen(std::exp(LX[q * n + i]), pf.call_K, tau, mk.vol[i], mk.rd, mk.rf[i], true);
        Vvan[q] = v;
    }
    Market cm;  // credit/discount for compute_metrics
    cm.rd = mk.rd; cm.spread_bp = mk.spread_bp; cm.recovery = mk.recovery;

    struct Res { std::string name; double param, time_s; std::vector<double> V; };
    std::vector<Res> res;
    auto run_points = [&](const std::string& name, Kind kind, int param) {
        Timer t;
        auto Ps = make_points(kind, n, param, seed * 31 + param);
        std::vector<double> V(NS, 0.0);
        for (int k = 0; k < nd - 1; ++k) {
            const double tau = pf.T - g.t[k];
            auto T = tables_for(mk, L, Ps, tau);
#pragma omp parallel for schedule(static)
            for (int p = 0; p < P; ++p) {
                const size_t q = (size_t)p * nd + k;
                const double* lx = &LX[q * n];
                double geo = 0;
                if (kind == Kind::RQMC_CV) { std::vector<double> v(lx, lx + n); geo = geo_call(mk, v, tau, 1.0); }
                V[q] = pf.basket_notional * price_state(mk, Ps, T, lx, tau, 1.0, geo);
            }
        }
        res.push_back({name, (double)param, t.sec(), std::move(V)});
        std::printf("[n=%d s=%lu] %-10s %7d : %8.3fs\n", n, seed, name.c_str(), param, res.back().time_s);
    };
    run_points("reference", Kind::RQMC_CV, REF_N);
    for (int N : {256, 1024, 4096, 16384}) run_points("mc", Kind::MC, N);
    for (int N : {64, 128, 256, 512, 1024, 2048, 4096}) run_points("rqmc_cv", Kind::RQMC_CV, N);
    for (int N : {16, 64, 256, 1024}) run_points("rqmc_cond", Kind::RQMC_COND, N);
    std::vector<int> qm = n == 3 ? std::vector<int>{4, 6, 8, 12} : n == 5 ? std::vector<int>{3, 4, 6} : std::vector<int>{2, 3};
    for (int m : qm) run_points("quad_cond", Kind::QUAD_COND, m);
    for (std::string tag : {"100k", "300k", "1m"}) {
        std::ifstream probe(out + "/nd" + std::to_string(n) + "_net_" + tag + ".txt");
        if (!probe) continue;
        MLP net = MLP::load(out + "/nd" + std::to_string(n) + "_net_" + tag + ".txt");
        FastMLP fast(net);
        Timer t;
        std::vector<double> V(NS, 0.0);
        const int B = 1024;
        // batched inference over all (path, date) states alive
#pragma omp parallel
        {
            std::vector<float> Xb((size_t)(n + 1) * B);
            std::vector<double> o(B);
            std::vector<size_t> ids(B);
#pragma omp for schedule(static)
            for (long st = 0; st < (long)NS; st += B) {
                int nb = 0;
                for (size_t q = st; q < std::min(NS, (size_t)st + B); ++q) {
                    const int k = q % nd;
                    if (k == nd - 1) continue;
                    ids[nb] = q;
                    ++nb;
                }
                for (int b = 0; b < nb; ++b) {
                    const size_t q = ids[b];
                    for (int i = 0; i < n; ++i) Xb[(size_t)i * nb + b] = (float)LX[q * n + i];
                    Xb[(size_t)n * nb + b] = (float)(pf.T - g.t[q % nd]);
                }
                fast.predict_batch(Xb.data(), nb, o.data());
                for (int b = 0; b < nb; ++b) V[ids[b]] = pf.basket_notional * o[b];
            }
        }
        res.push_back({"nn_" + tag, 0.0, t.sec(), std::move(V)});
        std::printf("[n=%d s=%lu] %-10s %7s : %8.3fs\n", n, seed, ("nn_" + tag).c_str(), "", res.back().time_s);
    }
    // metrics + paired bootstrap over outer paths
    auto total = [&](const std::vector<double>& Vb) { std::vector<double> V(NS); for (size_t q = 0; q < NS; ++q) V[q] = Vvan[q] + Vb[q]; return V; };
    const auto Vref = total(res[0].V);
    const auto mref = compute_metrics(Vref, g, P, cm);
    const int NB = 200;
    std::vector<std::vector<int>> boot(NB, std::vector<int>(P));
    { std::mt19937_64 br(seed + 777); std::uniform_int_distribution<int> U(0, P - 1); for (auto& v : boot) for (auto& x : v) x = U(br); }
    auto resample = [&](const std::vector<double>& V, const std::vector<int>& idx) {
        std::vector<double> R(NS);
        for (int p = 0; p < P; ++p) std::copy_n(&V[(size_t)idx[p] * nd], nd, &R[(size_t)p * nd]);
        return R;
    };
    std::vector<ExposureMetrics> mrb(NB);
    for (int b = 0; b < NB; ++b) mrb[b] = compute_metrics(resample(Vref, boot[b]), g, P, cm);
    std::ofstream f(out + "/nd" + std::to_string(n) + "_methods_s" + std::to_string(seed) + ".csv");
    f << "n,seed,method,param,time_s,EEPE,maxPFE,CVA,err_EEPE,err_maxPFE,err_CVA,se_err_EEPE,se_err_maxPFE,se_err_CVA,rmse_basket_usd,sup_err\n";
    for (auto& r : res) {
        const auto V = total(r.V);
        const auto m = compute_metrics(V, g, P, cm);
        double s[3] = {0, 0, 0}, q2[3] = {0, 0, 0};
        for (int b = 0; b < NB; ++b) {
            auto mb = compute_metrics(resample(V, boot[b]), g, P, cm);
            double d[3] = {mb.EEPE - mrb[b].EEPE, mb.maxPFE - mrb[b].maxPFE, mb.CVA - mrb[b].CVA};
            for (int j = 0; j < 3; ++j) { s[j] += d[j]; q2[j] += d[j] * d[j]; }
        }
        double se[3];
        for (int j = 0; j < 3; ++j) se[j] = std::sqrt(std::max(q2[j] / NB - (s[j] / NB) * (s[j] / NB), 0.0));
        double sse = 0, sup = 0; size_t cnt = 0;
        for (size_t q = 0; q < NS; ++q) {
            if ((int)(q % nd) == nd - 1) continue;
            double e = r.V[q] - res[0].V[q];
            sse += e * e; sup = std::max(sup, std::fabs(e)); ++cnt;
        }
        f << n << "," << seed << "," << r.name << "," << r.param << "," << r.time_s << "," << m.EEPE << "," << m.maxPFE << "," << m.CVA << ","
          << m.EEPE - mref.EEPE << "," << m.maxPFE - mref.maxPFE << "," << m.CVA - mref.CVA << "," << se[0] << "," << se[1] << ","
          << se[2] << "," << std::sqrt(sse / cnt) << "," << sup << "\n";
    }
    std::printf("[n=%d s=%lu] reference CVA %.1f, EEPE %.0f, peak PFE %.0f (%s market)\n", n, seed, mref.CVA, mref.EEPE, mref.maxPFE,
                mk.source.c_str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: nnxva_nd train|refcheck|exposure <n> ...\n"; return 1; }
    std::string c = argv[1];
    try {
        if (c == "train") return cmd_train(argc, argv);
        if (c == "refcheck") return cmd_refcheck(argc, argv);
        if (c == "exposure") return cmd_exposure(argc, argv);
    } catch (const std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 2; }
    return 1;
}
