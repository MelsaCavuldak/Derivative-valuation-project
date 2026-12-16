// nnxva - command-line driver of the study.
//
//   nnxva train    <out_dir> <calm|wide> [n_train] [n_inner] [epochs]
//        generate noisy Monte Carlo labels on a parameter domain and train the MLP
//   nnxva bench    <out_dir> <calm|wide>
//        single-thread cost and accuracy per price of every basket pricer (+ NN deltas)
//   nnxva exposure <cfg> <out_dir> <tag> <seed> [n_outer]
//        same outer scenarios for every method: EE, PFE95, EEPE, CVA, time, errors,
//        paired bootstrap over outer paths, hybrid NN with fall-back
//   nnxva copula   <out_dir>
//        V2 extension: Gaussian vs Student-t copula basket prices at equal Kendall tau
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "xva/exposure.hpp"

using namespace xva;

// ---------------------------------------------------------------------------
// Training domains. "calm" only covers normal-market parameters; "wide" also covers
// stressed ones. The stress test of the calm network is therefore out-of-domain.
struct Domain {
    double vol_lo, vol_hi, rho_lo, rho_hi;
};
static Domain domain_of(const std::string& name) {
    if (name == "calm") return {0.03, 0.15, 0.0, 0.8};
    if (name == "wide") return {0.03, 0.30, -0.1, 0.9};
    throw std::runtime_error("unknown domain " + name);
}

static BasketState sample_state(std::mt19937_64& rng, const BasketOption& b, const Domain& d) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    BasketState s;
    s.tau = std::max(1e-3, b.T * U(rng));
    const double elapsed = b.T - s.tau;
    for (int i = 0; i < NFX; ++i) s.vol[i] = d.vol_lo + (d.vol_hi - d.vol_lo) * U(rng);
    do {
        for (int i = 0; i < NFX; ++i) s.rho[i] = d.rho_lo + (d.rho_hi - d.rho_lo) * U(rng);
    } while (!is_pd(s.rho));
    // spot moves up to +-3.5 standard deviations of the elapsed period (+ a small floor)
    for (int i = 0; i < NFX; ++i) s.logx[i] = (s.vol[i] * std::sqrt(elapsed) + 0.02) * (-3.5 + 7.0 * U(rng));
    s.inv_nu = 0.0;  // Gaussian copula (V1)
    return s;
}

static BasketState state_from_features(const double* f) {
    BasketState s;
    s.logx = {f[0], f[1], f[2]}; s.tau = f[3]; s.vol = {f[4], f[5], f[6]}; s.rho = {f[7], f[8], f[9]}; s.inv_nu = f[10];
    return s;
}

static std::vector<std::vector<double>> read_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(f, line);
    std::vector<std::vector<double>> rows;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string c;
        std::vector<double> r;
        while (std::getline(ss, c, ',')) r.push_back(std::stod(c));
        rows.push_back(r);
    }
    return rows;
}

// ---------------------------------------------------------------------------
int cmd_train(int argc, char** argv) {
    std::string out = argv[2], dom = argv[3];
    int n_train = argc > 4 ? std::atoi(argv[4]) : 500000;
    int n_inner = argc > 5 ? std::atoi(argv[5]) : 4000;
    int epochs = argc > 6 ? std::atoi(argv[6]) : 80;
    // optional training seed (data + initialisation); seed 1 is the network used in the main study
    const unsigned tseed = argc > 7 ? (unsigned)std::atoi(argv[7]) : 1u;
    const std::string tag = tseed == 1 ? dom : dom + "_seed" + std::to_string(tseed);
    const Domain D = domain_of(dom);
    Market mk;  // rates
    BasketOption b = default_portfolio().basket;

    auto gen = [&](int n, unsigned long seed, bool exact, std::vector<double>& X, std::vector<double>& y) {
        X.assign((size_t)n * NN_IN, 0.0);
        y.assign(n, 0.0);
        GaussHermite gh(48);
#pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < n; ++i) {
            std::mt19937_64 rng(seed * 2654435761ULL + i);
            BasketState s = sample_state(rng, b, D);
            if (exact) y[i] = basket_price_quad(s, b, mk.rd, mk.rf, gh);
            else {
                CopulaSampler cop(s.rho, nullptr);
                y[i] = basket_price_mc(s, b, mk.rd, mk.rf, n_inner, rng, cop);
            }
            nn_features(s, &X[(size_t)i * NN_IN]);
        }
    };
    std::vector<double> X, y, Xv, yv;
    Timer t1;
    gen(n_train, tseed == 1 ? 1 : 1000 + tseed, false, X, y);  // noisy labels: plain MC, model-agnostic
    const double t_gen = t1.sec();
    gen(5000, 2, true, Xv, yv);   // accurate validation labels (quadrature, 48x48 nodes)
    std::printf("[%s] training set %d states x %d MC paths in %.1fs\n", dom.c_str(), n_train, n_inner, t_gen);

    MLP net({NN_IN, 64, 64, 64, 1}, tseed == 1 ? 2024 : 2024 + tseed);
    Timer t2;
    auto log = net.fit(X, y, Xv, yv, epochs, 256, 2e-3, 1e-5, 7 + tseed);
    const double t_fit = t2.sec();
    std::printf("[%s] training %.1fs, %zu parameters\n", dom.c_str(), t_fit, net.n_params());
    net.save(out + "/net_" + tag + ".txt");

    // validated domain box (used by the hybrid pricer)
    std::ofstream db(out + "/net_" + tag + ".domain");
    for (int j = 0; j < NN_IN; ++j) {
        double lo = 1e300, hi = -1e300;
        for (int i = 0; i < n_train; ++i) { lo = std::min(lo, X[(size_t)i * NN_IN + j]); hi = std::max(hi, X[(size_t)i * NN_IN + j]); }
        db << lo << " " << hi << "\n";
    }
    std::ofstream lf(out + "/train_log_" + tag + ".csv");
    lf << "epoch,train_rmse,val_rmse\n";
    for (size_t e = 0; e < log.val_rmse.size(); ++e) lf << e + 1 << "," << log.train_rmse[e] << "," << log.val_rmse[e] << "\n";
    std::ofstream vf(out + "/validation_" + tag + ".csv");
    vf << "logx1,logx2,logx3,tau,vol1,vol2,vol3,rho12,rho13,rho23,inv_nu,price,nn\n";
    vf.precision(10);
    for (size_t i = 0; i < yv.size(); ++i) {
        for (int j = 0; j < NN_IN; ++j) vf << Xv[i * NN_IN + j] << ",";
        vf << yv[i] << "," << net.predict(&Xv[i * NN_IN]) << "\n";
    }
    std::ofstream mf(out + "/train_meta_" + tag + ".csv");
    mf << "domain,n_train,n_inner,epochs,t_gen_s,t_fit_s,n_params,val_rmse\n";
    mf << dom << "," << n_train << "," << n_inner << "," << epochs << "," << t_gen << "," << t_fit << "," << net.n_params()
       << "," << log.val_rmse.back() << "\n";
    return 0;
}

// ---------------------------------------------------------------------------
int cmd_bench(int argc, char** argv) {
    std::string out = argv[2], dom = argv[3];
    MLP net = MLP::load(out + "/net_" + dom + ".txt");
    FastMLP fast(net);
    Market mk;
    BasketOption b = default_portfolio().basket;
    auto rows = read_csv(out + "/validation_" + dom + ".csv");
    const int nv = 1000;
    std::vector<BasketState> st(nv);
    std::vector<double> yv(nv);
    for (int i = 0; i < nv; ++i) { st[i] = state_from_features(rows[i].data()); yv[i] = rows[i][NN_IN]; }

    std::ofstream f(out + "/bench_" + dom + ".csv");
    f << "method,param,us_per_price,rmse,max_abs_err\n";
    auto run = [&](const std::string& name, int param, int reps, const std::function<double(int)>& price) {
        std::vector<double> p(nv);
        Timer t;
        for (int r = 0; r < reps; ++r)
            for (int i = 0; i < nv; ++i) p[i] = price(i);
        const double us = t.sec() / (reps * nv) * 1e6;
        double sse = 0, mx = 0;
        for (int i = 0; i < nv; ++i) { double e = p[i] - yv[i]; sse += e * e; mx = std::max(mx, std::fabs(e)); }
        f << name << "," << param << "," << us << "," << std::sqrt(sse / nv) << "," << mx << "\n";
        std::printf("[%s] %-10s %6d : %10.3f us/price  RMSE %.2e  max %.2e\n", dom.c_str(), name.c_str(), param, us,
                    std::sqrt(sse / nv), mx);
    };
    std::mt19937_64 rng(99);
    for (int n : {250, 1000, 4000, 16000, 64000})
        run("mc", n, 1, [&](int i) { CopulaSampler c(st[i].rho, nullptr); return basket_price_mc(st[i], b, mk.rd, mk.rf, n, rng, c); });
    for (int n : {64, 250, 1000, 4000})
        run("cvmc", n, 1, [&](int i) { CopulaSampler c(st[i].rho, nullptr); return basket_price_cvmc(st[i], b, mk.rd, mk.rf, n, rng, c); });
    for (int n : {6, 8, 12, 16, 24}) {
        GaussHermite gh(n);
        run("quad", n, 5, [&](int i) { return basket_price_quad(st[i], b, mk.rd, mk.rf, gh); });
    }
    std::vector<double> feat(NN_IN);
    run("nn_scalar", 0, 50, [&](int i) { nn_features(st[i], feat.data()); return net.predict(feat.data()); });
    {   // batched float32 inference
        std::vector<float> X((size_t)NN_IN * nv);
        for (int i = 0; i < nv; ++i) { nn_features(st[i], feat.data()); for (int j = 0; j < NN_IN; ++j) X[(size_t)j * nv + i] = (float)feat[j]; }
        std::vector<double> o(nv);
        int call = 0;
        run("nn_batch", nv, 200, [&](int i) { if (i == 0) { fast.predict_batch(X.data(), nv, o.data()); ++call; } return o[i]; });
    }
    {   // GK closed form, for scale
        Timer t;
        double sink = 0;
        const int n = 2000000;
        for (int i = 0; i < n; ++i) sink += garman_kohlhagen(1.0 + 1e-7 * i, 1.1, 0.7, 0.08, 0.015, -0.005, true);
        f << "gk_vanilla,0," << t.sec() / n * 1e6 << ",0,0\n";
        if (sink == 42) std::printf(" ");
    }
    // Out-of-sample deltas dV/dlog x_i: NN (finite differences) vs quadrature
    std::ofstream df(out + "/deltas_" + dom + ".csv");
    df << "i,delta_ref,delta_nn\n";
    GaussHermite gh(32);
    const double h = 1e-3;
    for (int i = 0; i < 300; ++i)
        for (int k = 0; k < NFX; ++k) {
            BasketState up = st[i], dn = st[i];
            up.logx[k] += h; dn.logx[k] -= h;
            double dr = (basket_price_quad(up, b, mk.rd, mk.rf, gh) - basket_price_quad(dn, b, mk.rd, mk.rf, gh)) / (2 * h);
            std::vector<double> fu(NN_IN), fd(NN_IN);
            nn_features(up, fu.data()); nn_features(dn, fd.data());
            double dn_ = (net.predict(fu.data()) - net.predict(fd.data())) / (2 * h);
            df << k << "," << dr << "," << dn_ << "\n";
        }
    return 0;
}

// ---------------------------------------------------------------------------
// Exposure study on one scenario: every method on the SAME outer paths and dates.
struct MethodResult {
    std::string name;
    double param = 0, time_s = 0, fallback_rate = 0;
    std::vector<double> V;  // basket values
};

struct Domains { std::vector<double> lo, hi; };
static Domains load_domain(const std::string& p) {
    std::ifstream f(p);
    Domains d;
    double a, c;
    while (f >> a >> c) { d.lo.push_back(a); d.hi.push_back(c); }
    return d;
}

int cmd_exposure(int argc, char** argv) {
    Market mk = load_market(argv[2]);
    std::string out = argv[3], tag = argv[4];
    const unsigned long seed = std::strtoul(argv[5], nullptr, 10);
    const int n_outer = argc > 6 ? std::atoi(argv[6]) : 5000;
    Portfolio pf = default_portfolio();
    TimeGrid g(2.0, 52);
    const int nd = (int)g.t.size();
    const size_t N = (size_t)n_outer * nd;

    auto S = simulate_fx(mk, g, n_outer, seed);
    auto Vvan = value_vanillas(pf, mk, g, S, n_outer);

    // states of the basket on every (path, date)
    std::vector<BasketState> states(N);
    std::vector<char> alive(N);
    for (int p = 0; p < n_outer; ++p)
        for (int k = 0; k < nd; ++k) {
            size_t q = (size_t)p * nd + k;
            alive[q] = pf.basket.T - g.t[k] > 1e-12;
            states[q] = basket_state(mk, pf.basket, g.t[k], &S[q * NFX]);
        }
    const double scale = pf.basket.sign * pf.basket.notional;

    auto per_state = [&](const std::function<double(const BasketState&, std::mt19937_64&)>& price) {
        std::vector<double> V(N, 0.0);
#pragma omp parallel for schedule(dynamic, 8)
        for (int p = 0; p < n_outer; ++p) {
            std::mt19937_64 rng(seed * 7919ULL + 31 * p + 1);
            for (int k = 0; k < nd; ++k) {
                size_t q = (size_t)p * nd + k;
                if (alive[q]) V[q] = scale * price(states[q], rng);
            }
        }
        return V;
    };
    std::vector<MethodResult> res;
    auto add = [&](const std::string& name, double param, const std::function<std::vector<double>()>& f) {
        Timer t;
        MethodResult r{name, param};
        r.V = f();
        r.time_s = t.sec();
        std::printf("[%s/%lu] %-12s %6g : %8.3fs\n", tag.c_str(), seed, name.c_str(), param, r.time_s);
        res.push_back(std::move(r));
    };

    // reference: quadrature with 64x64 nodes (deterministic, converged to ~1e-9)
    add("reference", 64, [&] { GaussHermite gh(64); return per_state([&](const BasketState& s, std::mt19937_64&) { return basket_price_quad(s, pf.basket, mk.rd, mk.rf, gh); }); });
    for (int n : {6, 8, 12, 16, 32})
        add("quad", n, [&] { GaussHermite gh(n); return per_state([&](const BasketState& s, std::mt19937_64&) { return basket_price_quad(s, pf.basket, mk.rd, mk.rf, gh); }); });
    for (int n : {250, 1000, 4000, 16000})
        add("mc", n, [&] { return per_state([&](const BasketState& s, std::mt19937_64& r) { CopulaSampler c(s.rho, nullptr); return basket_price_mc(s, pf.basket, mk.rd, mk.rf, n, r, c); }); });
    for (int n : {64, 250, 1000})
        add("cvmc", n, [&] { return per_state([&](const BasketState& s, std::mt19937_64& r) { CopulaSampler c(s.rho, nullptr); return basket_price_cvmc(s, pf.basket, mk.rd, mk.rf, n, r, c); }); });

    for (std::string dom : {"calm", "wide"}) {
        MLP net = MLP::load(out + "/net_" + dom + ".txt");
        FastMLP fast(net);
        Domains D = load_domain(out + "/net_" + dom + ".domain");
        D.hi[3] = std::max(D.hi[3], pf.basket.T);  // tau was sampled on (0, T]
        // pure network
        add("nn_" + dom, 0, [&] { return value_basket_nn(pf, mk, g, S, n_outer, fast); });
        // hybrid: network inside the validated domain and within no-arbitrage bounds, quadrature otherwise
        double fb_rate = 0;
        add("hybrid_" + dom, 16, [&] {
            std::vector<double> V = value_basket_nn(pf, mk, g, S, n_outer, fast);
            GaussHermite gh(16);
            long nfb = 0, nal = 0, n_box = 0, n_sup = 0, n_bnd = 0;
            const double tol = 2e-4;  // tolerance on bound violations (unit notional)
#pragma omp parallel for reduction(+ : nfb, nal, n_box, n_sup, n_bnd) schedule(dynamic, 64)
            for (long q = 0; q < (long)N; ++q) {
                if (!alive[q]) continue;
                ++nal;
                double f[NN_IN];
                nn_features(states[q], f);
                bool out_box = false, out_sup = false;
                for (int j = 0; j < NN_IN; ++j) out_box |= f[j] < D.lo[j] - 1e-12 || f[j] > D.hi[j] + 1e-12;
                // conditional support of the training sampler: |log x_i| <= 3.5 (vol_i sqrt(elapsed) + 0.02)
                const double elapsed = pf.basket.T - states[q].tau;
                for (int i = 0; i < NFX; ++i)
                    out_sup |= std::fabs(states[q].logx[i]) > 3.5 * (states[q].vol[i] * std::sqrt(elapsed) + 0.02);
                double lo, hi;
                basket_bounds(states[q], pf.basket, mk.rd, mk.rf, lo, hi);
                const double u = V[q] / scale;
                const bool out_bnd = u < lo - tol || u > hi + tol;
                n_box += out_box; n_sup += out_sup && !out_box; n_bnd += out_bnd && !out_box && !out_sup;
                if (out_box || out_sup || out_bnd) {
                    V[q] = scale * basket_price_quad(states[q], pf.basket, mk.rd, mk.rf, gh);
                    ++nfb;
                }
            }
            fb_rate = double(nfb) / nal;
            std::printf("    fallback reasons: box %ld, support %ld, bounds %ld of %ld\n", n_box, n_sup, n_bnd, nal);
            return V;
        });
        res.back().fallback_rate = fb_rate;
        std::printf("    fallback rate %.2f%%\n", 100 * fb_rate);
    }

    // networks retrained with other seeds (validation of training variability), pure MLP only
    for (std::string dom : {"calm_seed2", "calm_seed3"}) {
        std::ifstream probe(out + "/net_" + dom + ".txt");
        if (!probe) continue;
        MLP net = MLP::load(out + "/net_" + dom + ".txt");
        FastMLP fast(net);
        add("nn_" + dom, 0, [&] { return value_basket_nn(pf, mk, g, S, n_outer, fast); });
    }

    // ---- metrics, errors, paired bootstrap over whole outer paths ------------
    auto total = [&](const std::vector<double>& Vb) { std::vector<double> V(N); for (size_t q = 0; q < N; ++q) V[q] = Vvan[q] + Vb[q]; return V; };
    const auto Vref = total(res[0].V);
    const auto mref = compute_metrics(Vref, g, n_outer, mk);
    const int NB = 200;
    std::vector<std::vector<int>> boot(NB, std::vector<int>(n_outer));
    {
        std::mt19937_64 br(seed + 12345);
        std::uniform_int_distribution<int> U(0, n_outer - 1);
        for (auto& v : boot) for (auto& x : v) x = U(br);
    }
    auto resample = [&](const std::vector<double>& V, const std::vector<int>& idx) {
        std::vector<double> R(N);
        for (int p = 0; p < n_outer; ++p) std::copy_n(&V[(size_t)idx[p] * nd], nd, &R[(size_t)p * nd]);
        return R;
    };
    std::vector<ExposureMetrics> mref_b(NB);
    for (int bI = 0; bI < NB; ++bI) mref_b[bI] = compute_metrics(resample(Vref, boot[bI]), g, n_outer, mk);

    std::ofstream mf(out + "/methods_" + tag + "_s" + std::to_string(seed) + ".csv");
    mf << "scenario,seed,method,param,time_s,fallback_rate,EEPE,maxPFE,CVA,err_EEPE,err_maxPFE,err_CVA,"
          "se_err_EEPE,se_err_maxPFE,se_err_CVA,max_abs_err_EE,max_abs_err_PFE,max_sup_price_err,rmse_price\n";
    std::ofstream pf_out(out + "/profiles_" + tag + "_s" + std::to_string(seed) + ".csv");
    pf_out << "method,param,t,EE,ENE,PFE95,EEE,sup_err,ee_err,pfe_err\n";
    for (auto& r : res) {
        const auto V = total(r.V);
        const auto m = compute_metrics(V, g, n_outer, mk);
        // per-date sup-norm of the net-value error (the epsilon of the bound |dEE|,|dPFE| <= eps)
        double max_ee = 0, max_pfe = 0, max_sup = 0, sse = 0;
        size_t cnt = 0;
        for (int k = 0; k < nd; ++k) {
            double sup = 0;
            for (int p = 0; p < n_outer; ++p) {
                double e = V[(size_t)p * nd + k] - Vref[(size_t)p * nd + k];
                sup = std::max(sup, std::fabs(e));
                if (alive[(size_t)p * nd + k]) { sse += e * e; ++cnt; }
            }
            max_ee = std::max(max_ee, std::fabs(m.EE[k] - mref.EE[k]));
            max_pfe = std::max(max_pfe, std::fabs(m.PFE95[k] - mref.PFE95[k]));
            max_sup = std::max(max_sup, sup);
            pf_out << r.name << "," << r.param << "," << g.t[k] << "," << m.EE[k] << "," << m.ENE[k] << "," << m.PFE95[k] << ","
                   << m.EEE[k] << "," << sup << "," << m.EE[k] - mref.EE[k] << "," << m.PFE95[k] - mref.PFE95[k] << "\n";
        }
        // paired bootstrap of the metric differences
        double s1 = 0, s2 = 0, s3 = 0, q1 = 0, q2 = 0, q3 = 0;
        for (int bI = 0; bI < NB; ++bI) {
            auto mb = compute_metrics(resample(V, boot[bI]), g, n_outer, mk);
            double d1 = mb.EEPE - mref_b[bI].EEPE, d2 = mb.maxPFE - mref_b[bI].maxPFE, d3 = mb.CVA - mref_b[bI].CVA;
            s1 += d1; s2 += d2; s3 += d3; q1 += d1 * d1; q2 += d2 * d2; q3 += d3 * d3;
        }
        auto sd = [&](double s, double q) { return std::sqrt(std::max(q / NB - (s / NB) * (s / NB), 0.0)); };
        mf << tag << "," << seed << "," << r.name << "," << r.param << "," << r.time_s << "," << r.fallback_rate << "," << m.EEPE
           << "," << m.maxPFE << "," << m.CVA << "," << m.EEPE - mref.EEPE << "," << m.maxPFE - mref.maxPFE << ","
           << m.CVA - mref.CVA << "," << sd(s1, q1) << "," << sd(s2, q2) << "," << sd(s3, q3) << "," << max_ee << ","
           << max_pfe << "," << max_sup << "," << std::sqrt(sse / cnt) << "\n";
    }
    // a few paths + reference net values for illustration
    if (seed == 1) {
        std::ofstream h(out + "/paths_" + tag + ".csv");
        h << "path,t,EURUSD,GBPUSD,AUDUSD,V_ref\n";
        for (int p = 0; p < std::min(n_outer, 200); ++p)
            for (int k = 0; k < nd; ++k) {
                size_t q = (size_t)p * nd + k;
                h << p << "," << g.t[k] << "," << S[q * NFX] << "," << S[q * NFX + 1] << "," << S[q * NFX + 2] << "," << Vref[q] << "\n";
            }
        std::ofstream bp(out + "/basket_pairs_" + tag + ".csv");
        bp << "t,ref,nn_calm,nn_wide,mc1000\n";
        auto find = [&](const std::string& n, double prm) -> const std::vector<double>& {
            for (auto& r : res) if (r.name == n && (prm < 0 || r.param == prm)) return r.V;
            throw std::runtime_error("no method " + n);
        };
        const auto &a = find("nn_calm", -1), &c = find("nn_wide", -1), &m1 = find("mc", 1000);
        for (int p = 0; p < std::min(n_outer, 500); ++p)
            for (int k = 0; k < nd - 1; ++k) {
                size_t q = (size_t)p * nd + k;
                bp << g.t[k] << "," << res[0].V[q] << "," << a[q] << "," << c[q] << "," << m1[q] << "\n";
            }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// V2: Student-t vs Gaussian copula at the SAME correlation matrix. For elliptical
// copulas Kendall's tau = (2/pi) arcsin(rho) does not depend on nu, so this isolates
// the effect of tail dependence. Static (t = 0) pricing only.
int cmd_copula(int, char** argv) {
    std::string out = argv[2];
    Market mk;
    BasketOption b = default_portfolio().basket;
    std::ofstream f(out + "/copula.csv");
    f << "regime,nu,K,price,stderr\n";
    struct Reg { std::string name; Vec3 vol, rho; };
    for (const Reg& R : {Reg{"base", {0.06, 0.085, 0.075}, {0.60, 0.45, 0.45}}, Reg{"stress", {0.12, 0.18, 0.20}, {0.75, 0.65, 0.65}}})
        for (double K : {0.90, 1.00, 1.10, 1.20})
            for (double nu : {0.0, 30.0, 10.0, 6.0, 4.0, 3.0}) {
                BasketOption bb = b; bb.K = K;
                BasketState s; s.tau = b.T; s.vol = R.vol; s.rho = R.rho;
                auto tab = nu > 0 ? std::make_shared<TToNormalTable>(nu) : nullptr;
                CopulaSampler cop(s.rho, tab);
                std::mt19937_64 rng(77);
                double se;
                double p = basket_price_mc(s, bb, mk.rd, mk.rf, 4000000, rng, cop, &se);
                f << R.name << "," << nu << "," << K << "," << p << "," << se << "\n";
            }
    std::printf("copula comparison written\n");
    return 0;
}


// ---------------------------------------------------------------------------
// Step 1 of the protocol, no network involved: the 2-D conditional quadrature
// against Monte Carlo on a few FX states, plus the one-currency Garman-Kohlhagen limit.
int cmd_verify(int, char** argv) {
    std::string out = argv[2];
    Market mk;
    BasketOption b = default_portfolio().basket;
    struct St { std::string name; BasketState s; };
    auto mkst = [](Vec3 lx, double tau, Vec3 vol, Vec3 rho) { BasketState s; s.logx = lx; s.tau = tau; s.vol = vol; s.rho = rho; return s; };
    std::vector<St> states = {
        {"t=0, ATM, base", mkst({0, 0, 0}, 2.0, {0.06, 0.085, 0.075}, {0.60, 0.45, 0.45})},
        {"t=1y, ITM (+5%)", mkst({0.05, 0.04, 0.06}, 1.0, {0.06, 0.085, 0.075}, {0.60, 0.45, 0.45})},
        {"t=1y, OTM (-8%)", mkst({-0.08, -0.10, -0.06}, 1.0, {0.06, 0.085, 0.075}, {0.60, 0.45, 0.45})},
        {"2 weeks left, ATM", mkst({0.0, 0.01, -0.01}, 0.04, {0.06, 0.085, 0.075}, {0.60, 0.45, 0.45})},
        {"t=0, stressed vols/corr", mkst({0, 0, 0}, 2.0, {0.12, 0.18, 0.20}, {0.75, 0.65, 0.65})},
        {"t=0.5y, Covid-like spots", mkst({-0.04, -0.13, -0.16}, 1.5, {0.12, 0.18, 0.20}, {0.75, 0.65, 0.65})},
    };
    std::ofstream f(out + "/verify_quadrature.csv");
    f << "state,quad16,quad64,diff_16_64,mc_1e6,mc_ci95,quad64_minus_mc,in_ci,t_quad16_us,t_quad64_us,t_mc_ms\n";
    f.precision(10);
    GaussHermite g16(16), g64(64);
    for (auto& st : states) {
        Timer a; double q16 = 0; for (int r = 0; r < 200; ++r) q16 = basket_price_quad(st.s, b, mk.rd, mk.rf, g16); double t16 = a.sec() / 200 * 1e6;
        Timer c; double q64 = 0; for (int r = 0; r < 20; ++r) q64 = basket_price_quad(st.s, b, mk.rd, mk.rf, g64); double t64 = c.sec() / 20 * 1e6;
        std::mt19937_64 rng(2026);
        CopulaSampler cop(st.s.rho, nullptr);
        double se;
        Timer m; double mc = basket_price_mc(st.s, b, mk.rd, mk.rf, 1000000, rng, cop, &se); double tmc = m.sec() * 1e3;
        bool in = std::fabs(q64 - mc) <= 1.96 * se;
        f << "\"" << st.name << "\"," << q16 << "," << q64 << "," << q16 - q64 << "," << mc << "," << 1.96 * se << "," << q64 - mc << ","
          << in << "," << t16 << "," << t64 << "," << tmc << "\n";
        std::printf("%-26s q16 %.7f q64 %.7f | MC %.7f +- %.7f | %s | %.1fus %.1fus %.0fms\n", st.name.c_str(), q16, q64, mc, 1.96 * se,
                    in ? "in CI" : "OUT", t16, t64, tmc);
    }
    // one-currency limit: quadrature must reproduce Garman-Kohlhagen (each slot, incl. the analytic one)
    std::ofstream g(out + "/verify_gk_limit.csv");
    g << "slot,K,tau,quad64,gk,abs_diff\n";
    g.precision(12);
    double worst = 0;
    for (int slot = 0; slot < NFX; ++slot)
        for (double K : {0.9, 1.0, 1.1})
            for (double tau : {0.1, 1.0, 2.0}) {
                BasketOption one = b; one.w = {0, 0, 0}; one.w[slot] = 1.0; one.K = K;
                BasketState s = mkst({0.02, -0.01, 0.03}, tau, {0.06, 0.085, 0.075}, {0.60, 0.45, 0.45});
                double q = basket_price_quad(s, one, mk.rd, mk.rf, g64);
                double gk = garman_kohlhagen(std::exp(s.logx[slot]), K, tau, s.vol[slot], mk.rd, mk.rf[slot], true);
                worst = std::max(worst, std::fabs(q - gk));
                g << slot << "," << K << "," << tau << "," << q << "," << gk << "," << std::fabs(q - gk) << "\n";
            }
    std::printf("one-currency limit: max |quad - GK| = %.2e\n", worst);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: nnxva train|bench|exposure|copula ...\n"; return 1; }
    std::string c = argv[1];
    try {
        if (c == "train") return cmd_train(argc, argv);
        if (c == "bench") return cmd_bench(argc, argv);
        if (c == "exposure") return cmd_exposure(argc, argv);
        if (c == "copula") return cmd_copula(argc, argv);
        if (c == "verify") return cmd_verify(argc, argv);
    } catch (const std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 2; }
    std::cerr << "unknown command " << c << "\n";
    return 1;
}
