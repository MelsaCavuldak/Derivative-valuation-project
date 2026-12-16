"""Plots and tables for the nnxva study (reads the CSV files written by the C++ driver)."""
from __future__ import annotations

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- style ------------------------------------------------------------------
COL = {
    "reference": "#1f2937",
    "nn": "#d1495b",
    "nn_calm": "#d1495b",
    "nn_wide": "#edae49",
    "hybrid_calm": "#8e44ad",
    "hybrid_wide": "#c0841a",
    "quad": "#00798c",
    "mc": "#66a182",
    "cvmc": "#2e4057",
}
LABEL = {
    "reference": "Reference (quadrature 64×64)",
    "quad": "Conditional quadrature",
    "mc": "Monte Carlo (antithetic)",
    "cvmc": "MC + geometric control variate",
    "nn_calm": "MLP (calm domain)",
    "nn_wide": "MLP (wide domain)",
    "hybrid_calm": "Hybrid MLP-calm / quadrature",
    "hybrid_wide": "Hybrid MLP-wide / quadrature",
}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})
MUSD = 1e6


def _save(fig, figdir, name):
    os.makedirs(figdir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name + ".pdf"))
    fig.savefig(os.path.join(figdir, name + ".png"))
    return fig


# ---- credit: proxy spread ----------------------------------------------------
# Illustrative "intersection-method" proxy: spread = base(rating) x sector x region.
# The numbers are assumptions for the study, NOT calibrated on CDS quotes; with a CDS
# panel one would fit log s = a + b_rating + c_sector + d_region by least squares.
RATING_BP = {"AA": 50.0, "A": 80.0, "BBB": 120.0, "BB": 250.0, "B": 450.0}
SECTOR_MULT = {"Financials": 1.10, "Industrials": 1.00, "Energy": 1.25, "Utilities": 0.85, "Consumer": 0.95}
REGION_MULT = {"Europe": 1.00, "North America": 0.95}
STRESS_MULT = 2.5  # proxy widening for the March-2020-inspired credit shock (assumption)


def proxy_spread_bp(rating: str, sector: str, region: str, stressed: bool = False) -> float:
    s = RATING_BP[rating] * SECTOR_MULT[sector] * REGION_MULT[region]
    return s * (STRESS_MULT if stressed else 1.0)


def proxy_table() -> pd.DataFrame:
    rows = []
    for r in RATING_BP:
        rows.append({"rating": r, **{sec: round(proxy_spread_bp(r, sec, "Europe")) for sec in SECTOR_MULT}})
    return pd.DataFrame(rows).set_index("rating")


def hazard_and_pd(spread_bp: float, recovery: float, t: np.ndarray):
    """Credit triangle: lambda = s / (1 - R); PD per interval (t_{k-1}, t_k]."""
    lam = spread_bp * 1e-4 / (1 - recovery)
    surv = np.exp(-lam * t)
    return lam, surv, -np.diff(surv)


# ---- optional: historical calibration (needs internet access to FRED) --------
def calibrate_from_fred(start: str, end: str) -> dict:
    """Annualised vols and correlations of daily log-returns of EURUSD, GBPUSD, AUDUSD
    from FRED (series DEXUSEU, DEXUSUK, DEXUSAL, all quoted USD per foreign unit)."""
    ids = {"EURUSD": "DEXUSEU", "GBPUSD": "DEXUSUK", "AUDUSD": "DEXUSAL"}
    frames = []
    for name, sid in ids.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}&coed={end}"
        df = pd.read_csv(url, na_values=".")
        df.columns = ["date", name]
        frames.append(df.set_index("date"))
    px = pd.concat(frames, axis=1).dropna().astype(float)
    r = np.log(px).diff().dropna()
    vol = r.std() * np.sqrt(252)
    corr = r.corr()
    return {"vol": vol.round(4).to_dict(),
            "rho": [round(corr.loc["EURUSD", "GBPUSD"], 3), round(corr.loc["EURUSD", "AUDUSD"], 3),
                    round(corr.loc["GBPUSD", "AUDUSD"], 3)],
            "n_obs": len(r)}


# ---- loaders -------------------------------------------------------------------
def load_methods(out: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "methods_*_s*.csv")))])
    return df


def load_profiles(out: str, scenario: str, seed: int = 1) -> pd.DataFrame:
    return pd.read_csv(os.path.join(out, f"profiles_{scenario}_s{seed}.csv"))


# ---- figures -----------------------------------------------------------------
def fig_paths(out, figdir):
    p = pd.read_csv(os.path.join(out, "paths_base.csv"))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.0))
    for j, c in enumerate(["EURUSD", "GBPUSD", "AUDUSD"]):
        for pid, g in p[p.path < 40].groupby("path"):
            ax[j].plot(g.t, g[c], lw=0.6, alpha=0.6, color=COL["quad"])
        ax[j].set_title(c); ax[j].set_xlabel("years")
    for pid, g in p[p.path < 40].groupby("path"):
        ax[3].plot(g.t, g.V_ref / MUSD, lw=0.6, alpha=0.6, color=COL["reference"])
    ax[3].axhline(0, color="k", lw=0.8)
    ax[3].set_title("Net value of the netting set (USD m)"); ax[3].set_xlabel("years")
    return _save(fig, figdir, "fig_paths")


def fig_training(out, figdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for dom, c in [("calm", COL["nn_calm"]), ("wide", COL["nn_wide"])]:
        lg = pd.read_csv(os.path.join(out, f"train_log_{dom}.csv"))
        ax[0].semilogy(lg.epoch, lg.train_rmse, color=c, ls="--", label=f"{dom}: train (noisy MC labels)")
        ax[0].semilogy(lg.epoch, lg.val_rmse, color=c, label=f"{dom}: validation (quadrature labels)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("RMSE (price per unit notional)"); ax[0].legend(fontsize=8)
    ax[0].set_title("Training curves")
    v = pd.read_csv(os.path.join(out, "validation_calm.csv"))
    ax[1].scatter(v.price, v.nn - v.price, s=3, alpha=0.4, color=COL["nn_calm"])
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("reference price"); ax[1].set_ylabel("MLP − reference")
    ax[1].set_title("Out-of-sample pricing error (calm network)")
    return _save(fig, figdir, "fig_training")


def fig_deltas(out, figdir):
    d = pd.read_csv(os.path.join(out, "deltas_calm.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for k, name in enumerate(["EUR", "GBP", "AUD"]):
        g = d[d.i == k]
        ax[k].scatter(g.delta_ref, g.delta_nn, s=5, alpha=0.6, color=COL["nn_calm"])
        lim = [g.delta_ref.min(), g.delta_ref.max()]
        ax[k].plot(lim, lim, color="k", lw=0.8)
        rmse = np.sqrt(np.mean((g.delta_nn - g.delta_ref) ** 2))
        ax[k].set_title(f"∂V/∂log x_{name}  (RMSE {rmse:.1e})")
        ax[k].set_xlabel("quadrature"); ax[k].set_ylabel("MLP (finite diff.)")
    return _save(fig, figdir, "fig_deltas")


def fig_bench(out, figdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for j, dom in enumerate(["calm", "wide"]):
        b = pd.read_csv(os.path.join(out, f"bench_{dom}.csv"))
        for m in ["mc", "cvmc", "quad"]:
            g = b[b.method == m]
            ax[j].loglog(g.us_per_price, g.rmse, "o-", color=COL[m], label=LABEL[m])
            for _, r in g.iterrows():
                ax[j].annotate(int(r.param), (r.us_per_price, r.rmse), fontsize=7, xytext=(3, 3), textcoords="offset points")
        for m, mk in [("nn_scalar", "s"), ("nn_batch", "*")]:
            g = b[b.method == m]
            ax[j].loglog(g.us_per_price, g.rmse, mk, ms=10, color=COL["nn_" + dom],
                         label=f"MLP ({'scalar double' if m == 'nn_scalar' else 'batched float32'})")
        ax[j].set_xlabel("µs per price (1 thread)"); ax[j].set_ylabel("RMSE vs reference")
        ax[j].set_title(f"Per-price cost vs accuracy, {dom} domain")
    ax[0].legend(fontsize=7.5)
    return _save(fig, figdir, "fig_bench")


def fig_profiles(out, figdir, scenario="base"):
    p = load_profiles(out, scenario)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    show = [("reference", 64), ("nn_calm", 0), ("mc", 1000)]
    for (m, prm) in show:
        g = p[(p.method == m) & (p.param == prm)]
        lab = LABEL[m] + (f" N={prm}" if m == "mc" else "")
        ls = "-" if m == "reference" else "--"
        ax[0].plot(g.t, g.EE / MUSD, ls, color=COL[m], label="EE " + lab)
        ax[0].plot(g.t, g.PFE95 / MUSD, ls, color=COL[m], alpha=0.6, lw=1)
        ax[1].plot(g.t, g.pfe_err / 1e3, ls, color=COL[m], label=lab)
    r = p[(p.method == "reference")]
    ax[0].plot(r.t, r.ENE / MUSD, color="grey", lw=1, label="ENE (reference)")
    ax[0].plot(r.t, r.EEE / MUSD, color=COL["reference"], lw=1, ls=":", label="Effective EE")
    ax[0].set_title(f"Exposure profile ({scenario}); upper curves: PFE95"); ax[0].set_ylabel("USD m"); ax[0].set_xlabel("years")
    ax[0].legend(fontsize=7.5)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("PFE95 error by date vs reference"); ax[1].set_ylabel("USD k"); ax[1].set_xlabel("years")
    ax[1].legend(fontsize=7.5)
    return _save(fig, figdir, f"fig_profiles_{scenario}")


def summary(out) -> pd.DataFrame:
    """Mean over seeds of time and |errors| per method and scenario."""
    df = load_methods(out)
    agg = df.groupby(["scenario", "method", "param"]).agg(
        time_s=("time_s", "mean"), fallback=("fallback_rate", "mean"),
        CVA=("CVA", "mean"), err_CVA=("err_CVA", "mean"), se_CVA=("se_err_CVA", "mean"),
        err_EEPE=("err_EEPE", "mean"), se_EEPE=("se_err_EEPE", "mean"),
        err_maxPFE=("err_maxPFE", "mean"), se_maxPFE=("se_err_maxPFE", "mean"),
        max_abs_err_PFE=("max_abs_err_PFE", "mean"), max_abs_err_EE=("max_abs_err_EE", "mean"),
        sup_err=("max_sup_price_err", "mean"), rmse_price=("rmse_price", "mean"),
        EEPE=("EEPE", "mean"), maxPFE=("maxPFE", "mean"), n_seeds=("seed", "nunique")).reset_index()
    return agg


def fig_time_vs_error(out, figdir, scenario="base"):
    s = summary(out)
    s = s[(s.scenario == scenario) & (s.method != "reference")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for j, (col, se, ttl) in enumerate([("err_CVA", "se_CVA", "CVA"), ("err_maxPFE", "se_maxPFE", "peak PFE95"),
                                         ("err_EEPE", "se_EEPE", "EEPE")]):
        for m in ["mc", "cvmc", "quad", "nn_calm", "nn_wide", "hybrid_calm", "hybrid_wide"]:
            g = s[s.method == m].sort_values("time_s")
            if g.empty:
                continue
            mk = "o-" if m in ("mc", "cvmc", "quad") else ("*" if m.startswith("nn") else "D")
            y = np.maximum(np.abs(g[col].values), 1e-3)
            lo = np.minimum(g[se].values, 0.95 * y)  # keep the lower whisker on the log axis
            ax[j].errorbar(g.time_s, y, yerr=[lo, g[se].values], fmt=mk, color=COL[m], ms=8 if "*" in mk else 5,
                           capsize=2, lw=1.2, label=LABEL[m])
        ax[j].set_xscale("log"); ax[j].set_yscale("log")
        ax[j].set_xlabel("wall time of the basket repricing (s, 4 threads)")
        ax[j].set_ylabel(f"|{ttl} error| (USD)")
        ax[j].set_title(f"{ttl}: time vs error ({scenario})")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(figdir, f"fig_time_vs_error_{scenario}.pdf")); fig.savefig(os.path.join(figdir, f"fig_time_vs_error_{scenario}.png"))
    return fig


def fig_jensen(out, figdir):
    df = load_methods(out)
    g = df[(df.scenario == "base") & (df.method.isin(["mc", "cvmc"]))]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for m in ["mc", "cvmc"]:
        h = g[g.method == m].groupby("param").agg(e=("err_EEPE", "mean"), s=("err_EEPE", "std")).reset_index()
        ax.errorbar(h.param, h.e, yerr=h.s, fmt="o-", color=COL[m], capsize=2, label=LABEL[m])
        # 1/N reference slope through the first point
        ax.plot(h.param, h.e.iloc[0] * h.param.iloc[0] / h.param, ":", color=COL[m], lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("inner paths N"); ax.set_ylabel("EEPE error (USD)")
    ax.set_title("Upward bias of E[max(V,0)] with noisy prices (dotted: ∝ 1/N)")
    ax.legend(fontsize=8)
    return _save(fig, figdir, "fig_jensen")


def fig_eps_bound(out, figdir, scenario="base"):
    p = load_profiles(out, scenario)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for j, m in enumerate(["nn_calm", "quad"]):
        g = p[(p.method == m) & ((p.param == 0) | (p.param == 8))]
        ax[j].semilogy(g.t, g.sup_err / 1e3, color="k", label="ε_k = max over paths |ΔV|")
        ax[j].semilogy(g.t, np.abs(g.ee_err) / 1e3 + 1e-9, color=COL[m], label="|ΔEE_k|")
        ax[j].semilogy(g.t, np.abs(g.pfe_err) / 1e3 + 1e-9, color=COL[m], ls="--", label="|ΔPFE95_k|")
        ax[j].set_title(LABEL[m] + (" (8×8)" if m == "quad" else "")); ax[j].set_xlabel("years"); ax[j].set_ylabel("USD k")
        ax[j].set_ylim(1e-6, None)
        ax[j].legend(fontsize=8)
    return _save(fig, figdir, "fig_eps_bound")


def stress_table(out) -> pd.DataFrame:
    s = summary(out)
    keep = [("reference", 64), ("quad", 8), ("nn_calm", 0), ("hybrid_calm", 16), ("nn_wide", 0), ("hybrid_wide", 16)]
    rows = []
    for sc in ["base", "spot_only", "fx_stress", "spread_only", "joint"]:
        for m, prm in keep:
            r = s[(s.scenario == sc) & (s.method == m) & (s.param == prm)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append({"scenario": sc, "method": m, "time_s": r.time_s, "fallback_%": 100 * r.fallback,
                         "EEPE_musd": r.EEPE / MUSD, "peakPFE_musd": r.maxPFE / MUSD, "CVA_kusd": r.CVA / 1e3,
                         "err_CVA_usd": r.err_CVA, "err_peakPFE_usd": r.err_maxPFE, "err_EEPE_usd": r.err_EEPE,
                         "sup_err_usd": r.sup_err})
    return pd.DataFrame(rows)


def fig_stress(out, figdir):
    t = stress_table(out)
    order = ["base", "spot_only", "fx_stress", "spread_only", "joint"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ref = t[t.method == "reference"].set_index("scenario").loc[order]
    ax[0].bar(range(5), ref.CVA_kusd, color=COL["reference"])
    ax[0].set_xticks(range(5), order, rotation=20); ax[0].set_ylabel("USD k"); ax[0].set_title("Reference CVA by scenario")
    w = 0.2
    for i, m in enumerate(["nn_calm", "hybrid_calm", "nn_wide", "hybrid_wide"]):
        g = t[t.method == m].set_index("scenario").reindex(order)
        ax[1].bar(np.arange(5) + (i - 1.5) * w, np.abs(g.err_CVA_usd), w, color=COL[m], label=LABEL[m])
        ax[2].bar(np.arange(5) + (i - 1.5) * w, g["fallback_%"].fillna(0) if m.startswith("hybrid") else g.time_s * 0,
                  w, color=COL[m], label=LABEL[m] if m.startswith("hybrid") else None)
    ax[1].set_yscale("log"); ax[1].set_xticks(range(5), order, rotation=20); ax[1].set_ylabel("|CVA error| (USD)")
    ax[1].set_title("CVA error without retraining"); ax[1].legend(fontsize=7)
    ax[2].set_xticks(range(5), order, rotation=20); ax[2].set_ylabel("% of states repriced by quadrature")
    ax[2].set_title("Hybrid pricer: fall-back rate"); ax[2].legend(fontsize=7)
    return _save(fig, figdir, "fig_stress")


def breakeven(out) -> pd.DataFrame:
    """Runs needed before the one-off training cost is paid back."""
    s = summary(out)
    s = s[s.scenario == "base"]
    meta = pd.concat([pd.read_csv(os.path.join(out, f"train_meta_{d}.csv")) for d in ["calm", "wide"]])
    rows = []
    for _, m in meta.iterrows():
        nn = s[(s.method == f"nn_{m.domain}")].iloc[0]
        train_cost = m.t_gen_s + m.t_fit_s
        for comp, prm in [("quad", 6), ("quad", 8), ("quad", 12), ("cvmc", 250), ("mc", 4000)]:
            c = s[(s.method == comp) & (s.param == prm)].iloc[0]
            saved = c.time_s - nn.time_s
            rows.append({"network": m.domain, "competitor": f"{comp} {prm}", "t_competitor_s": c.time_s,
                         "t_nn_s": nn.time_s, "speedup": c.time_s / nn.time_s, "training_cost_s": train_cost,
                         "breakeven_runs": train_cost / saved if saved > 0 else np.inf,
                         "|err CVA| competitor": abs(c.err_CVA), "|err CVA| nn": abs(nn.err_CVA)})
    return pd.DataFrame(rows)


def fig_breakeven(out, figdir):
    b = breakeven(out)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    runs = np.arange(0, 2001)
    calm = b[b.network == "calm"]
    t_nn = calm.t_nn_s.iloc[0]; tc = calm.training_cost_s.iloc[0]
    ax.plot(runs, (tc + runs * t_nn) / 60, color=COL["nn_calm"], lw=2, label="MLP: training + inference")
    for _, r in calm.iterrows():
        if r.competitor.startswith("quad") or r.competitor.startswith("cvmc"):
            ax.plot(runs, runs * r.t_competitor_s / 60, lw=1, label=r.competitor)
    ax.set_xlabel("number of exposure runs (5000 paths × 52 dates)"); ax.set_ylabel("cumulative minutes")
    ax.set_title("Amortising the training cost"); ax.legend(fontsize=7.5)
    return _save(fig, figdir, "fig_breakeven")


def fig_copula(out, figdir):
    c = pd.read_csv(os.path.join(out, "copula.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for j, reg in enumerate(["base", "stress"]):
        g = c[c.regime == reg]
        for K, h in g.groupby("K"):
            gauss = h[h.nu == 0].price.iloc[0]
            hh = h[h.nu > 0].sort_values("nu")
            ax[j].errorbar(hh.nu, 1e4 * (hh.price - gauss), yerr=1e4 * 1.96 * hh.stderr, fmt="o-", capsize=2, label=f"K={K:.2f}")
        ax[j].axhline(0, color="k", lw=0.8)
        ax[j].set_xscale("log"); ax[j].set_xlabel("Student-t degrees of freedom ν")
        ax[j].set_ylabel("t-copula − Gaussian (bp of notional)")
        ax[j].set_title(f"V2: tail dependence at equal Kendall τ ({reg})")
    ax[0].legend(fontsize=7.5)
    return _save(fig, figdir, "fig_copula")


# =====================================================================================
# V2: validation at fixed tolerance, training-seed variability, historical stress,
#     dimension study.
# =====================================================================================
TOLS = (0.01, 0.001)  # relative tolerances on CVA, peak PFE95 and EEPE


def _meets(g: pd.DataFrame, ref: pd.Series, tol: float) -> bool:
    """Worst seed must satisfy the tolerance on all three metrics."""
    return bool((g.err_CVA.abs().max() <= tol * ref.CVA) and (g.err_maxPFE.abs().max() <= tol * ref.maxPFE)
                and (g.err_EEPE.abs().max() <= tol * ref.EEPE))


def time_to_tolerance(df: pd.DataFrame, families: dict, train_cost: dict | None = None) -> pd.DataFrame:
    """df: per-seed method results of ONE scenario/dimension. families: {label: [(method, param), ...]} ordered by cost."""
    ref = df[df.method == "reference"].mean(numeric_only=True)
    rows = []
    for tol in TOLS:
        for fam, settings in families.items():
            hit = None
            for m, p in settings:
                g = df[(df.method == m) & (df.param == p)]
                if g.empty:
                    continue
                if _meets(g, ref, tol):
                    hit = (m, p, g.time_s.mean())
                    break
            rows.append({"tolerance": f"{100*tol:g}%", "family": fam,
                         "cheapest setting": "-" if hit is None else (hit[0] if hit[1] == 0 else f"{hit[0]} {int(hit[1])}"),
                         "time_s": np.nan if hit is None else hit[2],
                         "training_s": (train_cost or {}).get(hit[0], 0.0) if hit else np.nan})
    return pd.DataFrame(rows)


def families_3d():
    return {"Nested MC": [("mc", n) for n in (250, 1000, 4000, 16000)],
            "MC + CV": [("cvmc", n) for n in (64, 250, 1000)],
            "Conditional quadrature": [("quad", n) for n in (6, 8, 12, 16, 32)],
            "MLP (seed 1)": [("nn_calm", 0)], "MLP (seed 2)": [("nn_calm_seed2", 0)], "MLP (seed 3)": [("nn_calm_seed3", 0)]}


def seeds_table(out) -> pd.DataFrame:
    df = load_methods(out)
    df = df[df.scenario == "base"]
    rows = []
    ref = df[df.method == "reference"].mean(numeric_only=True)
    for m in ["nn_calm", "nn_calm_seed2", "nn_calm_seed3", "quad", "cvmc", "mc"]:
        prm = {"quad": 8, "cvmc": 250, "mc": 1000}.get(m, 0)
        g = df[(df.method == m) & (df.param == prm)]
        rows.append({"method": m if prm == 0 else f"{m} {prm}", "CVA err mean (USD)": g.err_CVA.mean(), "CVA err sd over outer seeds": g.err_CVA.std(),
                     "peak PFE err mean (USD)": g.err_maxPFE.mean(), "EEPE err mean (USD)": g.err_EEPE.mean(),
                     "rel CVA err %": 100 * g.err_CVA.mean() / ref.CVA})
    return pd.DataFrame(rows)


def hist_table(out) -> pd.DataFrame:
    df = load_methods(out)
    rows = []
    for sc in ["hist_base", "hist_spot", "hist_fx", "hist_spread", "hist_joint"]:
        d = df[df.scenario == sc]
        if d.empty:
            continue
        ref = d[d.method == "reference"].mean(numeric_only=True)
        for m, p in [("quad", 8), ("nn_calm", 0), ("hybrid_calm", 16), ("nn_wide", 0), ("hybrid_wide", 16)]:
            g = d[(d.method == m) & (d.param == p)]
            rows.append({"scenario": sc, "method": m, "n_seeds": g.seed.nunique(), "ref CVA": ref.CVA, "ref peak PFE": ref.maxPFE,
                         "time_s": g.time_s.mean(), "fallback_%": 100 * g.fallback_rate.mean(), "err CVA": g.err_CVA.mean(),
                         "rel err CVA %": 100 * g.err_CVA.mean() / ref.CVA, "err peak PFE": g.err_maxPFE.mean(),
                         "err EEPE": g.err_EEPE.mean()})
    return pd.DataFrame(rows)


def fig_hist(out, figdir):
    t = hist_table(out)
    order = ["hist_base", "hist_spot", "hist_fx", "hist_spread", "hist_joint"]
    lab = ["calm 2019", "spots 23/03/20", "FX Mar-Apr 20", "spread x2.5", "joint"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ref = t[t.method == "quad"].set_index("scenario").reindex(order)
    ax[0].bar(range(5), ref["ref CVA"] / 1e3, color=COL["reference"])
    ax[0].set_xticks(range(5), lab, rotation=20); ax[0].set_ylabel("USD k"); ax[0].set_title("Reference CVA (ECB-calibrated FX)")
    w = 0.2
    for i, m in enumerate(["nn_calm", "hybrid_calm", "nn_wide", "hybrid_wide"]):
        g = t[t.method == m].set_index("scenario").reindex(order)
        ax[1].bar(np.arange(5) + (i - 1.5) * w, np.abs(g["rel err CVA %"]), w, color=COL[m], label=LABEL[m])
        if m.startswith("hybrid"):
            ax[2].bar(np.arange(5) + (i - 1.5) * w, g["fallback_%"], w, color=COL[m], label=LABEL[m])
    ax[1].set_yscale("log"); ax[1].set_xticks(range(5), lab, rotation=20); ax[1].set_ylabel("|CVA error| (% of reference)")
    ax[1].set_title("Historical stress, no retraining"); ax[1].legend(fontsize=7)
    ax[2].set_xticks(range(5), lab, rotation=20); ax[2].set_ylabel("% states repriced by quadrature"); ax[2].set_title("Hybrid fall-back rate")
    ax[2].legend(fontsize=7)
    return _save(fig, figdir, "fig_hist")


# ---------------- dimension study ----------------
ND_FAMILIES = lambda n: {
    "Nested MC (vectorised)": [("mc", N) for N in (256, 1024, 4096, 16384)],
    "RQMC + CV": [("rqmc_cv", N) for N in (64, 128, 256, 512, 1024, 2048, 4096)],
    "RQMC + conditioning": [("rqmc_cond", N) for N in (16, 64, 256, 1024)],
    "Tensor GH + conditioning": [("quad_cond", m) for m in ((4, 6, 8, 12) if n == 3 else (3, 4, 6) if n == 5 else (2, 3))],
    "MLP": [("nn_100k", 0), ("nn_300k", 0), ("nn_1m", 0)],
}


def load_nd(out) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(out, "nd*_methods_s*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()


def nd_train_costs(out) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(out, "nd*_train_*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()


def nd_tolerance_table(out) -> pd.DataFrame:
    d, tc = load_nd(out), nd_train_costs(out)
    rows = []
    for n in sorted(d.n.unique()):
        dn = d[d.n == n]
        costs = {f"nn_{r.tag}": r.t_gen_s + r.t_fit_s for _, r in tc[tc.n == n].iterrows()}
        t = time_to_tolerance(dn, ND_FAMILIES(n), costs)
        t.insert(0, "n", n)
        rows.append(t)
    return pd.concat(rows)


def fig_nd(out, figdir):
    d = load_nd(out)
    dims = sorted(d.n.unique())
    fig, ax = plt.subplots(1, len(dims), figsize=(4.4 * len(dims), 3.6), sharey=False)
    cols = {"mc": COL["mc"], "rqmc_cv": COL["cvmc"], "rqmc_cond": "#7b2cbf", "quad_cond": COL["quad"], "nn": COL["nn_calm"]}
    names = {"mc": "Nested MC (vectorised)", "rqmc_cv": "RQMC + CV", "rqmc_cond": "RQMC + conditioning", "quad_cond": "Tensor GH + conditioning",
             "nn": "MLP (100k / 300k / 1M states)"}
    for j, n in enumerate(dims):
        dn = d[d.n == n]
        ref = dn[dn.method == "reference"].mean(numeric_only=True)
        for fam in ["mc", "rqmc_cv", "rqmc_cond", "quad_cond", "nn"]:
            g = dn[dn.method.str.startswith(fam)] if fam == "nn" else dn[dn.method == fam]
            if g.empty:
                continue
            h = g.groupby(["method", "param"]).agg(t=("time_s", "mean"), e=("err_CVA", lambda x: np.abs(x).max())).reset_index().sort_values("t")
            ax[j].loglog(h.t, np.maximum(100 * h.e / ref.CVA, 1e-5), "*" if fam == "nn" else "o-", ms=9 if fam == "nn" else 5,
                         color=cols[fam], label=names[fam])
        for tol in TOLS:
            ax[j].axhline(100 * tol, color="grey", lw=0.8, ls=":")
        ax[j].set_title(f"n = {n} currencies"); ax[j].set_xlabel("wall time, basket repricing (s)")
        ax[j].set_ylabel("worst-seed |CVA error| (% of ref.)")
    ax[0].legend(fontsize=7)
    return _save(fig, figdir, "fig_nd")


def nd_refcheck(out) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "nd*_refcheck.csv"))):
        n = int(os.path.basename(f)[2:].split("_")[0])
        r = pd.read_csv(f)
        best = r[(r.method == "rqmc_cv") & (r.N == r.N.max())].groupby("state").price.mean()
        for (m, N), g in r.groupby(["method", "N"]):
            per_state = g.groupby("state").price
            spread = per_state.std().mean()  # spread over the 4 random shifts
            dev = (per_state.mean() - best).abs().max()
            rows.append({"n": n, "method": m, "N": N, "mean sd over shifts": spread, "max |mean - best|": dev})
    return pd.DataFrame(rows)


def nd_crossover(out) -> pd.DataFrame:
    """Per dimension and tolerance: best classical pricer vs cheapest qualifying network, and break-even runs."""
    T = nd_tolerance_table(out)
    rows = []
    for (n, tol), g in T.groupby(["n", "tolerance"], sort=False):
        cl = g[(g.family != "MLP") & g.time_s.notna()].sort_values("time_s")
        nn = g[(g.family == "MLP") & g.time_s.notna()]
        best = cl.iloc[0] if len(cl) else None
        r = {"n": n, "tolerance": tol,
             "best classical": "-" if best is None else best["cheapest setting"],
             "t classical (s)": np.nan if best is None else best.time_s,
             "MLP": "-" if nn.empty else nn.iloc[0]["cheapest setting"],
             "t MLP (s)": np.nan if nn.empty else nn.iloc[0].time_s,
             "training (s)": np.nan if nn.empty else nn.iloc[0].training_s}
        r["speed-up of MLP"] = r["t classical (s)"] / r["t MLP (s)"]
        saved = r["t classical (s)"] - r["t MLP (s)"]
        r["break-even runs"] = r["training (s)"] / saved if saved > 0 else np.inf
        rows.append(r)
    return pd.DataFrame(rows)
