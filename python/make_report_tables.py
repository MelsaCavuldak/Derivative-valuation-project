"""Writes report/generated/*.tex (tables and number macros) from the CSV results."""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
import xvaplots as xp

OUT, GEN = os.path.join(ROOT, "out"), os.path.join(ROOT, "report", "generated")
os.makedirs(GEN, exist_ok=True)
S = xp.summary(OUT)
macros = {}


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if np.isinf(x):
        return r"$\infty$"
    return f"{x:,.{d}f}".replace(",", r"\,")


def row(sc, m, p):
    r = S[(S.scenario == sc) & (S.method == m) & (S.param == p)]
    return r.iloc[0]


# ---- verification table ----
v = pd.read_csv(os.path.join(OUT, "verify_quadrature.csv"))
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"State & Quad.\ $16^2$ & Quad.\ $64^2$ & MC $10^6$ ($\pm$95\% CI) & $|q_{16}-q_{64}|$ & time $q_{16}$ / MC \\", r"\midrule"]
for _, r in v.iterrows():
    lines.append(f"{r.state.replace('%', r'\%')} & {r.quad16:.7f} & {r.quad64:.7f} & {r.mc_1e6:.7f} $\\pm$ {r.mc_ci95:.7f} & "
                 f"{abs(r.diff_16_64):.0e} & {r.t_quad16_us:.0f}\\,µs / {r.t_mc_ms:.0f}\\,ms \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_verify.tex"), "w").write("\n".join(lines).replace("µ", r"$\mu$"))
g = pd.read_csv(os.path.join(OUT, "verify_gk_limit.csv")).groupby("slot").abs_diff.max()
macros["gkAnalytic"] = f"{g.loc[2]:.0e}"
macros["gkQuadSlot"] = f"{g.loc[0]:.0e}"

# ---- per-price bench ----
b = pd.read_csv(os.path.join(OUT, "bench_calm.csv"))
def bget(m, p=None):
    r = b[(b.method == m) & ((b.param == p) if p is not None else True)].iloc[0]
    return r
lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Pricer (calm domain states) & $\mu$s / price & RMSE & max abs.\ error \\", r"\midrule"]
names = {"mc": "Nested MC, $N$ =", "cvmc": "MC + geometric CV, $N$ =", "quad": "Conditional quadrature, $n^2$, $n$ ="}
for _, r in b.iterrows():
    if r.method in names:
        lab = f"{names[r.method]} {int(r.param)}"
    elif r.method == "nn_scalar":
        lab = "MLP, scalar, double"
    elif r.method == "nn_batch":
        lab = "MLP, batched, float32"
    else:
        lab = "Garman--Kohlhagen vanilla (for scale)"
    lines.append(f"{lab} & {r.us_per_price:.2f} & {r.rmse:.1e} & {r.max_abs_err:.1e} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_bench.tex"), "w").write("\n".join(lines))
macros["usNN"] = f"{bget('nn_batch').us_per_price:.1f}"
macros["usNNscalar"] = f"{bget('nn_scalar').us_per_price:.1f}"
macros["rmseNN"] = f"{bget('nn_batch').rmse:.1e}"
macros["usQuadSix"] = f"{bget('quad', 6).us_per_price:.1f}"
macros["usQuadEight"] = f"{bget('quad', 8).us_per_price:.1f}"
macros["rmseQuadEight"] = f"{bget('quad', 8).rmse:.1e}"
macros["usMcFourK"] = f"{bget('mc', 4000).us_per_price:.0f}"
macros["rmseMcFourK"] = f"{bget('mc', 4000).rmse:.1e}"
macros["usGK"] = f"{bget('gk_vanilla').us_per_price*1000:.0f}"

# ---- base exposure table (mean over seeds) ----
ref = row("base", "reference", 64)
macros.update({"CVAref": fmt(ref.CVA, 0), "EEPEref": fmt(ref.EEPE, 0), "PFEref": fmt(ref.maxPFE / 1e6, 2),
               "tRef": f"{ref.time_s:.1f}", "nSeeds": str(int(ref.n_seeds))})
order = [("quad", 6), ("quad", 8), ("quad", 12), ("quad", 16), ("cvmc", 64), ("cvmc", 250), ("cvmc", 1000),
         ("mc", 250), ("mc", 1000), ("mc", 4000), ("mc", 16000), ("nn_calm", 0), ("nn_wide", 0), ("hybrid_calm", 16),
         ("hybrid_wide", 16)]
lab = {"quad": "Quadrature $n$={}", "cvmc": "MC+CV $N$={}", "mc": "Nested MC $N$={}", "nn_calm": "MLP calm",
       "nn_wide": "MLP wide", "hybrid_calm": "Hybrid calm", "hybrid_wide": "Hybrid wide"}


def exposure_table(sc, fname):
    ref = row(sc, "reference", 64)
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Method & time (s) & speed-up & $\Delta$CVA (USD) & $\Delta$peak PFE95 (USD) & $\Delta$EEPE (USD) \\", r"\midrule",
         f"Reference (quadrature $64^2$) & {ref.time_s:.2f} & 1 & {fmt(ref.CVA,0)} & {fmt(ref.maxPFE,0)} & {fmt(ref.EEPE,0)} \\\\",
         r"\midrule"]
    for m, p in order:
        r = row(sc, m, p)
        name = lab[m].format(p)
        if m.startswith("hybrid"):
            name += f" ({100*r.fallback:.1f}\\% f.b.)"
        L.append(f"{name} & {r.time_s:.2f} & {ref.time_s/r.time_s:.0f} & {r.err_CVA:+.2f} $\\pm$ {r.se_CVA:.2f} & "
                 f"{r.err_maxPFE:+,.0f} $\\pm$ {r.se_maxPFE:,.0f} & {r.err_EEPE:+,.1f} $\\pm$ {r.se_EEPE:,.1f} \\\\".replace(",", r"\,"))
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, fname), "w").write("\n".join(L))


exposure_table("base", "tab_base.tex")
exposure_table("joint", "tab_joint.tex")
for key, (m, p) in {"QuadSix": ("quad", 6), "QuadEight": ("quad", 8), "QuadTwelve": ("quad", 12), "CvmcTwoFifty": ("cvmc", 250),
                    "McTwoFifty": ("mc", 250), "McOneK": ("mc", 1000), "McFourK": ("mc", 4000), "NNcalm": ("nn_calm", 0),
                    "NNwide": ("nn_wide", 0)}.items():
    r = row("base", m, p)
    macros["t" + key] = f"{r.time_s:.2f}"
    macros["eCVA" + key] = f"{abs(r.err_CVA):.2f}"
    macros["ePFE" + key] = fmt(abs(r.err_maxPFE), 0)
    macros["eEEPE" + key] = fmt(abs(r.err_EEPE), 1)
    macros["rCVA" + key] = f"{100*abs(r.err_CVA)/ref.CVA:.3f}"
    macros["speed" + key] = f"{ref.time_s/r.time_s:.0f}"
nn = row("base", "nn_calm", 0)
macros["nnVsMcFourK"] = f"{row('base','mc',4000).time_s/nn.time_s:.0f}"
macros["nnVsQuadEight"] = f"{row('base','quad',8).time_s/nn.time_s:.1f}"
macros["nnVsQuadSix"] = f"{row('base','quad',6).time_s/nn.time_s:.1f}"
macros["rPFENNcalm"] = f"{100*abs(nn.err_maxPFE)/ref.maxPFE:.3f}"
macros["seCVANNcalm"] = f"{nn.se_CVA:.2f}"

# ---- stress table ----
T = xp.stress_table(OUT)
names = {"base": "Base", "spot_only": "Spots only", "fx_stress": "FX (spots+vols+corr.)", "spread_only": "Spread only",
         "joint": "Joint"}
L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
     r" & Ref.\ CVA & \multicolumn{2}{c}{MLP calm} & \multicolumn{2}{c}{Hybrid calm} & MLP wide & Hybrid wide \\",
     r"Scenario & (USD) & $\Delta$CVA & time & f.b.\ / $\Delta$CVA & time & $\Delta$CVA & f.b.\ / $\Delta$CVA \\", r"\midrule"]
for sc in ["base", "spot_only", "fx_stress", "spread_only", "joint"]:
    t = T[T.scenario == sc].set_index("method")
    L.append(f"{names[sc]} & {fmt(t.loc['reference'].CVA_kusd*1e3,0)} & {t.loc['nn_calm'].err_CVA_usd:+.1f} & {t.loc['nn_calm'].time_s:.2f}\\,s & "
             f"{t.loc['hybrid_calm']['fallback_%']:.1f}\\% / {t.loc['hybrid_calm'].err_CVA_usd:+.2f} & {t.loc['hybrid_calm'].time_s:.2f}\\,s & "
             f"{t.loc['nn_wide'].err_CVA_usd:+.1f} & {t.loc['hybrid_wide']['fallback_%']:.1f}\\% / {t.loc['hybrid_wide'].err_CVA_usd:+.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_stress.tex"), "w").write("\n".join(L))
t = T.set_index(["scenario", "method"])
macros["CVAjoint"] = fmt(t.loc[("joint", "reference")].CVA_kusd * 1e3, 0)
macros["CVAspread"] = fmt(t.loc[("spread_only", "reference")].CVA_kusd * 1e3, 0)
macros["CVAfx"] = fmt(t.loc[("fx_stress", "reference")].CVA_kusd * 1e3, 0)
macros["CVAspot"] = fmt(t.loc[("spot_only", "reference")].CVA_kusd * 1e3, 0)
macros["eCVAjointNNcalm"] = f"{abs(t.loc[('joint','nn_calm')].err_CVA_usd):.0f}"
macros["rCVAjointNNcalm"] = f"{100*abs(t.loc[('joint','nn_calm')].err_CVA_usd)/(t.loc[('joint','reference')].CVA_kusd*1e3):.1f}"
macros["eCVAjointNNwide"] = f"{abs(t.loc[('joint','nn_wide')].err_CVA_usd):.0f}"
macros["rCVAjointNNwide"] = f"{100*abs(t.loc[('joint','nn_wide')].err_CVA_usd)/(t.loc[('joint','reference')].CVA_kusd*1e3):.2f}"
macros["tJointHybCalm"] = f"{t.loc[('joint','hybrid_calm')].time_s:.2f}"
macros["tJointNNcalm"] = f"{t.loc[('joint','nn_calm')].time_s:.2f}"
macros["fbSpotCalm"] = f"{t.loc[('spot_only','hybrid_calm')]['fallback_%']:.1f}"
macros["fbSpotWide"] = f"{t.loc[('spot_only','hybrid_wide')]['fallback_%']:.1f}"
macros["fbBaseWide"] = f"{t.loc[('base','hybrid_wide')]['fallback_%']:.1f}"
macros["eCVAspotNNcalm"] = f"{abs(t.loc[('spot_only','nn_calm')].err_CVA_usd):.1f}"
macros["eCVAspotHybCalm"] = f"{abs(t.loc[('spot_only','hybrid_calm')].err_CVA_usd):.1f}"

# ---- training / amortisation ----
meta = pd.concat([pd.read_csv(os.path.join(OUT, f"train_meta_{d}.csv")) for d in ["calm", "wide"]]).set_index("domain")
macros["tGen"] = f"{meta.loc['calm'].t_gen_s:.0f}"
macros["tFit"] = f"{meta.loc['calm'].t_fit_s:.0f}"
macros["tTrain"] = f"{meta.loc['calm'].t_gen_s + meta.loc['calm'].t_fit_s:.0f}"
macros["valRMSEcalm"] = f"{meta.loc['calm'].val_rmse:.1e}"
macros["valRMSEwide"] = f"{meta.loc['wide'].val_rmse:.1e}"
macros["nParams"] = f"{int(meta.loc['calm'].n_params):,}".replace(",", r"\,")
be = xp.breakeven(OUT)
be_c = be[be.network == "calm"].set_index("competitor")
for key, comp in {"QuadEight": "quad 8", "QuadSix": "quad 6", "McFourK": "mc 4000", "CvmcTwoFifty": "cvmc 250"}.items():
    x = be_c.loc[comp].breakeven_runs
    macros["be" + key] = "never" if not np.isfinite(x) else f"{x:,.0f}".replace(",", r"\,")

# ---- deltas ----
d = pd.read_csv(os.path.join(OUT, "deltas_calm.csv"))
macros["deltaRMSE"] = f"{np.sqrt(np.mean((d.delta_nn-d.delta_ref)**2)):.1e}"

# ---- Jensen ----
J = S[(S.scenario == "base") & (S.method == "mc")].set_index("param")
macros["jensenTwoFifty"] = f"{J.loc[250].err_EEPE:+.0f}"
macros["jensenOneK"] = f"{J.loc[1000].err_EEPE:+.0f}"
macros["jensenFourK"] = f"{J.loc[4000].err_EEPE:+.0f}"

# ---- copula V2 ----
c = pd.read_csv(os.path.join(OUT, "copula.csv"))
def cdiff(reg, K, nu):
    h = c[(c.regime == reg) & (np.isclose(c.K, K))]
    return 1e4 * (h[h.nu == nu].price.iloc[0] - h[h.nu == 0].price.iloc[0])
macros["copBaseATM"] = f"{cdiff('base', 1.0, 3):.1f}"
macros["copStressATM"] = f"{cdiff('stress', 1.0, 3):.1f}"

with open(os.path.join(GEN, "macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(macros)} macros written")

# =============================== V2 additions ======================================
import json
df_all = xp.load_methods(OUT)


def write(name, lines):
    open(os.path.join(GEN, name), "w").write("\n".join(lines))


# ---- training-seed variability (base) ----
st = xp.seeds_table(OUT)
lab = {"nn_calm": "MLP calm, training seed 1", "nn_calm_seed2": "MLP calm, training seed 2", "nn_calm_seed3": "MLP calm, training seed 3",
       "quad 8": "Quadrature $8^2$", "cvmc 250": "MC+CV $N$=250", "mc 1000": "Nested MC $N$=1000"}
L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Method & $\Delta$CVA (USD) & sd over outer seeds & $\Delta$peak PFE95 (USD) & $\Delta$EEPE (USD) \\", r"\midrule"]
for _, r in st.iterrows():
    L.append(f"{lab[r.method]} & {r['CVA err mean (USD)']:+.2f} & {r['CVA err sd over outer seeds']:.2f} & {r['peak PFE err mean (USD)']:+,.0f} & {r['EEPE err mean (USD)']:+,.1f} \\\\".replace(",", r"\,"))
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_seeds.tex", L)
macros["seedCVAmin"] = f"{st[st.method.str.startswith('nn')]['CVA err mean (USD)'].min():+.1f}"
macros["seedCVAmax"] = f"{st[st.method.str.startswith('nn')]['CVA err mean (USD)'].max():+.1f}"

# ---- time to tolerance, 3 currencies ----
meta = pd.read_csv(os.path.join(OUT, "train_meta_calm.csv")).iloc[0]


def tol_table(sc, fname):
    b = df_all[df_all.scenario == sc]
    t = xp.time_to_tolerance(b, xp.families_3d())
    L = [r"\begin{tabular}{lll r}", r"\toprule", r"Tolerance & Family & Cheapest setting meeting it (worst seed) & time (s) \\", r"\midrule"]
    for _, r in t.iterrows():
        tm = "--" if np.isnan(r.time_s) else f"{r.time_s:.2f}"
        L.append(f"{r.tolerance.replace('%', chr(92)+'%')} & {r.family} & {r['cheapest setting'].replace('_', chr(92)+'_')} & {tm} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fname, L)
    return t


tb = tol_table("base", "tab_tol_base.tex")
macros["tTrainCalm"] = f"{meta.t_gen_s + meta.t_fit_s:.0f}"

# ---- ECB calibration ----
cal = json.load(open(os.path.join(OUT, "ecb_calibration.json")))
p3 = ["EURUSD", "GBPUSD", "AUDUSD"]
L = [r"\begin{tabular}{lrr}", r"\toprule",
     f"& {cal['calm']['start']} -- {cal['calm']['end']} & {cal['stress']['start']} -- {cal['stress']['end']} \\\\",
     f"Daily log-returns & {cal['calm']['n_returns']} & {cal['stress']['n_returns']} \\\\", r"\midrule"]
for i, p in enumerate(p3):
    c, s = cal["calm"], cal["stress"]
    L.append(f"Vol {p} & {100*c['vol'][p]:.1f}\\% [{100*c['vol_ci90'][p][0]:.1f}, {100*c['vol_ci90'][p][1]:.1f}] & "
             f"{100*s['vol'][p]:.1f}\\% [{100*s['vol_ci90'][p][0]:.1f}, {100*s['vol_ci90'][p][1]:.1f}] \\\\")
for k, (i, j, nm) in enumerate([(0, 1, "EUR--GBP"), (0, 2, "EUR--AUD"), (1, 2, "GBP--AUD")]):
    c, s = cal["calm"], cal["stress"]
    L.append(f"Corr.\\ {nm} & {c['corr'][i][j]:.2f} [{c['corr_ci90'][k][0]:.2f}, {c['corr_ci90'][k][1]:.2f}] & "
             f"{s['corr'][i][j]:.2f} [{s['corr_ci90'][k][0]:.2f}, {s['corr_ci90'][k][1]:.2f}] \\\\")
sh = cal["stress_spot_shock"]
L.append(r"\midrule")
L.append(f"Spot move to {sh['date']} & & EUR {100*(sh['shock']['EURUSD']-1):+.1f}\\%, GBP {100*(sh['shock']['GBPUSD']-1):+.1f}\\%, AUD {100*(sh['shock']['AUDUSD']-1):+.1f}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_ecb.tex", L)
macros["shockDate"] = sh["date"]

# ---- historical stress ----
H = xp.hist_table(OUT)
names = {"hist_base": "Calm 2019", "hist_spot": "Spots only (23/03/2020)", "hist_fx": "FX Feb--Apr 2020", "hist_spread": "Spread only ($\\times2.5$)", "hist_joint": "Joint"}
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & Ref.\ CVA & MLP calm & \multicolumn{2}{c}{Hybrid calm} & MLP wide & Hybrid wide \\",
     r"Scenario & (USD) & $\Delta$CVA (\%) & f.b. & $\Delta$CVA (\%) & $\Delta$CVA (\%) & f.b.\ / $\Delta$CVA (\%) \\", r"\midrule"]
for sc in names:
    t = H[H.scenario == sc].set_index("method")
    if t.empty:
        continue
    L.append(f"{names[sc]} & {fmt(t.loc['quad']['ref CVA'],0)} & {t.loc['nn_calm']['rel err CVA %']:+.2f} & {t.loc['hybrid_calm']['fallback_%']:.1f}\\% & "
             f"{t.loc['hybrid_calm']['rel err CVA %']:+.3f} & {t.loc['nn_wide']['rel err CVA %']:+.2f} & {t.loc['hybrid_wide']['fallback_%']:.1f}\\% / {t.loc['hybrid_wide']['rel err CVA %']:+.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_hist.tex", L)
h = H.set_index(["scenario", "method"])
macros["hjCVA"] = fmt(h.loc[("hist_joint", "quad")]["ref CVA"], 0)
macros["hbCVA"] = fmt(h.loc[("hist_base", "quad")]["ref CVA"], 0)
macros["hjNNcalm"] = f"{abs(h.loc[('hist_joint','nn_calm')]['rel err CVA %']):.2f}"
macros["hfxNNcalm"] = f"{abs(h.loc[('hist_fx','nn_calm')]['rel err CVA %']):.2f}"
macros["hjNNwide"] = f"{abs(h.loc[('hist_joint','nn_wide')]['rel err CVA %']):.2f}"
macros["hjHybTime"] = f"{h.loc[('hist_joint','hybrid_calm')].time_s:.2f}"
macros["hjNNTime"] = f"{h.loc[('hist_joint','nn_calm')].time_s:.2f}"
macros["hsFBcalm"] = f"{h.loc[('hist_spot','hybrid_calm')]['fallback_%']:.1f}"
macros["hbFBcalm"] = f"{h.loc[('hist_base','hybrid_calm')]['fallback_%']:.1f}"
tj = xp.time_to_tolerance(df_all[df_all.scenario == "hist_joint"], xp.families_3d())
tol_table("hist_joint", "tab_tol_histjoint.tex")

# ---- dimension study ----
T = xp.nd_tolerance_table(OUT)
tc = xp.nd_train_costs(OUT)
L = [r"\begin{tabular}{rllrr}", r"\toprule", r"$n$ & Tolerance & Family: cheapest setting (worst of 3 seeds) & time (s) & training (s) \\", r"\midrule"]
for _, r in T.iterrows():
    tm = "--" if np.isnan(r.time_s) else f"{r.time_s:.3f}"
    tr = "" if (np.isnan(r.training_s) or r.training_s == 0) else f"{r.training_s:.0f}"
    L.append(f"{r.n} & {r.tolerance.replace('%', chr(92)+'%')} & {r.family}: {r['cheapest setting'].replace('_', chr(92)+'_')} & {tm} & {tr} \\\\")
    if r.family == "MLP" and r.tolerance == "0.1%":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_nd_tol.tex", L)
d = xp.load_nd(OUT)
L = [r"\begin{tabular}{rrrrrr}", r"\toprule", r"$n$ & Ref.\ CVA (USD) & Ref.\ peak PFE95 (USD) & Ref.\ EEPE (USD) & Ref.\ time (s) & MLP val.\ RMSE (100k / 300k / 1M) \\", r"\midrule"]
for n in sorted(d.n.unique()):
    r = d[(d.n == n) & (d.method == "reference")].mean(numeric_only=True)
    v = tc[tc.n == n].set_index("tag").val_rmse
    L.append(f"{n} & {fmt(r.CVA,0)} & {fmt(r.maxPFE,0)} & {fmt(r.EEPE,0)} & {r.time_s:.1f} & " + " / ".join(f"{v.get(t, np.nan):.1e}" for t in ["100k", "300k", "1m"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_nd_ref.tex", L)
rc = xp.nd_refcheck(OUT)
macros["refcheckMax"] = f"{rc[(rc.method=='rqmc_cv') & (rc.N==65536)]['max |mean - best|'].max():.0e}"
env = open(os.path.join(OUT, "environment.txt")).read() if os.path.exists(os.path.join(OUT, "environment.txt")) else ""

with open(os.path.join(GEN, "macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(macros)} macros written (with V2)")

# ---- crossover summary ----
X = xp.nd_crossover(OUT)
L = [r"\begin{tabular}{rlllrrrr}", r"\toprule",
     r"$n$ & Tol. & Best classical & MLP & $t_{\rm cl}$ (s) & $t_{\rm MLP}$ (s) & speed-up & break-even runs \\", r"\midrule"]
for _, r in X.iterrows():
    be = "never" if not np.isfinite(r["break-even runs"]) else f"{r['break-even runs']:,.0f}".replace(",", r"\,")
    L.append(f"{r.n} & {r.tolerance.replace('%', chr(92)+'%')} & {r['best classical'].replace('_', chr(92)+'_')} & {r.MLP.replace('_', chr(92)+'_')} & "
             f"{r['t classical (s)']:.3f} & {r['t MLP (s)']:.3f} & {r['speed-up of MLP']:.2f} & {be} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_nd_cross.tex", L)
for _, r in X.iterrows():
    key = f"n{['','','','Three','','Five','','','','','Ten'][int(r.n)]}{'One' if r.tolerance == '1%' else 'Tenth'}"
    macros["sp" + key] = f"{r['speed-up of MLP']:.1f}"
    macros["be" + key] = "never" if not np.isfinite(r["break-even runs"]) else f"{r['break-even runs']:,.0f}".replace(",", r"\,")
    macros["cl" + key] = r["best classical"].replace("_", r"\_")
with open(os.path.join(GEN, "macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---- margin of the n=10 network at 0.1% (worst seed, each metric) ----
_all = xp.load_nd(OUT); d10 = _all[_all.n == 10] if len(_all) else None
if d10 is not None:
    ref = d10[d10.method == "reference"].mean(numeric_only=True)
    g = d10[d10.method == "nn_100k"]
    worst = max((g["err_" + m].abs() / abs(ref[m])).max() for m in ["CVA", "maxPFE", "EEPE"])
    macros["nnTenWorst"] = f"{100*worst:.3f}"
    with open(os.path.join(GEN, "macros.tex"), "w") as f:
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
