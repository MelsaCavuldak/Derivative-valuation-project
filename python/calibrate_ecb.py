"""Historical calibration from ECB euro foreign-exchange reference rates.

What is calibrated (and what is not)
------------------------------------
* REALISED volatilities and HISTORICAL correlations of daily log-returns of
  XXXUSD pairs, on two windows of identical calendar length:
      calm   : 2019-02-24 .. 2019-04-30
      stress : 2020-02-24 .. 2020-04-30   (Covid-19 market turmoil)
  This is a historical calibration, NOT an implied (option-market) calibration.
* The spot shock of the stress scenario is the move of each pair between the
  window start and the date on which the equally weighted EUR/GBP/AUD basket
  reached its minimum (a single, coherent historical date).
* Rates and the credit spread are NOT calibrated here (they keep the values of
  the synthetic configuration; the spread widening stays an assumption).

Data
----
ECB reference rates are quoted as units of currency per 1 EUR, one rate per
currency and business day, all set at the same time of day (the ECB publishes them
for information purposes). USD per unit of XXX is obtained by triangulation:
    XXXUSD = (USD per EUR) / (XXX per EUR),  EURUSD = USD per EUR.
Sources tried in order: the ECB Data Portal API (data-api.ecb.europa.eu) and the
ECB historical file (www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip).
A local CSV can be given instead (either format).

Usage
-----
    python python/calibrate_ecb.py                   # download, write configs
    python python/calibrate_ecb.py --csv rates.csv   # offline, local file
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

CCYS = ["USD", "GBP", "AUD", "JPY", "CHF", "CAD", "NZD", "SEK", "NOK", "SGD"]
PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "JPYUSD", "CHFUSD", "CADUSD", "NZDUSD", "SEKUSD", "NOKUSD", "SGDUSD"]
WINDOWS = {"calm": ("2019-02-24", "2019-04-30"), "stress": ("2020-02-24", "2020-04-30")}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------- loading ----
def _from_api(start="2018-12-01", end="2020-06-30") -> pd.DataFrame:
    key = "D." + "+".join(CCYS) + ".EUR.SP00.A"
    url = (f"https://data-api.ecb.europa.eu/service/data/EXR/{key}"
           f"?startPeriod={start}&endPeriod={end}&format=csvdata")
    with urllib.request.urlopen(url, timeout=60) as r:
        raw = pd.read_csv(io.BytesIO(r.read()))
    return parse_api_csv(raw)


def parse_api_csv(raw: pd.DataFrame) -> pd.DataFrame:
    """ECB Data Portal 'csvdata': one row per (series, date) with CURRENCY, TIME_PERIOD, OBS_VALUE."""
    wide = raw.pivot_table(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def _from_hist_zip() -> pd.DataFrame:
    url = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
    with urllib.request.urlopen(url, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    return parse_hist_csv(pd.read_csv(z.open(z.namelist()[0]), na_values=["N/A"]))


def parse_hist_csv(raw: pd.DataFrame) -> pd.DataFrame:
    """ECB 'eurofxref-hist.csv': one row per date, one column per currency (units per EUR)."""
    raw = raw.loc[:, [c for c in raw.columns if not str(c).startswith("Unnamed")]]
    raw["Date"] = pd.to_datetime(raw["Date"])
    return raw.set_index("Date").sort_index()


def load_rates(csv: str | None = None) -> tuple[pd.DataFrame, str]:
    if csv:
        raw = pd.read_csv(csv, na_values=["N/A", "."])
        return (parse_api_csv(raw) if "OBS_VALUE" in raw.columns else parse_hist_csv(raw)), f"local file {csv}"
    errors = []
    for f, name in [(_from_api, "ECB Data Portal API"), (_from_hist_zip, "ECB eurofxref-hist.zip")]:
        try:
            return f(), name
        except Exception as e:  # noqa: BLE001 - report and try the next source
            errors.append(f"{name}: {e}")
    raise RuntimeError("no ECB source reachable:\n  " + "\n  ".join(errors))


# ------------------------------------------------------------ calibration ----
def usd_pairs(per_eur: pd.DataFrame) -> pd.DataFrame:
    px = pd.DataFrame(index=per_eur.index)
    px["EURUSD"] = per_eur["USD"]
    for c in CCYS[1:]:
        px[c + "USD"] = per_eur["USD"] / per_eur[c]
    return px.dropna()


def window_stats(px: pd.DataFrame, start: str, end: str, pairs: list[str], n_boot: int = 2000, seed: int = 0) -> dict:
    w = px.loc[start:end, pairs]
    r = np.log(w).diff().dropna()
    vol = r.std(ddof=1) * np.sqrt(252)
    corr = r.corr()
    # i.i.d. bootstrap over days for 90% intervals (returns are close to uncorrelated in time)
    rng = np.random.default_rng(seed)
    R = r.values
    bv, bc = [], []
    for _ in range(n_boot):
        s = R[rng.integers(0, len(R), len(R))]
        bv.append(s.std(axis=0, ddof=1) * np.sqrt(252))
        bc.append(np.corrcoef(s.T)[np.triu_indices(len(pairs), 1)])
    bv, bc = np.array(bv), np.array(bc)
    iu = np.triu_indices(len(pairs), 1)
    return {"start": str(w.index[0].date()), "end": str(w.index[-1].date()), "n_returns": int(len(r)),
            "vol": vol.to_dict(), "vol_ci90": {p: [float(np.quantile(bv[:, i], .05)), float(np.quantile(bv[:, i], .95))]
                                               for i, p in enumerate(pairs)},
            "corr": corr.values.tolist(), "corr_ci90": [[float(np.quantile(bc[:, k], .05)), float(np.quantile(bc[:, k], .95))]
                                                       for k in range(len(iu[0]))],
            "first": w.iloc[0].to_dict(), "levels": w}


def stress_spot_shock(px: pd.DataFrame, start: str, end: str, pairs=("EURUSD", "GBPUSD", "AUDUSD")) -> dict:
    w = px.loc[start:end, list(pairs)]
    rel = w / w.iloc[0]
    trough = rel.mean(axis=1).idxmin()
    return {"date": str(trough.date()), "shock": rel.loc[trough].to_dict()}


def write_cfg(path: str, header: str, vol, rho, spot_shock=None, spread_bp=120):
    lines = [f"# {header}", "spot = 1.12 1.31 0.70"]
    if spot_shock is not None:
        lines.append("spot_shock = " + " ".join(f"{x:.4f}" for x in spot_shock))
    lines += ["vol  = " + " ".join(f"{v:.4f}" for v in vol), "rd   = 0.015", "rf   = -0.005 0.0075 0.010",
              "rho  = " + " ".join(f"{x:.3f}" for x in rho), f"spread_bp = {spread_bp}", "recovery  = 0.40"]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="local ECB file (API csvdata or eurofxref-hist.csv)")
    ap.add_argument("--out", default=os.path.join(ROOT, "out"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config"))
    a = ap.parse_args()
    per_eur, source = load_rates(a.csv)
    px = usd_pairs(per_eur)
    p3 = PAIRS[:3]
    res = {"source": source, "windows": WINDOWS, "note": "realised vols / historical correlations, not implied"}
    for name, (s, e) in WINDOWS.items():
        st = window_stats(px, s, e, p3)
        res[name] = {k: v for k, v in st.items() if k != "levels"}
    shock = stress_spot_shock(px, *WINDOWS["stress"])
    res["stress_spot_shock"] = shock
    # 10-pair calm calibration for the dimension study
    st10 = window_stats(px, *WINDOWS["calm"], PAIRS, n_boot=200)
    res["calm10"] = {"pairs": PAIRS, "vol": st10["vol"], "corr": st10["corr"], "n_returns": st10["n_returns"]}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "ecb_calibration.json"), "w"), indent=1, default=float)
    px.loc["2019-01-01":"2020-06-30"].to_csv(os.path.join(a.out, "ecb_usd_pairs.csv"))

    def rho3(c):
        return [c[0][1], c[0][2], c[1][2]]
    calm, stress = res["calm"], res["stress"]
    sh = [shock["shock"][p] for p in p3]
    write_cfg(os.path.join(a.config, "hist_base.cfg"),
              f"Historical calm window {calm['start']}..{calm['end']} (ECB reference rates, realised)",
              [calm["vol"][p] for p in p3], rho3(calm["corr"]))
    write_cfg(os.path.join(a.config, "hist_fx.cfg"),
              f"Historical stress window {stress['start']}..{stress['end']} (ECB, realised) + spot move to {shock['date']}",
              [stress["vol"][p] for p in p3], rho3(stress["corr"]), sh)
    write_cfg(os.path.join(a.config, "hist_joint.cfg"),
              f"Historical FX stress ({stress['start']}..{stress['end']}) + proxy spread x2.5 (assumption)",
              [stress["vol"][p] for p in p3], rho3(stress["corr"]), sh, spread_bp=300)
    write_cfg(os.path.join(a.config, "hist_spot.cfg"),
              f"Historical calm FX ({calm['start']}..{calm['end']}) + historical spot move to {shock['date']}",
              [calm["vol"][p] for p in p3], rho3(calm["corr"]), sh)
    write_cfg(os.path.join(a.config, "hist_spread.cfg"),
              f"Historical calm FX ({calm['start']}..{calm['end']}) + proxy spread x2.5 (assumption)",
              [calm["vol"][p] for p in p3], rho3(calm["corr"]), spread_bp=300)
    # n-dimensional market file for the dimension study
    with open(os.path.join(a.config, "hist_market10.txt"), "w") as f:
        f.write("# pairs " + " ".join(PAIRS) + f"\n# realised vols / correlations, window {calm['start']}..{calm['end']}\n")
        f.write(" ".join(f"{st10['vol'][p]:.5f}" for p in PAIRS) + "\n")
        for row in st10["corr"]:
            f.write(" ".join(f"{x:.4f}" for x in row) + "\n")
    print(json.dumps({k: res[k] for k in ["source", "stress_spot_shock"]}, indent=1))
    for name in ["calm", "stress"]:
        print(name, res[name]["start"], res[name]["end"], res[name]["n_returns"], "returns;",
              {p: round(v, 4) for p, v in res[name]["vol"].items()})


if __name__ == "__main__":
    sys.exit(main())
