"""
Stage 03b. Backtest of the two counterfactual emission scorers on measured hour-to-hour changes.

Station re-dispatch is scored by unit input-output curves and by the digital twin (stage 03). Both scorers
estimate how a unit's carbon dioxide changes when its load changes. This stage checks that estimate against
what the monitors recorded: for consecutive normal-operation hours of the same unit in 2023-2025, on the same
sampled days as stage 03, the measured change in CO2 mass is compared with the change predicted by
(i) the unit curve fitted on 2022 and (ii) the digital twin trained on 2016-2022, each from measured inputs only.
Station-level changes sum the paired units of a station-hour. Reallocation hours are station-hours whose
summed load change is small relative to the summed absolute unit changes, the situation re-dispatch creates.
A naive scorer that predicts no change is the reference.
"""
import os
import json
import time
import pickle
import importlib.util
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
try:
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass
warnings.filterwarnings("ignore")

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT_RESULTS = ROOT / "results" / "ci_si1"
OUT_LOGS = ROOT / "logs" / "ci_si1"
MODEL_DIR = Path(os.environ.get("CI_SI1_BT_MODEL_DIR", str(OUT_RESULTS / "models")))
YEARS_SQL = os.environ.get("CI_SI1_BT_YEARS", "r.year BETWEEN 2023 AND 2025")
SMOKE = os.environ.get("CI_SI1_BT_SMOKE") == "1"
REALLOC_SHARE = 0.25
REALLOC_MIN_MW = 10.0
N_BOOT = 1000

spec = importlib.util.spec_from_file_location("st03", ROOT / "pipeline_ci_si1" / "03_pillar2_potential_game_morl_dispatch.py")
st03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st03)


def slope(y, x):
    den = float(np.sum(x * x))
    return float(np.sum(x * y) / den) if den > 0 else np.nan


def summarize(level, dE, dC, dT, blocks):
    eC, eT, eN = np.abs(dE - dC), np.abs(dE - dT), np.abs(dE)
    _, code = np.unique(blocks, return_inverse=True)
    nb = int(code.max() + 1)
    sC = np.bincount(code, weights=eC, minlength=nb)
    sT = np.bincount(code, weights=eT, minlength=nb)
    cnt = np.bincount(code, minlength=nb).astype(float)
    idx = np.random.default_rng(42).integers(0, nb, size=(N_BOOT, nb))
    diff = []
    for b in idx:
        c = cnt[b].sum()
        diff.append(100.0 * (sC[b].sum() - sT[b].sum()) / max(sC[b].sum(), 1e-9) if c > 0 else np.nan)
    diff = np.asarray(diff)
    try:
        _, pw = stats.wilcoxon(sC / np.maximum(cnt, 1) - sT / np.maximum(cnt, 1))
    except Exception:
        pw = np.nan
    return {"level": level, "n_pairs": int(len(dE)), "n_blocks": nb,
            "mae_curve_t": float(eC.mean()), "mae_twin_t": float(eT.mean()), "mae_no_change_t": float(eN.mean()),
            "twin_error_reduction_vs_curve_pct": float(100.0 * (eC.mean() - eT.mean()) / eC.mean()),
            "twin_error_reduction_ci95_low": float(np.nanpercentile(diff, 2.5)),
            "twin_error_reduction_ci95_high": float(np.nanpercentile(diff, 97.5)),
            "wilcoxon_p_station_days": float(pw),
            "slope_measured_on_curve": slope(dE, dC), "slope_measured_on_twin": slope(dE, dT),
            "corr_curve": float(np.corrcoef(dE, dC)[0, 1]), "corr_twin": float(np.corrcoef(dE, dT)[0, 1]),
            "sum_abs_measured_t": float(np.abs(dE).sum()), "sum_abs_curve_t": float(np.abs(dC).sum()),
            "sum_abs_twin_t": float(np.abs(dT).sum())}


def main():
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads TO 6;")
    con.execute("SET memory_limit = '6GB';")
    curves = st03.fit_unit_curves(con, "year = 2022")
    df = st03.load_rows(con, YEARS_SQL)
    df, arr = st03.prepare(df, curves)
    print(f"[Stage 03b] {len(df):,} unit-hours loaded ({time.time() - t0:.0f}s)", flush=True)
    with open(MODEL_DIR / "twin_split2.pkl", "rb") as f:
        twin = pickle.load(f)
    cache = {}
    G = arr["Gobs"]
    st03.twin_counterfactual(df, G, arr["Gobs_prev"], np.ones(len(df), dtype=np.int8), twin, cache)
    T = cache["obs"]
    print(f"[Stage 03b] twin predictions done ({time.time() - t0:.0f}s)", flush=True)

    d = pd.DataFrame({"plant": df["plant_id_epa"].to_numpy(), "unit": df["unit_key"].to_numpy(),
                      "hour": df["hour_index"].to_numpy(), "E": df["target_tonnes_co2"].to_numpy(float),
                      "G": G, "T": T, "b": arr["cb"], "c": arr["cc"], "ok": arr["redisp"],
                      "tech": df["technology"].to_numpy()})
    d = d.sort_values(["unit", "hour"]).reset_index(drop=True)
    same = (d["unit"].to_numpy()[1:] == d["unit"].to_numpy()[:-1]) & (np.diff(d["hour"].to_numpy()) == 1)
    both = (d["ok"].to_numpy()[1:] == 1) & (d["ok"].to_numpy()[:-1] == 1)
    i = np.flatnonzero(same & both) + 1
    j = i - 1
    Gi, Gj = d["G"].to_numpy()[i], d["G"].to_numpy()[j]
    b, c = d["b"].to_numpy()[i], d["c"].to_numpy()[i]
    pairs = pd.DataFrame({"plant": d["plant"].to_numpy()[i], "hour": d["hour"].to_numpy()[i],
                          "dG": Gi - Gj, "dE": d["E"].to_numpy()[i] - d["E"].to_numpy()[j],
                          "dC": b * (Gi - Gj) + c * (Gi ** 2 - Gj ** 2),
                          "dT": d["T"].to_numpy()[i] - d["T"].to_numpy()[j], "tech": d["tech"].to_numpy()[i]})
    pairs = pairs[np.isfinite(pairs[["dE", "dC", "dT"]]).all(axis=1)]
    pairs["block"] = pairs["plant"].astype(np.int64) * 100_000 + pairs["hour"].astype(np.int64) // 24
    rows = [summarize("Unit-hours", pairs["dE"].to_numpy(), pairs["dC"].to_numpy(), pairs["dT"].to_numpy(),
                      pairs["block"].to_numpy())]
    moved = pairs[np.abs(pairs["dG"]) >= 1.0]
    rows.append(summarize("Unit-hours with a load change of 1 MW or more", moved["dE"].to_numpy(), moved["dC"].to_numpy(),
                          moved["dT"].to_numpy(), moved["block"].to_numpy()))
    st = pairs.assign(adG=np.abs(pairs["dG"]), n=1).groupby(["plant", "hour"]).agg(
        dE=("dE", "sum"), dC=("dC", "sum"), dT=("dT", "sum"), dG=("dG", "sum"), adG=("adG", "sum"), n=("n", "sum"),
        block=("block", "first")).reset_index()
    multi = st[st["n"] >= 2]
    rows.append(summarize("Station-hours with two or more paired units", multi["dE"].to_numpy(), multi["dC"].to_numpy(),
                          multi["dT"].to_numpy(), multi["block"].to_numpy()))
    re = multi[(multi["adG"] >= REALLOC_MIN_MW) & (np.abs(multi["dG"]) <= REALLOC_SHARE * multi["adG"])]
    rows.append(summarize("Reallocation station-hours", re["dE"].to_numpy(), re["dC"].to_numpy(), re["dT"].to_numpy(),
                          re["block"].to_numpy()))
    out = pd.DataFrame(rows)

    # binned measured-against-predicted changes for the figure, and a technology breakdown
    bin_rows = []
    for level, frame in [("Unit-hours with a load change of 1 MW or more", moved), ("Reallocation station-hours", re)]:
        for scorer, col in [("Unit curves", "dC"), ("Digital twin", "dT")]:
            q = pd.qcut(frame[col].rank(method="first"), 20, labels=False)
            g = frame.groupby(q).agg(pred_mean=(col, "mean"), meas_mean=("dE", "mean"), n=("dE", "size")).reset_index()
            for _, r in g.iterrows():
                bin_rows.append({"level": level, "scorer": scorer, "bin": int(r.iloc[0]), "pred_mean_t": float(r["pred_mean"]),
                                 "meas_mean_t": float(r["meas_mean"]), "n": int(r["n"])})
    tech_rows = [summarize(f"Unit-hours, {t}", g["dE"].to_numpy(), g["dC"].to_numpy(), g["dT"].to_numpy(),
                           g["block"].to_numpy()) | {"technology": t} for t, g in moved.groupby("tech")]
    if SMOKE:
        print(out.to_string(), flush=True)
        return
    out.to_csv(OUT_RESULTS / "table_T4g_scorer_backtest_measured_changes.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(OUT_RESULTS / "table_T4h_scorer_backtest_bins.csv", index=False)
    pd.DataFrame(tech_rows).to_csv(OUT_RESULTS / "table_T4i_scorer_backtest_by_technology.csv", index=False)
    log = {"stage": "03b_scorer_backtest", "years": "2023-2025", "curve_year": 2022, "twin": "twin_split2.pkl",
           "realloc_rule": {"min_sum_abs_unit_change_mw": REALLOC_MIN_MW, "max_net_to_gross_change": REALLOC_SHARE},
           "n_boot": N_BOOT, "rows": rows, "elapsed_seconds": round(time.time() - t0, 1)}
    with open(OUT_LOGS / "03b_scorer_backtest.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(out.to_string(), flush=True)
    print(f"[Stage 03b] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
