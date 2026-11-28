"""
Stage 03e. Response-calibrated knee rule (pre-registered in reports/ci_si1_development_log.md, 2026-10-16).

The stage 03 knee rule optimizes unit input-output curves, which stage 03b shows overstate the measured hour-to-hour
response of gas units. Here each unit's curve coefficients b and c are multiplied by a technology factor estimated on
2022 only: the least-squares slope (through the origin) of the measured CO2 change on the curve-predicted change for
consecutive normal-operation unit-hours with a load change of 1 MW or more on the sampled 2022 days, with curves fitted
on 2021. The weight grid is re-traced on 2022 with the calibrated curves, the knee is re-picked by the stage 03 rule,
and the weights are applied unchanged to 2023-2025. Carbon is scored on the original curves and on the hybrid model.

The uncalibrated knee rule is rerun first and must reproduce the stored table_T4 values; otherwise the stage stops.
Outputs (new files only): table_T4o_calibration_factors.csv, table_T4k_calibrated_knee_benchmark.csv,
table_T4l_calibrated_knee_grid.csv, table_T4m_calibrated_knee_plants.csv, table_T4n_dispatch_significance_six.csv.
"""
import importlib.util
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("st03", ROOT / "pipeline_ci_si1" / "03_pillar2_potential_game_morl_dispatch.py")
st03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st03)
import duckdb  # noqa: E402

RES = st03.OUT_RESULTS
KNEE_OLD = "Mode B: Pareto-knee potential game"
KNEE_CAL = "Response-calibrated knee rule"
TECHS = ["coal_steam", "gas_combined_cycle", "gas_combustion_turbine"]


def slope(y, x):
    den = float(np.sum(x * x))
    return float(np.sum(x * y) / den) if den > 0 else np.nan


def calibration_factors(df, arr):
    """Technology slope of measured change on curve-predicted change, consecutive normal-operation hours, |dG| >= 1 MW."""
    d = pd.DataFrame({"unit": df["unit_key"].to_numpy(), "hour": df["hour_index"].to_numpy(),
                      "E": df["target_tonnes_co2"].to_numpy(float), "G": arr["Gobs"], "b": arr["cb"], "c": arr["cc"],
                      "ok": arr["redisp"], "tech": df["technology"].to_numpy()})
    d = d.sort_values(["unit", "hour"]).reset_index(drop=True)
    same = (d["unit"].to_numpy()[1:] == d["unit"].to_numpy()[:-1]) & (np.diff(d["hour"].to_numpy()) == 1)
    both = (d["ok"].to_numpy()[1:] == 1) & (d["ok"].to_numpy()[:-1] == 1)
    i = np.flatnonzero(same & both) + 1
    j = i - 1
    Gi, Gj = d["G"].to_numpy()[i], d["G"].to_numpy()[j]
    b, c = d["b"].to_numpy()[i], d["c"].to_numpy()[i]
    p = pd.DataFrame({"dG": Gi - Gj, "dE": d["E"].to_numpy()[i] - d["E"].to_numpy()[j],
                      "dC": b * (Gi - Gj) + c * (Gi ** 2 - Gj ** 2), "tech": d["tech"].to_numpy()[i]})
    p = p[np.isfinite(p[["dE", "dC"]]).all(axis=1) & (np.abs(p["dG"]) >= 1.0)]
    rows = []
    for t in TECHS:
        g = p[p["tech"] == t]
        s = slope(g["dE"].to_numpy(), g["dC"].to_numpy())
        used = s if (s == s and s > 0) else 1.0
        rows.append({"technology": t, "n_pairs": int(len(g)), "slope_measured_on_curve_2022": s, "factor_used": used})
    return pd.DataFrame(rows)


def calibrate(df, arr, factors):
    f = df["technology"].map(factors.set_index("technology")["factor_used"]).fillna(1.0).to_numpy(float)
    out = dict(arr)
    out["cb"] = arr["cb"] * f
    out["cc"] = arr["cc"] * f
    return out


def pick_knee(grid):
    P = grid[["carbon_t", "ramp_mw", "fatigue_mw"]].to_numpy()
    nd = np.array([not np.any(np.all(P <= P[i], axis=1) & np.any(P < P[i], axis=1)) for i in range(len(P))])
    Q = P[nd]
    z = (Q - Q.min(axis=0)) / np.where(np.ptp(Q, axis=0) > 0, np.ptp(Q, axis=0), 1.0)
    k = int(np.argmin(np.linalg.norm(z, axis=1)))
    return tuple(grid[nd].iloc[k][["wR", "wF"]].astype(float))


def score(period, df, arr, arr_game, controllers, twin):
    """Bench and plant rows for the given controllers {name: (wR, wF)}, scored like stage 03."""
    E_obs = df["target_tonnes_co2"].to_numpy(float)
    Gh, Gph, didh = st03.run_method(arr, 0)
    _, h_ramp, h_fat = st03.curve_metrics(arr, Gh, Gph)
    keys = df["plant_id_epa"].to_numpy(np.int64) * 10_000_000 + df["hour_index"].to_numpy(np.int64)
    _, hcode = np.unique(keys, return_inverse=True)
    day_keys = df["plant_id_epa"].to_numpy(np.int64) * 100_000 + df["hour_index"].to_numpy(np.int64) // 24
    _, dcode = np.unique(day_keys, return_inverse=True)
    nd = dcode.max() + 1
    boot = np.random.default_rng(42).integers(0, nd, size=(1000, nd))
    h_E = np.bincount(dcode, weights=E_obs, minlength=nd)
    h_R = np.bincount(dcode, weights=h_ramp, minlength=nd)
    h_F = np.bincount(dcode, weights=h_fat, minlength=nd)
    hist_hour_E = np.bincount(hcode, weights=E_obs)
    hist_hour_R = np.bincount(hcode, weights=h_ramp)
    plants = df["plant_id_epa"].to_numpy()
    bench, prow = [], []
    cache = {}
    for name, (wR, wF, game_arr) in controllers.items():
        Gcf, Gprev, did = st03.run_method(game_arr, 5, wR, wF)
        dE, ramp, fat = st03.curve_metrics(arr, Gcf, Gprev)          # carbon on the original curves
        dT = st03.twin_counterfactual(df, Gcf, Gprev, did, twin, cache)
        Ec, Et = E_obs + dE, E_obs + dT
        d_Ec = np.bincount(dcode, weights=Ec, minlength=nd)
        d_Et = np.bincount(dcode, weights=Et, minlength=nd)
        d_R = np.bincount(dcode, weights=ramp, minlength=nd)
        d_F = np.bincount(dcode, weights=fat, minlength=nd)
        bc = 100 * (h_E[boot].sum(1) - d_Ec[boot].sum(1)) / h_E[boot].sum(1)
        bt = 100 * (h_E[boot].sum(1) - d_Et[boot].sum(1)) / h_E[boot].sum(1)
        br = 100 * (h_R[boot].sum(1) - d_R[boot].sum(1)) / h_R[boot].sum(1)
        bf = 100 * (h_F[boot].sum(1) - d_F[boot].sum(1)) / h_F[boot].sum(1)
        hourE = np.bincount(hcode, weights=Ec)
        hourR = np.bincount(hcode, weights=ramp)
        moved = np.bincount(hcode, weights=did.astype(float)) > 0
        dom = np.mean((hourE[moved] <= hist_hour_E[moved] + 1e-6) & (hourR[moved] <= hist_hour_R[moved] + 1e-6))
        bench.append({"period": period, "controller": name, "n_station_hours_redispatched": int(moved.sum()),
                      "co2_reduction_pct_curve": float(100 * (E_obs.sum() - Ec.sum()) / E_obs.sum()),
                      "co2_reduction_ci95_low_curve": float(np.percentile(bc, 2.5)),
                      "co2_reduction_ci95_high_curve": float(np.percentile(bc, 97.5)),
                      "co2_reduction_pct_twin": float(100 * (E_obs.sum() - Et.sum()) / E_obs.sum()),
                      "co2_reduction_ci95_low_twin": float(np.percentile(bt, 2.5)),
                      "co2_reduction_ci95_high_twin": float(np.percentile(bt, 97.5)),
                      "co2_saved_t_twin": float(E_obs.sum() - Et.sum()),
                      "ramp_mw": float(ramp.sum()), "ramp_reduction_pct": float(100 * (h_ramp.sum() - ramp.sum()) / h_ramp.sum()),
                      "ramp_reduction_ci95_low": float(np.percentile(br, 2.5)), "ramp_reduction_ci95_high": float(np.percentile(br, 97.5)),
                      "fatigue_reduction_pct": float(100 * (h_fat.sum() - fat.sum()) / h_fat.sum()),
                      "fatigue_reduction_ci95_low": float(np.percentile(bf, 2.5)),
                      "fatigue_reduction_ci95_high": float(np.percentile(bf, 97.5)),
                      "weak_dominance_share_of_redispatched_hours": float(dom), "knee_wR": wR, "knee_wF": wF})
        for p in np.unique(plants):
            m = plants == p
            if h_ramp[m].sum() <= 0:
                continue
            prow.append({"period": period, "controller": name, "plant_id_epa": int(p),
                         "co2_reduction_pct_curve": float(100 * (E_obs[m].sum() - Ec[m].sum()) / E_obs[m].sum()),
                         "co2_reduction_pct_twin": float(100 * (E_obs[m].sum() - Et[m].sum()) / E_obs[m].sum()),
                         "ramp_reduction_pct": float(100 * (h_ramp[m].sum() - ramp[m].sum()) / h_ramp[m].sum()),
                         "fatigue_reduction_pct": float(100 * (h_fat[m].sum() - fat[m].sum()) / max(h_fat[m].sum(), 1e-9))})
    return pd.DataFrame(bench), pd.DataFrame(prow)


def main():
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads TO 6;")
    con.execute("SET memory_limit = '6GB';")
    stored = pd.read_csv(RES / "table_T4_pillar2_dispatch_benchmark.csv")
    stored_sig = pd.read_csv(RES / "table_T4d_pillar2_significance_and_sensitivity.csv")

    # ---- 2022: calibration factors (curves fitted on 2021), calibrated grid and knee
    curves22 = st03.fit_unit_curves(con, "year = 2021")
    df22, arr22 = st03.prepare(st03.load_rows(con, "r.year = 2022"), curves22)
    factors = calibration_factors(df22, arr22)
    factors.to_csv(RES / "table_T4o_calibration_factors.csv", index=False)
    print(f"[Stage 03e] 2022 calibration factors ({time.time() - t0:.0f}s)\n{factors.to_string()}", flush=True)
    cal22 = calibrate(df22, arr22, factors)
    E22 = df22["target_tonnes_co2"].to_numpy(float)
    grid = []
    for wR in st03.WR_GRID:
        for wF in st03.WF_GRID:
            Gcf, Gprev, did = st03.run_method(cal22, 5, wR, wF)
            dE, ramp, fat = st03.curve_metrics(cal22, Gcf, Gprev)
            grid.append({"period": "Development 2022", "wR": wR, "wF": wF, "carbon_t": float((E22 + dE).sum()),
                         "ramp_mw": float(ramp.sum()), "fatigue_mw": float(fat.sum())})
    grid = pd.DataFrame(grid)
    knee_cal = pick_knee(grid)
    grid["selected_knee"] = (grid["wR"] == knee_cal[0]) & (grid["wF"] == knee_cal[1])
    grid.to_csv(RES / "table_T4l_calibrated_knee_grid.csv", index=False)
    print(f"[Stage 03e] calibrated knee wR={knee_cal[0]}, wF={knee_cal[1]} ({time.time() - t0:.0f}s)", flush=True)
    knee_old = tuple(stored[stored["controller"] == KNEE_OLD][["knee_wR", "knee_wF"]].iloc[0].astype(float))

    benches, plants = [], []
    for period, year_sql, train_sql, twin_file, df, arr in [
            ("Development 2022", "r.year = 2022", "year = 2021", "twin_split1.pkl", df22, arr22),
            ("Test 2023-2025", "r.year BETWEEN 2023 AND 2025", "year = 2022", "twin_split2.pkl", None, None)]:
        if df is None:
            df, arr = st03.prepare(st03.load_rows(con, year_sql), st03.fit_unit_curves(con, train_sql))
        with open(st03.MODEL_DIR / twin_file, "rb") as f:
            twin = pickle.load(f)
        cal = calibrate(df, arr, factors)
        b, p = score(period, df, arr, cal, {KNEE_OLD: (knee_old[0], knee_old[1], arr),
                                            KNEE_CAL: (knee_cal[0], knee_cal[1], cal)}, twin)
        # reproduction check against the stored stage 03 row
        ref = stored[(stored["period"] == period) & (stored["controller"] == KNEE_OLD)].iloc[0]
        new = b[b["controller"] == KNEE_OLD].iloc[0]
        for col in ["co2_reduction_pct_curve", "co2_reduction_pct_twin", "co2_reduction_ci95_low_twin", "ramp_reduction_pct",
                    "fatigue_reduction_pct", "weak_dominance_share_of_redispatched_hours"]:
            if not np.isclose(ref[col], new[col], rtol=1e-6, atol=1e-6):
                raise SystemExit(f"[Stage 03e] reproduction failed for {period} {col}: stored {ref[col]} new {new[col]}")
        print(f"[Stage 03e] {period}: uncalibrated knee reproduces stored values ({time.time() - t0:.0f}s)", flush=True)
        benches.append(b)
        plants.append(p)
    bench = pd.concat(benches)
    pdf = pd.concat(plants)
    bench.to_csv(RES / "table_T4k_calibrated_knee_benchmark.csv", index=False)
    pdf.to_csv(RES / "table_T4m_calibrated_knee_plants.csv", index=False)

    # ---- station-level Wilcoxon for the calibrated rule; Holm within each metric across all six controllers
    sig = []
    for period in ["Development 2022", "Test 2023-2025"]:
        for metric in ["co2_reduction_pct_curve", "co2_reduction_pct_twin", "ramp_reduction_pct", "fatigue_reduction_pct"]:
            rows = stored_sig[(stored_sig["period"] == period) & (stored_sig["metric"] == metric)].copy()
            v = pdf[(pdf["period"] == period) & (pdf["controller"] == KNEE_CAL)].sort_values("plant_id_epa")[metric].to_numpy()
            nz = v[np.abs(v) > 1e-9]
            w, pv = stats.wilcoxon(nz) if len(nz) >= 6 else (np.nan, 1.0)
            rows = pd.concat([rows, pd.DataFrame([{"period": period, "metric": metric, "controller": KNEE_CAL,
                                                   "n_plants": int(len(v)), "mean_plant_effect_pct": float(np.mean(v)),
                                                   "median_plant_effect_pct": float(np.median(v)),
                                                   "share_plants_improved": float(np.mean(v > 1e-9)),
                                                   "wilcoxon_stat": float(w), "wilcoxon_p": float(pv)}])], ignore_index=True)
            order = rows["wilcoxon_p"].sort_values().index
            run, adj = 0.0, {}
            for i, k in enumerate(order):
                run = max(run, min(1.0, rows.loc[k, "wilcoxon_p"] * (len(order) - i)))
                adj[k] = run
            rows["wilcoxon_p_holm_six"] = pd.Series(adj)
            sig.append(rows)
    pd.concat(sig).to_csv(RES / "table_T4n_dispatch_significance_six.csv", index=False)

    # ---- pre-registered selection on 2022
    d22 = bench[bench["period"] == "Development 2022"].set_index("controller")
    def qualifies(r):
        return r["co2_reduction_pct_twin"] > 0 and r["ramp_reduction_pct"] > 0 and r["fatigue_reduction_pct"] > 0
    q = {c: bool(qualifies(d22.loc[c])) for c in [KNEE_OLD, KNEE_CAL]}
    if all(q.values()):
        chosen = max(q, key=lambda c: d22.loc[c, "co2_reduction_pct_twin"])
    else:
        chosen = [c for c, ok in q.items() if ok][0] if any(q.values()) else KNEE_OLD
    log = {"stage": "03e_calibrated_knee_dispatch", "factors": factors.to_dict(orient="records"),
           "knee_calibrated": {"wR": knee_cal[0], "wF": knee_cal[1]}, "knee_uncalibrated": {"wR": knee_old[0], "wF": knee_old[1]},
           "qualifies_2022": q, "proposed_controller": chosen, "elapsed_seconds": round(time.time() - t0, 1)}
    with open(st03.OUT_LOGS / "03e_calibrated_knee_dispatch.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(bench[["period", "controller", "co2_reduction_pct_curve", "co2_reduction_pct_twin", "ramp_reduction_pct",
                 "fatigue_reduction_pct", "weak_dominance_share_of_redispatched_hours"]].round(3).to_string(), flush=True)
    print(f"[Stage 03e] 2022 selection: {q} -> proposed: {chosen} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
