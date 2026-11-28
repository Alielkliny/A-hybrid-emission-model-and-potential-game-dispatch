"""
Stage 01: Cohort profile and causal information-theoretic features on the full hourly record.

Every feature is computed on the complete hourly series of each unit (all 15.77 million
unit-hours, 2016-2025) and uses only hours strictly before the target hour:
  * directed sibling-to-unit transfer entropy over a trailing window of W = 168 transitions,
    five ramp states (strong down, mild down, steady, mild up, strong up), plug-in estimator in bits;
  * Tsallis (q = 1.5) and Shannon entropy of load-factor occupancy over B = 10 bins in trailing
    24 h and 168 h windows (off-line hours occupy the lowest bin);
  * cold (> 72 h), warm (8-72 h) and hot (< 8 h) start regimes from the measured off-line duration.
The twin panel is a systematic 1-in-13 hourly sample of generating hours, as in the earlier design.
"""
import os
import json
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["NUMBA_NUM_THREADS"] = "6"

try:
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

warnings.filterwarnings("ignore")

import duckdb
import numba
import numpy as np
import pandas as pd
from numba import njit, prange

numba.set_num_threads(6)

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data" / "processed" / "cohort_hourly_development.parquet"
RES_PATH = ROOT / "data" / "processed" / "cohort_hourly_reserved.parquet"
OUT_RESULTS = ROOT / "results" / "ci_si1"
OUT_LOGS = ROOT / "logs" / "ci_si1"
OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_LOGS.mkdir(parents=True, exist_ok=True)

TE_WINDOW = 168
TE_MIN_TRANSITIONS = 48
ENT_WINDOWS = (24, 168)
N_BINS = 10
Q_TSALLIS = 1.5
RAMP_MILD = 0.02
RAMP_STRONG = 0.10
PANEL_STRIDE = 13


@njit(fastmath=True)
def ramp_state(delta, cap):
    if cap <= 0.0:
        return 2
    r = delta / cap
    if r < -RAMP_STRONG:
        return 0
    if r < -RAMP_MILD:
        return 1
    if r <= RAMP_MILD:
        return 2
    if r <= RAMP_STRONG:
        return 3
    return 4


@njit(parallel=True, fastmath=True)
def unit_window_features(starts, ends, hour_idx, load, cap, op, sib_dload, sib_cap):
    """Causal per-unit window features over contiguous hourly rows of each unit."""
    n = len(load)
    te = np.full(n, np.nan, dtype=np.float32)
    ts24 = np.full(n, np.nan, dtype=np.float32)
    ts168 = np.full(n, np.nan, dtype=np.float32)
    sh24 = np.full(n, np.nan, dtype=np.float32)
    sh168 = np.full(n, np.nan, dtype=np.float32)
    offline_before = np.zeros(n, dtype=np.float32)
    is_start = np.zeros(n, dtype=np.int8)

    for u in prange(len(starts)):
        s = starts[u]
        e = ends[u]
        m = e - s
        y = np.empty(m, dtype=np.int64)
        x = np.empty(m, dtype=np.int64)
        lfb = np.empty(m, dtype=np.int64)
        for k in range(m):
            i = s + k
            if k == 0 or hour_idx[i] != hour_idx[i - 1] + 1:
                dl = 0.0
            else:
                dl = load[i] - load[i - 1]
            y[k] = ramp_state(dl, cap[i])
            x[k] = ramp_state(sib_dload[i], sib_cap[i])
            lf = load[i] / cap[i] if cap[i] > 0.0 else 0.0
            if lf < 0.0:
                lf = 0.0
            b = int(lf * N_BINS)
            if b >= N_BINS:
                b = N_BINS - 1
            lfb[k] = b

        # transfer entropy counts over transitions tau with (y_tau, y_tau-1, x_tau-1)
        c3 = np.zeros((5, 5, 5), dtype=np.float64)
        c_ab = np.zeros((5, 5), dtype=np.float64)
        c_bc = np.zeros((5, 5), dtype=np.float64)
        c_b = np.zeros(5, dtype=np.float64)
        n_tr = 0
        occ24 = np.zeros(N_BINS, dtype=np.float64)
        occ168 = np.zeros(N_BINS, dtype=np.float64)
        last_op = -1
        for k in range(m):
            i = s + k
            # features for hour k use transitions tau <= k-1 and occupancy hours <= k-1
            if n_tr >= TE_MIN_TRANSITIONS:
                tv = 0.0
                for a in range(5):
                    for b in range(5):
                        if c_ab[a, b] <= 0.0:
                            continue
                        for c in range(5):
                            v = c3[a, b, c]
                            if v > 0.0:
                                tv += (v / n_tr) * np.log2((v * c_b[b]) / (c_ab[a, b] * c_bc[b, c]))
                te[i] = tv if tv > 0.0 else 0.0
            if k >= 24:
                tq = 0.0
                hh = 0.0
                for b in range(N_BINS):
                    p = occ24[b] / 24.0
                    if p > 0.0:
                        tq += p ** Q_TSALLIS
                        hh -= p * np.log(p)
                ts24[i] = (1.0 - tq) / (Q_TSALLIS - 1.0)
                sh24[i] = hh
            if k >= 168:
                tq = 0.0
                hh = 0.0
                for b in range(N_BINS):
                    p = occ168[b] / 168.0
                    if p > 0.0:
                        tq += p ** Q_TSALLIS
                        hh -= p * np.log(p)
                ts168[i] = (1.0 - tq) / (Q_TSALLIS - 1.0)
                sh168[i] = hh

            # start regime from measured off-line duration (operating now, not operating last hour)
            if op[i] > 0.0:
                if k > 0 and op[i - 1] <= 0.0:
                    is_start[i] = 1
                    if last_op >= 0:
                        offline_before[i] = float(hour_idx[i] - hour_idx[last_op] - 1)
                    else:
                        offline_before[i] = 999.0
                last_op = i

            # add transition tau = k (needs k >= 1) to the window, then drop tau = k - W
            if k >= 1:
                a = y[k]
                b = y[k - 1]
                c = x[k - 1]
                c3[a, b, c] += 1.0
                c_ab[a, b] += 1.0
                c_bc[b, c] += 1.0
                c_b[b] += 1.0
                n_tr += 1
                if n_tr > TE_WINDOW:
                    kk = k - TE_WINDOW
                    a2 = y[kk]
                    b2 = y[kk - 1]
                    c2 = x[kk - 1]
                    c3[a2, b2, c2] -= 1.0
                    c_ab[a2, b2] -= 1.0
                    c_bc[b2, c2] -= 1.0
                    c_b[b2] -= 1.0
                    n_tr -= 1
            occ24[lfb[k]] += 1.0
            if k >= 24:
                occ24[lfb[k - 24]] -= 1.0
            occ168[lfb[k]] += 1.0
            if k >= 168:
                occ168[lfb[k - 168]] -= 1.0
    return te, ts24, ts168, sh24, sh168, offline_before, is_start


def main():
    t0 = time.time()
    print("[Stage 01] Cohort profile and causal window features", flush=True)
    con = duckdb.connect()
    con.execute("SET threads TO 6;")
    con.execute("SET memory_limit = '8GB';")
    src = f"read_parquet(['{DEV_PATH.as_posix()}', '{RES_PATH.as_posix()}'])"
    dev_str = DEV_PATH.as_posix()
    res_str = RES_PATH.as_posix()

    # ---------------------------------------------------------------- descriptive tables
    df_cohort = con.execute(f"""
    WITH combined AS (
        SELECT 'Development (2016-2022)' AS split_name, * FROM read_parquet('{dev_str}')
        UNION ALL
        SELECT 'Test (2023-2025)' AS split_name, * FROM read_parquet('{res_str}')
    )
    SELECT split_name, MIN(year) AS min_year, MAX(year) AS max_year,
           COUNT(*) AS total_unit_hours, COUNT(DISTINCT plant_id_epa) AS n_plants,
           COUNT(DISTINCT unit_key) AS n_units, COUNT(DISTINCT state) AS n_states,
           SUM(CASE WHEN gross_load_mw > 0 AND operating_time_hours > 0 THEN 1 ELSE 0 END) AS generating_unit_hours,
           SUM(CASE WHEN is_startup_hour THEN 1 ELSE 0 END) AS startup_unit_hours,
           SUM(CASE WHEN is_partial_hour THEN 1 ELSE 0 END) AS partial_op_hours,
           SUM(target_tonnes_co2) / 1e6 AS total_co2_million_tonnes,
           SUM(gross_load_mw * operating_time_hours) / 1e6 AS total_generation_twh,
           SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour THEN target_tonnes_co2 END)
             / SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour THEN gross_load_mw END) AS steady_ci_t_per_mwh,
           SUM(CASE WHEN gross_load_mw >= 10 AND (is_partial_hour OR is_startup_hour) THEN target_tonnes_co2 END)
             / SUM(CASE WHEN gross_load_mw >= 10 AND (is_partial_hour OR is_startup_hour) THEN gross_load_mw * operating_time_hours END) AS transient_ci_t_per_mwh
    FROM combined GROUP BY split_name ORDER BY min_year
    """).df()
    df_cohort["transient_ci_surge_pct"] = 100.0 * (df_cohort["transient_ci_t_per_mwh"] / df_cohort["steady_ci_t_per_mwh"] - 1.0)
    df_cohort.to_csv(OUT_RESULTS / "table_T1_cohort_descriptive_stats.csv", index=False)

    df_tech = con.execute(f"""
    WITH combined AS (
        SELECT 'Development (2016-2022)' AS split_name, * FROM read_parquet('{dev_str}')
        UNION ALL
        SELECT 'Test (2023-2025)' AS split_name, * FROM read_parquet('{res_str}')
    )
    SELECT split_name, technology,
           COUNT(DISTINCT plant_id_epa) AS n_plants, COUNT(DISTINCT unit_key) AS n_units,
           COUNT(*) AS total_hours,
           SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours > 0 THEN 1 ELSE 0 END) AS active_hours,
           AVG(CASE WHEN gross_load_mw >= 10 AND operating_time_hours > 0 THEN gross_load_mw END) AS mean_load_mw,
           SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour AND load_factor >= 0.75 THEN target_tonnes_co2 END)
             / SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour AND load_factor >= 0.75 THEN gross_load_mw END) AS high_load_ci_t_mwh,
           SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour AND load_factor < 0.40 THEN target_tonnes_co2 END)
             / SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour AND load_factor < 0.40 THEN gross_load_mw END) AS low_load_ci_t_mwh,
           SUM(CASE WHEN gross_load_mw >= 10 AND is_startup_hour THEN target_tonnes_co2 END)
             / SUM(CASE WHEN gross_load_mw >= 10 AND is_startup_hour THEN gross_load_mw * operating_time_hours END) AS startup_ci_t_mwh,
           SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour THEN target_tonnes_co2 END)
             / SUM(CASE WHEN gross_load_mw >= 10 AND operating_time_hours = 1 AND NOT is_startup_hour THEN gross_load_mw END) AS steady_ci_t_mwh
    FROM combined GROUP BY split_name, technology ORDER BY split_name, technology
    """).df()
    df_tech["startup_vs_steady_pct"] = 100.0 * (df_tech["startup_ci_t_mwh"] / df_tech["steady_ci_t_mwh"] - 1.0)
    df_tech["low_vs_high_load_pct"] = 100.0 * (df_tech["low_load_ci_t_mwh"] / df_tech["high_load_ci_t_mwh"] - 1.0)
    df_tech.to_csv(OUT_RESULTS / "table_T1c_startup_regime_physics.csv", index=False)

    df_state = con.execute(f"""
    SELECT state, COUNT(DISTINCT plant_id_epa) AS n_plants, COUNT(DISTINCT unit_key) AS n_units,
           COUNT(DISTINCT CASE WHEN technology = 'coal_steam' THEN unit_key END) AS n_coal_units,
           COUNT(DISTINCT CASE WHEN technology = 'gas_combined_cycle' THEN unit_key END) AS n_gas_cc_units,
           COUNT(DISTINCT CASE WHEN technology = 'gas_combustion_turbine' THEN unit_key END) AS n_gas_ct_units,
           SUM(CASE WHEN year <= 2022 THEN target_tonnes_co2 ELSE 0 END) / 1e6 AS dev_co2_mt,
           SUM(CASE WHEN year >= 2023 THEN target_tonnes_co2 ELSE 0 END) / 1e6 AS test_co2_mt
    FROM {src} GROUP BY state ORDER BY state
    """).df()
    df_state.to_csv(OUT_RESULTS / "table_T1b_state_level_fleet_profile.csv", index=False)
    print(f"[Stage 01] Descriptive tables saved ({time.time() - t0:.1f}s)", flush=True)

    # ---------------------------------------------------------------- full-record window features
    base = con.execute(f"""
    WITH b AS (
        SELECT unit_key, plant_id_epa, hour_index,
               COALESCE(gross_load_mw, 0.0) AS g,
               COALESCE(operating_time_hours, 0.0) AS op,
               COALESCE(capacity_mw_prev_year, capacity_mw_effective) AS cap
        FROM {src}
    ), d AS (
        SELECT *, g - COALESCE(LAG(g) OVER (PARTITION BY unit_key ORDER BY hour_index), g) AS dg FROM b
    ), p AS (
        SELECT *,
               SUM(dg) OVER (PARTITION BY plant_id_epa, hour_index) AS plant_dg,
               SUM(cap) OVER (PARTITION BY plant_id_epa, hour_index) AS plant_cap,
               SUM(g) OVER (PARTITION BY plant_id_epa, hour_index) AS plant_g,
               SUM(CASE WHEN g > 0 THEN 1 ELSE 0 END) OVER (PARTITION BY plant_id_epa, hour_index) AS plant_n_on
        FROM d
    )
    SELECT unit_key, hour_index, g, op, cap,
           plant_dg - dg AS sib_dg, plant_cap - cap AS sib_cap, plant_g - g AS sib_g,
           plant_n_on - CASE WHEN g > 0 THEN 1 ELSE 0 END AS sib_n_on
    FROM p ORDER BY unit_key, hour_index
    """).df()
    print(f"[Stage 01] Loaded {len(base):,} unit-hours ({time.time() - t0:.1f}s)", flush=True)

    uk = base["unit_key"].to_numpy(np.int64)
    change = np.flatnonzero(np.diff(uk, prepend=uk[0] - 1))
    starts = change.astype(np.int64)
    ends = np.append(starts[1:], len(uk)).astype(np.int64)
    te, ts24, ts168, sh24, sh168, offline_before, is_start = unit_window_features(
        starts, ends,
        base["hour_index"].to_numpy(np.int64),
        base["g"].to_numpy(np.float64),
        np.nan_to_num(base["cap"].to_numpy(np.float64), nan=0.0),
        base["op"].to_numpy(np.float64),
        np.nan_to_num(base["sib_dg"].to_numpy(np.float64), nan=0.0),
        np.nan_to_num(base["sib_cap"].to_numpy(np.float64), nan=0.0),
    )
    print(f"[Stage 01] Window features computed ({time.time() - t0:.1f}s)", flush=True)

    feat = pd.DataFrame({
        "unit_key": uk.astype(np.int32),
        "hour_index": base["hour_index"].to_numpy(np.int64),
        "te_sib_to_unit_168h": te,
        "tsallis_q15_24h": ts24,
        "tsallis_q15_168h": ts168,
        "shannon_24h": sh24,
        "shannon_168h": sh168,
        "offline_hours_before_start": offline_before,
        "start_flag_measured": is_start,
        "sib_load_mw": base["sib_g"].to_numpy(np.float32),
        "sib_n_online": base["sib_n_on"].to_numpy(np.float32),
        "sib_load_change_mw": base["sib_dg"].to_numpy(np.float32),
        "sib_capacity_mw": base["sib_cap"].to_numpy(np.float32),
    })
    off = feat["offline_hours_before_start"].to_numpy()
    st = feat["start_flag_measured"].to_numpy() == 1
    feat["start_cold"] = (st & (off > 72)).astype(np.int8)
    feat["start_warm"] = (st & (off >= 8) & (off <= 72)).astype(np.int8)
    feat["start_hot"] = (st & (off < 8)).astype(np.int8)
    feat_path = OUT_RESULTS / "features_hourly_window.parquet"
    feat.to_parquet(feat_path, index=False)
    del base
    print(f"[Stage 01] Saved {feat_path.name} ({time.time() - t0:.1f}s)", flush=True)

    # ---------------------------------------------------------------- twin panel (1-in-13 sample)
    con.register("feat_df", feat)
    panel = con.execute(f"""
    SELECT CASE WHEN r.year <= 2022 THEN 'dev' ELSE 'test' END AS dataset_split,
           r.plant_id_epa, r.unit_key, r.state, r.technology, r.year, r.hour_index,
           r.operating_time_hours, r.gross_load_mw, r.load_factor, r.previous_load_mw,
           r.load_change_mw, r.load_change_prev_mw, r.rolling_load_mean_6h,
           CAST(r.is_partial_hour AS DOUBLE) AS is_partial_hour, CAST(r.is_startup_hour AS DOUBLE) AS is_startup_hour,
           r.hours_since_start, r.capacity_mw_prev_year, r.min_stable_load_factor_prev_year,
           r.heat_rate_at_max_load_prev_year, r.ramp_up_rate_prev_year,
           r.temperature_c, r.dewpoint_c, r.relative_humidity_pct, r.wind_speed_m_s, r.air_density_proxy,
           r.hour_sin, r.hour_cos, r.season_sin, r.season_cos, r.dow_sin, r.dow_cos,
           r.target_tonnes_co2,
           f.te_sib_to_unit_168h, f.tsallis_q15_24h, f.tsallis_q15_168h, f.shannon_24h, f.shannon_168h,
           f.offline_hours_before_start, f.start_cold, f.start_warm, f.start_hot,
           f.sib_load_mw, f.sib_n_online, f.sib_load_change_mw, f.sib_capacity_mw
    FROM {src} r
    JOIN feat_df f ON r.unit_key = f.unit_key AND r.hour_index = f.hour_index
    WHERE r.hour_index % {PANEL_STRIDE} = 0
      AND r.operating_time_hours > 0 AND r.gross_load_mw > 0 AND r.target_tonnes_co2 > 0
    ORDER BY r.plant_id_epa, r.unit_key, r.hour_index
    """).df()
    for tech in ["coal_steam", "gas_combined_cycle", "gas_combustion_turbine"]:
        panel[f"tech_{tech}"] = (panel["technology"] == tech).astype(float)
    cap = np.maximum(panel["capacity_mw_prev_year"].fillna(panel["gross_load_mw"]).to_numpy(), 1.0)
    panel["expected_heat_mmbtu_proxy"] = panel["gross_load_mw"] * panel["operating_time_hours"] * panel["heat_rate_at_max_load_prev_year"]
    tech_factor = np.where(panel["technology"] == "coal_steam", 0.09552, 0.05306)
    panel["stoichiometric_co2_proxy"] = panel["expected_heat_mmbtu_proxy"] * tech_factor
    plant_load = panel["gross_load_mw"] + panel["sib_load_mw"].fillna(0.0)
    panel["unit_load_share_in_plant"] = panel["gross_load_mw"] / np.maximum(plant_load, 1.0)
    sib_lf = panel["sib_load_mw"] / np.maximum(panel["sib_capacity_mw"], 1.0)
    panel["sibling_load_factor_diff"] = panel["load_factor"] - sib_lf
    panel["sib_ramp_intensity"] = panel["sib_load_change_mw"].abs() / np.maximum(panel["sib_capacity_mw"], 1.0)
    panel["ramp_intensity"] = panel["load_change_mw"].abs() / cap
    panel["rolling_volatility_proxy"] = (panel["gross_load_mw"] - panel["rolling_load_mean_6h"]).abs() / cap
    panel["temp_density_interaction"] = panel["temperature_c"] * panel["air_density_proxy"]
    panel_path = OUT_RESULTS / "panel_multiunit_dev_reserved.parquet"
    panel.to_parquet(panel_path, index=False)

    elapsed = time.time() - t0
    log = {
        "stage": "01_cohort_and_entropy_features",
        "panel_rows_total": int(len(panel)),
        "panel_rows_dev": int((panel["dataset_split"] == "dev").sum()),
        "panel_rows_test": int((panel["dataset_split"] == "test").sum()),
        "panel_units": int(panel["unit_key"].nunique()),
        "panel_plants": int(panel["plant_id_epa"].nunique()),
        "panel_states": int(panel["state"].nunique()),
        "rows_by_year": {str(k): int(v) for k, v in panel["year"].value_counts().sort_index().items()},
        "te_window_transitions": TE_WINDOW,
        "entropy_windows_h": list(ENT_WINDOWS),
        "load_factor_bins": N_BINS,
        "tsallis_q": Q_TSALLIS,
        "ramp_thresholds_frac_capacity": [RAMP_MILD, RAMP_STRONG],
        "panel_stride_hours": PANEL_STRIDE,
        "feature_summary": {c: {"mean": float(panel[c].mean()), "sd": float(panel[c].std()), "nan_share": float(panel[c].isna().mean())}
                            for c in ["te_sib_to_unit_168h", "tsallis_q15_24h", "tsallis_q15_168h", "shannon_24h", "shannon_168h"]},
        "measured_starts_total": int(feat["start_flag_measured"].sum()),
        "starts_cold_warm_hot": [int(feat["start_cold"].sum()), int(feat["start_warm"].sum()), int(feat["start_hot"].sum())],
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(OUT_LOGS / "01_cohort_and_entropy_features.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"[Stage 01] Panel {len(panel):,} rows saved; done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
