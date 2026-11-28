"""
Stage 03: Exact potential-game re-dispatch of committed units inside multi-unit stations.

Setting. Unit commitment and each station's hourly output are taken from the measured record. Units in
normal operation (full hour, not a start or partial hour, generating last hour, at or above minimum
stable load) are re-dispatchable; their summed output D_t is re-allocated. Trajectories run over whole
UTC days (every third day), and each controller ramps from its own previous set-points.

Game. Unit i's cost is f_i(G) = wC E_i(G) + wR |G - G_prev| + wF (G - G_prev)^2 / cap_i, with E_i a
convex quadratic input-output curve fitted to development-period telemetry. The station potential is
Phi = sum_i f_i. Players move by pairwise best-response load transfers (the unit with the lowest
marginal cost of raising output takes load from the unit with the highest marginal saving), each of
which strictly lowers Phi; the dynamics stop when no transfer lowers Phi, which for convex f_i is the
KKT point of min Phi subject to sum G = D and the unit bounds.

Controllers. Mode A minimises carbon subject to the hourly historical ramp budget (Lagrange multiplier
on ramp mileage found by bisection). Mode B uses fixed weights chosen as the knee of the 2022 frontier.
Comparators: historical dispatch, equal load-factor split, static heat-rate merit order, carbon-only
optimum, and NSGA-II / MOEA/D (pymoo) on a random sample of single station-hours.
Re-dispatched emissions are scored with the curves and, independently, with the stage 02 digital twin
anchored to the measured value: E_cf = E_obs + twin(cf) - twin(obs).
"""
import os
import json
import time
import pickle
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
from scipy import stats

numba.set_num_threads(6)

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data" / "processed" / "cohort_hourly_development.parquet"
RES_PATH = ROOT / "data" / "processed" / "cohort_hourly_reserved.parquet"
FEAT_PATH = ROOT / "results" / "ci_si1" / "features_hourly_window.parquet"
OUT_RESULTS = ROOT / "results" / "ci_si1"
OUT_LOGS = ROOT / "logs" / "ci_si1"
MODEL_DIR = OUT_RESULTS / "models"
DAY_STRIDE = 3
WR_GRID = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
WF_GRID = np.array([0.0, 0.02, 0.1, 0.5])
METHODS = ["Historical dispatch", "Equal load-factor split", "Static heat-rate merit order",
           "Carbon-only minimum", "Mode A: carbon minimum within historical ramp budget",
           "Mode B: Pareto-knee potential game"]


# ======================================================================= numba core
@njit(fastmath=True)
def deriv(G, Gp, b, c, cap, wC, wR, wF, right):
    base = wC * (b + 2.0 * c * G) + 2.0 * wF * (G - Gp) / cap
    if right:
        return base + (wR if G >= Gp - 1e-9 else -wR)
    return base + (wR if G > Gp + 1e-9 else -wR)


@njit(fastmath=True)
def feasible_start(G0, lb, ub, D):
    n = len(G0)
    G = np.empty(n)
    s = 0.0
    for i in range(n):
        v = G0[i]
        if v < lb[i]:
            v = lb[i]
        if v > ub[i]:
            v = ub[i]
        G[i] = v
        s += v
    r = D - s
    if r > 1e-9:
        room = 0.0
        for i in range(n):
            room += ub[i] - G[i]
        if room > 0:
            for i in range(n):
                G[i] += (ub[i] - G[i]) * r / room
    elif r < -1e-9:
        room = 0.0
        for i in range(n):
            room += G[i] - lb[i]
        if room > 0:
            for i in range(n):
                G[i] -= (G[i] - lb[i]) * (-r) / room
    return G


@njit(fastmath=True)
def best_response_dispatch(G0, Gp, lb, ub, b, c, cap, D, wC, wR, wF, max_it=600):
    """Pairwise best-response load transfers; each transfer strictly lowers the potential."""
    G = feasible_start(G0, lb, ub, D)
    n = len(G)
    it = 0
    while it < max_it:
        it += 1
        bi = -1; bj = -1
        dmin = 1e18; dmax = -1e18
        for k in range(n):
            if G[k] < ub[k] - 1e-6:
                d = deriv(G[k], Gp[k], b[k], c[k], cap[k], wC, wR, wF, True)
                if d < dmin:
                    dmin = d; bi = k
        for k in range(n):
            if k != bi and G[k] > lb[k] + 1e-6:
                d = deriv(G[k], Gp[k], b[k], c[k], cap[k], wC, wR, wF, False)
                if d > dmax:
                    dmax = d; bj = k
        if bi < 0 or bj < 0 or dmin >= dmax - 1e-7:
            break
        dlim = ub[bi] - G[bi]
        if G[bj] - lb[bj] < dlim:
            dlim = G[bj] - lb[bj]
        pts = np.empty(4)
        npt = 0
        pts[npt] = 0.0; npt += 1
        ki = Gp[bi] - G[bi]
        if ki > 1e-9 and ki < dlim - 1e-9:
            pts[npt] = ki; npt += 1
        kj = G[bj] - Gp[bj]
        if kj > 1e-9 and kj < dlim - 1e-9:
            pts[npt] = kj; npt += 1
        pts[npt] = dlim; npt += 1
        bp = np.sort(pts[:npt])
        slope = 2.0 * wC * c[bi] + 2.0 * wF / cap[bi] + 2.0 * wC * c[bj] + 2.0 * wF / cap[bj]
        delta = dlim
        for sgi in range(npt - 1):
            lo = bp[sgi]; hi = bp[sgi + 1]
            mid = 0.5 * (lo + hi)
            si = 1.0 if G[bi] + mid >= Gp[bi] else -1.0
            sj = 1.0 if G[bj] - mid >= Gp[bj] else -1.0
            gi = wC * (b[bi] + 2.0 * c[bi] * (G[bi] + lo)) + 2.0 * wF * (G[bi] + lo - Gp[bi]) / cap[bi] + wR * si
            gj = wC * (b[bj] + 2.0 * c[bj] * (G[bj] - lo)) + 2.0 * wF * (G[bj] - lo - Gp[bj]) / cap[bj] + wR * sj
            gl = gi - gj
            if gl >= 0.0:
                delta = lo
                break
            if slope > 1e-15:
                ds = lo - gl / slope
                if ds <= hi:
                    delta = ds
                    break
        if delta <= 1e-10:
            break
        G[bi] += delta
        G[bj] -= delta
    return G


@njit(fastmath=True)
def ramp_sum(G, Gp):
    s = 0.0
    for i in range(len(G)):
        s += abs(G[i] - Gp[i])
    return s


@njit(fastmath=True)
def equal_lf(lb, ub, cap, D):
    lo = 0.0; hi = 2.0
    n = len(lb)
    G = np.empty(n)
    for _ in range(60):
        th = 0.5 * (lo + hi)
        s = 0.0
        for i in range(n):
            v = th * cap[i]
            if v < lb[i]:
                v = lb[i]
            if v > ub[i]:
                v = ub[i]
            G[i] = v
            s += v
        if s < D:
            lo = th
        else:
            hi = th
    return feasible_start(G, lb, ub, D)


@njit(fastmath=True)
def merit_order(lb, ub, hr, D):
    n = len(lb)
    G = lb.copy()
    rem = D - np.sum(G)
    order = np.argsort(hr)
    for k in range(n):
        i = order[k]
        add = ub[i] - G[i]
        if add > rem:
            add = rem
        if add > 0:
            G[i] += add
            rem -= add
        if rem <= 1e-9:
            break
    return G


@njit(fastmath=True)
def mode_a(G0, Gp, lb, ub, b, c, cap, D, budget):
    G = best_response_dispatch(G0, Gp, lb, ub, b, c, cap, D, 1.0, 0.0, 1e-6)
    if ramp_sum(G, Gp) <= budget + 1e-6:
        return G
    rho_hi = 0.05
    Gh = best_response_dispatch(G0, Gp, lb, ub, b, c, cap, D, 1.0, rho_hi, 1e-6)
    k = 0
    while ramp_sum(Gh, Gp) > budget + 1e-6 and k < 14:
        rho_hi *= 3.0
        Gh = best_response_dispatch(G0, Gp, lb, ub, b, c, cap, D, 1.0, rho_hi, 1e-6)
        k += 1
    rho_lo = 0.0
    for _ in range(26):
        rm = 0.5 * (rho_lo + rho_hi)
        Gm = best_response_dispatch(G0, Gp, lb, ub, b, c, cap, D, 1.0, rm, 1e-6)
        if ramp_sum(Gm, Gp) > budget + 1e-6:
            rho_lo = rm
        else:
            rho_hi = rm
            Gh = Gm
    return Gh


@njit(parallel=True, fastmath=True)
def simulate(plant_starts, plant_ends, grp_starts, grp_ends, unit_idx, hour, Gobs, Gobs_prev, redisp, cap, minload,
             rr, hr, ca, cb, cc, n_units_total, method, wR_b, wF_b):
    """Return counterfactual G, the previous set-point used, and a re-dispatched flag per row."""
    n = len(Gobs)
    Gcf = Gobs.copy()
    Gprev = Gobs_prev.copy()
    did = np.zeros(n, dtype=np.int8)
    last_G = np.zeros(n_units_total)
    last_h = np.full(n_units_total, -10, dtype=np.int64)
    for p in prange(len(plant_starts)):
        for g in range(plant_starts[p], plant_ends[p]):
            s = grp_starts[g]; e = grp_ends[g]
            for r in range(s, e):
                u = unit_idx[r]
                if last_h[u] == hour[r] - 1:
                    Gprev[r] = last_G[u]
                else:
                    Gprev[r] = Gobs_prev[r]
            if method > 0:
                cnt = 0
                for r in range(s, e):
                    if redisp[r] == 1:
                        cnt += 1
                if cnt >= 2:
                    idx = np.empty(cnt, dtype=np.int64)
                    k = 0
                    for r in range(s, e):
                        if redisp[r] == 1:
                            idx[k] = r; k += 1
                    lb = np.empty(cnt); ub = np.empty(cnt); gp = np.empty(cnt); g0 = np.empty(cnt)
                    bb = np.empty(cnt); cc_ = np.empty(cnt); cp = np.empty(cnt); hh = np.empty(cnt)
                    D = 0.0; budget = 0.0
                    for k in range(cnt):
                        r = idx[k]
                        D += Gobs[r]
                        budget += abs(Gobs[r] - Gobs_prev[r])
                        R = rr[r]
                        lo = Gprev[r] - R
                        if lo < minload[r]:
                            lo = minload[r]
                        hi = Gprev[r] + R
                        if hi > cap[r]:
                            hi = cap[r]
                        if lo > hi:
                            lo = minload[r]; hi = cap[r]
                        lb[k] = lo; ub[k] = hi; gp[k] = Gprev[r]; g0[k] = Gobs[r]
                        bb[k] = cb[r]; cc_[k] = cc[r]; cp[k] = cap[r]; hh[k] = hr[r]
                    if np.sum(lb) > D + 1e-6 or np.sum(ub) < D - 1e-6:
                        for k in range(cnt):
                            r = idx[k]
                            lb[k] = minload[r]; ub[k] = cap[r]
                    if np.sum(lb) <= D + 1e-6 and np.sum(ub) >= D - 1e-6:
                        if method == 1:
                            Gs = equal_lf(lb, ub, cp, D)
                        elif method == 2:
                            Gs = merit_order(lb, ub, hh, D)
                        elif method == 3:
                            Gs = best_response_dispatch(g0, gp, lb, ub, bb, cc_, cp, D, 1.0, 0.0, 0.0)
                        elif method == 4:
                            Gs = mode_a(g0, gp, lb, ub, bb, cc_, cp, D, budget)
                        else:
                            Gs = best_response_dispatch(g0, gp, lb, ub, bb, cc_, cp, D, 1.0, wR_b, wF_b)
                        for k in range(cnt):
                            Gcf[idx[k]] = Gs[k]
                            did[idx[k]] = 1
            for r in range(s, e):
                u = unit_idx[r]
                last_G[u] = Gcf[r]
                last_h[u] = hour[r]
    return Gcf, Gprev, did


# ======================================================================= data
def fit_unit_curves(con, train_sql):
    q = f"""
    SELECT unit_key, technology, COUNT(*) n, SUM(g) s1, SUM(g*g) s2, SUM(g*g*g) s3, SUM(g*g*g*g) s4,
           SUM(e) se, SUM(g*e) sge, SUM(g*g*e) sgge, AVG(g) mg, AVG(e) me
    FROM (SELECT unit_key, technology, gross_load_mw AS g, target_tonnes_co2 AS e
          FROM read_parquet(['{DEV_PATH.as_posix()}', '{RES_PATH.as_posix()}'])
          WHERE {train_sql} AND operating_time_hours = 1 AND NOT is_startup_hour AND NOT is_partial_hour
            AND gross_load_mw >= 10 AND target_tonnes_co2 > 0
            AND gross_load_mw >= COALESCE(min_stable_load_factor_prev_year, 0) * COALESCE(capacity_mw_prev_year, 0))
    GROUP BY unit_key, technology
    """
    s = con.execute(q).df()
    rows = []
    for _, r in s.iterrows():
        A = np.array([[r.n, r.s1, r.s2], [r.s1, r.s2, r.s3], [r.s2, r.s3, r.s4]], float)
        y = np.array([r.se, r.sge, r.sgge], float)
        try:
            a, b, c = np.linalg.solve(A, y)
        except np.linalg.LinAlgError:
            a, b, c = 0.0, r.me / max(r.mg, 1.0), 0.0
        if c < 0 or not np.isfinite(c):
            var = r.s2 / r.n - (r.s1 / r.n) ** 2
            cov = r.sge / r.n - (r.s1 / r.n) * (r.se / r.n)
            b = cov / var if var > 1e-9 else r.me / max(r.mg, 1.0)
            c = 0.0
            a = r.me - b * r.mg
        if b <= 0:
            b = r.me / max(r.mg, 1.0)
            a = 0.0
        rows.append({"unit_key": int(r.unit_key), "technology": r.technology, "n_hours": int(r.n), "a": a, "b": b, "c": c})
    return pd.DataFrame(rows)


def load_rows(con, year_sql):
    src = f"read_parquet(['{DEV_PATH.as_posix()}', '{RES_PATH.as_posix()}'])"
    q = f"""
    SELECT r.plant_id_epa, r.unit_key, r.state, r.technology, r.year, r.hour_index,
           r.operating_time_hours, r.gross_load_mw, r.load_factor, COALESCE(r.previous_load_mw, 0) AS previous_load_mw,
           r.load_change_mw, r.load_change_prev_mw, r.rolling_load_mean_6h,
           CAST(r.is_partial_hour AS DOUBLE) AS is_partial_hour, CAST(r.is_startup_hour AS DOUBLE) AS is_startup_hour,
           r.hours_since_start, r.capacity_mw_prev_year, r.min_stable_load_factor_prev_year,
           r.heat_rate_at_max_load_prev_year, r.ramp_up_rate_prev_year,
           r.temperature_c, r.dewpoint_c, r.relative_humidity_pct, r.wind_speed_m_s, r.air_density_proxy,
           r.hour_sin, r.hour_cos, r.season_sin, r.season_cos, r.dow_sin, r.dow_cos, r.target_tonnes_co2,
           f.te_sib_to_unit_168h, f.tsallis_q15_24h, f.tsallis_q15_168h, f.shannon_24h, f.shannon_168h,
           f.offline_hours_before_start, f.start_cold, f.start_warm, f.start_hot,
           f.sib_load_mw, f.sib_n_online, f.sib_load_change_mw, f.sib_capacity_mw
    FROM {src} r
    JOIN read_parquet('{FEAT_PATH.as_posix()}') f ON r.unit_key = f.unit_key AND r.hour_index = f.hour_index
    WHERE {year_sql} AND (r.hour_index // 24) % {DAY_STRIDE} = 0
      AND r.operating_time_hours > 0 AND r.gross_load_mw > 0 AND r.target_tonnes_co2 > 0
    ORDER BY r.plant_id_epa, r.hour_index, r.unit_key
    """
    return con.execute(q).df()


def prepare(df, curves):
    df = df.merge(curves[["unit_key", "a", "b", "c"]], on="unit_key", how="left")
    tech_med = curves.groupby("technology")[["a", "b", "c"]].median()
    for col in ["a", "b", "c"]:
        df[col] = df[col].fillna(df["technology"].map(tech_med[col]))
    df = df.sort_values(["plant_id_epa", "hour_index", "unit_key"]).reset_index(drop=True)
    cap = np.maximum(df["capacity_mw_prev_year"].fillna(df["gross_load_mw"]).to_numpy(float), df["gross_load_mw"].to_numpy(float))
    mlf = np.clip(df["min_stable_load_factor_prev_year"].fillna(0.3).to_numpy(float), 0.05, 0.85)
    minload = np.maximum(mlf * cap, 10.0)
    G = df["gross_load_mw"].to_numpy(float)
    Gp = df["previous_load_mw"].to_numpy(float)
    rr = np.maximum.reduce([0.15 * cap, np.nan_to_num(df["ramp_up_rate_prev_year"].to_numpy(float), nan=0.003) * 60.0 * cap, np.abs(G - Gp)])
    rr = np.minimum(rr, cap)
    redisp = ((df["operating_time_hours"].to_numpy() >= 1.0) & (G >= minload) & (df["is_startup_hour"].to_numpy() == 0)
              & (df["is_partial_hour"].to_numpy() == 0) & (Gp > 0)).astype(np.int8)
    minload = np.minimum(minload, G)
    df["cap_eff"] = cap
    df["minload"] = minload
    df["rr"] = rr
    df["redisp"] = redisp
    df["hr_prior"] = df["heat_rate_at_max_load_prev_year"].fillna(df["heat_rate_at_max_load_prev_year"].median()).to_numpy(float)
    keys = df["plant_id_epa"].to_numpy(np.int64) * 10_000_000 + df["hour_index"].to_numpy(np.int64)
    gs = np.flatnonzero(np.diff(keys, prepend=keys[0] - 1)).astype(np.int64)
    ge = np.append(gs[1:], len(df)).astype(np.int64)
    gp = df["plant_id_epa"].to_numpy()[gs]
    ps = np.flatnonzero(np.diff(gp, prepend=gp[0] - 1)).astype(np.int64)
    pe = np.append(ps[1:], len(gs)).astype(np.int64)
    uk = df["unit_key"].to_numpy()
    _, uidx = np.unique(uk, return_inverse=True)
    arrays = dict(plant_starts=ps, plant_ends=pe, grp_starts=gs, grp_ends=ge, unit_idx=uidx.astype(np.int64),
                  hour=df["hour_index"].to_numpy(np.int64), Gobs=G, Gobs_prev=Gp, redisp=redisp, cap=cap, minload=minload,
                  rr=rr, hr=df["hr_prior"].to_numpy(float), ca=df["a"].to_numpy(float), cb=df["b"].to_numpy(float),
                  cc=df["c"].to_numpy(float), n_units_total=int(uidx.max() + 1))
    return df, arrays


def run_method(arr, method, wR=0.0, wF=0.0):
    return simulate(arr["plant_starts"], arr["plant_ends"], arr["grp_starts"], arr["grp_ends"], arr["unit_idx"],
                    arr["hour"], arr["Gobs"], arr["Gobs_prev"], arr["redisp"], arr["cap"], arr["minload"], arr["rr"],
                    arr["hr"], arr["ca"], arr["cb"], arr["cc"], arr["n_units_total"], method, wR, wF)


def curve_metrics(arr, Gcf, Gprev):
    dE = arr["cb"] * (Gcf - arr["Gobs"]) + arr["cc"] * (Gcf ** 2 - arr["Gobs"] ** 2)
    ramp = np.abs(Gcf - Gprev)
    fat = (Gcf - Gprev) ** 2 / arr["cap"]
    return dE, ramp, fat


# ======================================================================= twin evaluation
def twin_counterfactual(df, Gcf, Gprev, did, twin, cache):
    import importlib.util
    spec = importlib.util.spec_from_file_location("st02", ROOT / "pipeline_ci_si1" / "02_pillar1_digital_twin_sota.py")
    st02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st02)
    feats = twin["features"]
    rows = np.flatnonzero(did == 1)
    if len(rows) == 0:
        return np.zeros(len(df))
    base = df.iloc[rows].copy()
    for tech in ["coal_steam", "gas_combined_cycle", "gas_combustion_turbine"]:
        base[f"tech_{tech}"] = (base["technology"] == tech).astype(float)

    def derive(frame, G, Gp_, Gpp):
        f = frame.copy()
        cap = np.maximum(f["capacity_mw_prev_year"].fillna(f["gross_load_mw"]).to_numpy(float), 1.0)
        Gobs = f["gross_load_mw"].to_numpy(float)
        ratio = G / np.maximum(Gobs, 1e-6)
        plant_total = Gobs + f["sib_load_mw"].fillna(0).to_numpy(float)
        sib_prev_obs = f["sib_load_mw"].fillna(0).to_numpy(float) - f["sib_load_change_mw"].fillna(0).to_numpy(float)
        Gp_obs = f["previous_load_mw"].to_numpy(float)
        f["gross_load_mw"] = G
        f["load_factor"] = f["load_factor"].to_numpy(float) * ratio
        f["previous_load_mw"] = Gp_
        f["load_change_mw"] = G - Gp_
        f["load_change_prev_mw"] = Gp_ - Gpp
        f["rolling_load_mean_6h"] = f["rolling_load_mean_6h"].to_numpy(float) + (G - Gobs) / 6.0 + (Gp_ - Gp_obs) / 6.0
        f["expected_heat_mmbtu_proxy"] = G * f["operating_time_hours"].to_numpy(float) * f["heat_rate_at_max_load_prev_year"].to_numpy(float)
        f["stoichiometric_co2_proxy"] = f["expected_heat_mmbtu_proxy"] * np.where(f["technology"] == "coal_steam", 0.09552, 0.05306)
        sib = plant_total - G
        sib_prev = sib_prev_obs + (Gp_obs - Gp_)
        f["sib_load_mw"] = sib
        f["sib_load_change_mw"] = sib - sib_prev
        sibcap = np.maximum(f["sib_capacity_mw"].to_numpy(float), 1.0)
        f["unit_load_share_in_plant"] = G / np.maximum(plant_total, 1.0)
        f["sibling_load_factor_diff"] = f["load_factor"] - sib / sibcap
        f["sib_ramp_intensity"] = np.abs(f["sib_load_change_mw"]) / sibcap
        f["ramp_intensity"] = np.abs(G - Gp_) / cap
        f["rolling_volatility_proxy"] = np.abs(G - f["rolling_load_mean_6h"].to_numpy(float)) / cap
        f["temp_density_interaction"] = f["temperature_c"] * f["air_density_proxy"]
        return f

    Gobs = base["gross_load_mw"].to_numpy(float)
    Gp_obs = base["previous_load_mw"].to_numpy(float)
    Gpp_obs = Gp_obs - base["load_change_prev_mw"].fillna(0).to_numpy(float)

    def predict(frame):
        prior = st02.predict_prior(twin["prior_params"], frame)
        P = st02.member_predictions(twin["members"], frame, prior, feats)
        return np.maximum(P @ np.asarray(twin["weights"]), 0.0)

    if "obs" not in cache:
        cache["obs"] = np.full(len(df), np.nan)
    need = rows[np.isnan(cache["obs"][rows])]
    if len(need):
        sel = np.searchsorted(rows, need)
        cache["obs"][need] = predict(derive(base.iloc[sel], Gobs[sel], Gp_obs[sel], Gpp_obs[sel]))
    f_cf = derive(base, Gcf[rows], Gprev[rows], Gpp_obs)
    delta = np.zeros(len(df))
    delta[rows] = predict(f_cf) - cache["obs"][rows]
    return delta


# ======================================================================= pymoo comparison
def pymoo_comparison(df, arr, n_sample=200, seed=11):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair
    from pymoo.indicators.hv import HV
    from pymoo.optimize import minimize as pmin
    from pymoo.util.ref_dirs import get_reference_directions

    gs, ge = arr["grp_starts"], arr["grp_ends"]
    cand = [g for g in range(len(gs)) if arr["redisp"][gs[g]:ge[g]].sum() >= 3]
    rng = np.random.default_rng(seed)
    pick = rng.choice(cand, size=min(n_sample, len(cand)), replace=False)
    out = []
    for g in pick:
        rows = np.arange(gs[g], ge[g])
        rows = rows[arr["redisp"][rows] == 1]
        Gp = arr["Gobs_prev"][rows]; cap = arr["cap"][rows]; b = arr["cb"][rows]; c = arr["cc"][rows]
        D = arr["Gobs"][rows].sum()
        lb = np.maximum(arr["minload"][rows], Gp - arr["rr"][rows]); ub = np.minimum(cap, Gp + arr["rr"][rows])
        bad = lb > ub
        lb[bad] = arr["minload"][rows][bad]; ub[bad] = cap[bad]
        if lb.sum() > D or ub.sum() < D:
            lb = arr["minload"][rows].copy(); ub = cap.copy()
            if lb.sum() > D or ub.sum() < D:
                continue

        def objs(X):
            E = (b * X + c * X ** 2).sum(axis=1)
            R = np.abs(X - Gp).sum(axis=1)
            F = ((X - Gp) ** 2 / cap).sum(axis=1)
            return np.column_stack([E, R, F])

        class Prob(Problem):
            def __init__(self):
                super().__init__(n_var=len(rows), n_obj=3, xl=lb, xu=ub)

            def _evaluate(self, X, out_, *args, **kwargs):
                out_["F"] = objs(X)

        class Rep(Repair):
            def _do(self, problem, X, **kwargs):
                return np.array([feasible_start(x, lb, ub, D) for x in X])

        res_n = pmin(Prob(), NSGA2(pop_size=60, repair=Rep()), ("n_gen", 100), seed=seed, verbose=False)
        ref = get_reference_directions("das-dennis", 3, n_partitions=8)
        res_m = pmin(Prob(), MOEAD(ref, n_neighbors=10, prob_neighbor_mating=0.9, repair=Rep()), ("n_gen", 130), seed=seed, verbose=False)
        ex = []
        for wR in np.concatenate([[0.0], np.geomspace(0.001, 2.0, 11)]):
            for wF in [0.0, 0.02, 0.1, 0.5, 2.0]:
                ex.append(best_response_dispatch(arr["Gobs"][rows], Gp, lb, ub, b, c, cap, D, 1.0, wR, wF))
        Fe = objs(np.array(ex))
        Fn = np.atleast_2d(res_n.F); Fm = np.atleast_2d(res_m.F)
        allF = np.vstack([Fe, Fn, Fm])
        lo, hi = allF.min(axis=0), allF.max(axis=0)
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        hv = HV(ref_point=np.array([1.1, 1.1, 1.1]))
        out.append({"group": int(g), "n_units": int(len(rows)),
                    "hv_exact_potential_game": float(hv((Fe - lo) / span)),
                    "hv_nsga2": float(hv((Fn - lo) / span)), "hv_moead": float(hv((Fm - lo) / span)),
                    "min_carbon_gap_nsga2_t": float(Fn[:, 0].min() - Fe[:, 0].min()),
                    "min_carbon_gap_moead_t": float(Fm[:, 0].min() - Fe[:, 0].min()),
                    "evaluations_nsga2": int(60 * 100), "evaluations_moead": int(len(ref) * 130)})
    return pd.DataFrame(out)


# ======================================================================= main
def evaluate_period(con, period, year_sql, train_sql, twin_path, knee=None):
    t0 = time.time()
    curves = fit_unit_curves(con, train_sql)
    df = load_rows(con, year_sql)
    df, arr = prepare(df, curves)
    E_obs = df["target_tonnes_co2"].to_numpy(float)
    print(f"[Stage 03] {period}: {len(df):,} generating unit-hours, {len(arr['grp_starts']):,} station-hours ({time.time() - t0:.0f}s)", flush=True)

    grid_rows = []
    for wR in WR_GRID:
        for wF in WF_GRID:
            Gcf, Gprev, did = run_method(arr, 5, wR, wF)
            dE, ramp, fat = curve_metrics(arr, Gcf, Gprev)
            grid_rows.append({"period": period, "wR": wR, "wF": wF, "carbon_t": float((E_obs + dE).sum()),
                              "ramp_mw": float(ramp.sum()), "fatigue_mw": float(fat.sum())})
    grid = pd.DataFrame(grid_rows)
    if knee is None:
        P = grid[["carbon_t", "ramp_mw", "fatigue_mw"]].to_numpy()
        nd = np.array([not np.any(np.all(P <= P[i], axis=1) & np.any(P < P[i], axis=1)) for i in range(len(P))])
        Q = P[nd]
        z = (Q - Q.min(axis=0)) / np.where(np.ptp(Q, axis=0) > 0, np.ptp(Q, axis=0), 1.0)
        k = int(np.argmin(np.linalg.norm(z, axis=1)))
        knee = tuple(grid[nd].iloc[k][["wR", "wF"]].astype(float))
    grid["selected_knee"] = (grid["wR"] == knee[0]) & (grid["wF"] == knee[1])
    print(f"[Stage 03] {period}: frontier done, knee wR={knee[0]}, wF={knee[1]} ({time.time() - t0:.0f}s)", flush=True)

    with open(twin_path, "rb") as f:
        twin = pickle.load(f)
    res = {}
    twin_cache = {}
    for m_i, name in enumerate(METHODS):
        if m_i == 5:
            Gcf, Gprev, did = run_method(arr, 5, knee[0], knee[1])
        else:
            Gcf, Gprev, did = run_method(arr, m_i)
        dE, ramp, fat = curve_metrics(arr, Gcf, Gprev)
        dT = twin_counterfactual(df, Gcf, Gprev, did, twin, twin_cache) if m_i > 0 else np.zeros(len(df))
        res[name] = {"dE_curve": dE, "dE_twin": dT, "ramp": ramp, "fat": fat, "did": did, "G": Gcf}
        print(f"[Stage 03] {period}: {name} done ({time.time() - t0:.0f}s)", flush=True)

    # aggregation
    keys = df["plant_id_epa"].to_numpy(np.int64) * 10_000_000 + df["hour_index"].to_numpy(np.int64)
    _, hcode = np.unique(keys, return_inverse=True)
    day_keys = df["plant_id_epa"].to_numpy(np.int64) * 100_000 + df["hour_index"].to_numpy(np.int64) // 24
    _, dcode = np.unique(day_keys, return_inverse=True)
    nd = dcode.max() + 1
    boot = np.random.default_rng(42).integers(0, nd, size=(1000, nd))
    hist = res["Historical dispatch"]
    h_E = np.bincount(dcode, weights=E_obs, minlength=nd)
    h_R = np.bincount(dcode, weights=hist["ramp"], minlength=nd)
    h_F = np.bincount(dcode, weights=hist["fat"], minlength=nd)
    hist_hour_E = np.bincount(hcode, weights=E_obs)
    hist_hour_R = np.bincount(hcode, weights=hist["ramp"])
    bench, plant_rows = [], []
    plants = df["plant_id_epa"].to_numpy()
    for name, r in res.items():
        Ec = E_obs + r["dE_curve"]
        Et = E_obs + r["dE_twin"]
        d_Ec = np.bincount(dcode, weights=Ec, minlength=nd)
        d_Et = np.bincount(dcode, weights=Et, minlength=nd)
        d_R = np.bincount(dcode, weights=r["ramp"], minlength=nd)
        d_F = np.bincount(dcode, weights=r["fat"], minlength=nd)
        bc = 100 * (h_E[boot].sum(1) - d_Ec[boot].sum(1)) / h_E[boot].sum(1)
        bt = 100 * (h_E[boot].sum(1) - d_Et[boot].sum(1)) / h_E[boot].sum(1)
        br = 100 * (h_R[boot].sum(1) - d_R[boot].sum(1)) / h_R[boot].sum(1)
        hourE = np.bincount(hcode, weights=Ec)
        hourR = np.bincount(hcode, weights=r["ramp"])
        moved = np.bincount(hcode, weights=r["did"].astype(float)) > 0
        dom = np.mean((hourE[moved] <= hist_hour_E[moved] + 1e-6) & (hourR[moved] <= hist_hour_R[moved] + 1e-6)) if moved.any() else np.nan
        bench.append({"period": period, "controller": name, "n_station_hours": int(hcode.max() + 1),
                      "n_station_hours_redispatched": int(moved.sum()),
                      "co2_t_curve": float(Ec.sum()), "co2_reduction_pct_curve": float(100 * (E_obs.sum() - Ec.sum()) / E_obs.sum()),
                      "co2_reduction_ci95_low_curve": float(np.percentile(bc, 2.5)), "co2_reduction_ci95_high_curve": float(np.percentile(bc, 97.5)),
                      "co2_saved_t_curve": float(E_obs.sum() - Ec.sum()),
                      "co2_reduction_pct_twin": float(100 * (E_obs.sum() - Et.sum()) / E_obs.sum()),
                      "co2_reduction_ci95_low_twin": float(np.percentile(bt, 2.5)), "co2_reduction_ci95_high_twin": float(np.percentile(bt, 97.5)),
                      "co2_saved_t_twin": float(E_obs.sum() - Et.sum()),
                      "ramp_mw": float(r["ramp"].sum()), "ramp_reduction_pct": float(100 * (hist["ramp"].sum() - r["ramp"].sum()) / hist["ramp"].sum()),
                      "ramp_reduction_ci95_low": float(np.percentile(br, 2.5)), "ramp_reduction_ci95_high": float(np.percentile(br, 97.5)),
                      "fatigue_proxy_mw": float(r["fat"].sum()), "fatigue_reduction_pct": float(100 * (hist["fat"].sum() - r["fat"].sum()) / hist["fat"].sum()),
                      "weak_dominance_share_of_redispatched_hours": float(dom) if dom == dom else np.nan,
                      "knee_wR": knee[0], "knee_wF": knee[1]})
        for p in np.unique(plants):
            m = plants == p
            if hist["ramp"][m].sum() <= 0:
                continue
            plant_rows.append({"period": period, "controller": name, "plant_id_epa": int(p), "state": df.loc[m, "state"].iloc[0],
                               "co2_reduction_pct_curve": float(100 * (E_obs[m].sum() - Ec[m].sum()) / E_obs[m].sum()),
                               "co2_reduction_pct_twin": float(100 * (E_obs[m].sum() - Et[m].sum()) / E_obs[m].sum()),
                               "ramp_reduction_pct": float(100 * (hist["ramp"][m].sum() - r["ramp"][m].sum()) / hist["ramp"][m].sum()),
                               "fatigue_reduction_pct": float(100 * (hist["fat"][m].sum() - r["fat"][m].sum()) / max(hist["fat"][m].sum(), 1e-9))})
    pdf = pd.DataFrame(plant_rows)
    sig = []
    for metric in ["co2_reduction_pct_curve", "co2_reduction_pct_twin", "ramp_reduction_pct", "fatigue_reduction_pct"]:
        pv = {}
        tmp = []
        for name in METHODS[1:]:
            v = pdf[pdf["controller"] == name].sort_values("plant_id_epa")[metric].to_numpy()
            nz = v[np.abs(v) > 1e-9]
            try:
                w, p = stats.wilcoxon(nz) if len(nz) >= 6 else (np.nan, 1.0)
            except Exception:
                w, p = np.nan, 1.0
            pv[name] = p
            tmp.append({"period": period, "metric": metric, "controller": name, "n_plants": int(len(v)),
                        "mean_plant_effect_pct": float(np.mean(v)), "median_plant_effect_pct": float(np.median(v)),
                        "share_plants_improved": float(np.mean(v > 1e-9)), "wilcoxon_stat": float(w) if w == w else np.nan, "wilcoxon_p": float(p)})
        items = sorted(pv.items(), key=lambda kv: kv[1]); run = 0.0; adj = {}
        for i, (k, p) in enumerate(items):
            run = max(run, min(1.0, p * (len(items) - i))); adj[k] = run
        for t in tmp:
            t["wilcoxon_p_holm"] = adj[t["controller"]]
        sig += tmp
    # solver check: potential-game equilibrium vs exact dual bisection on a sample
    gap = solver_gap_check(arr, knee)
    return pd.DataFrame(bench), grid, pdf, pd.DataFrame(sig), knee, df, arr, gap, curves


def solver_gap_check(arr, knee, n=400, seed=5):
    gs, ge = arr["grp_starts"], arr["grp_ends"]
    cand = [g for g in range(len(gs)) if arr["redisp"][gs[g]:ge[g]].sum() >= 2]
    rng = np.random.default_rng(seed)
    gaps = []
    for g in rng.choice(cand, size=min(n, len(cand)), replace=False):
        rows = np.arange(gs[g], ge[g]); rows = rows[arr["redisp"][rows] == 1]
        Gp = arr["Gobs_prev"][rows]; cap = arr["cap"][rows]; b = arr["cb"][rows]; c = arr["cc"][rows]
        D = arr["Gobs"][rows].sum()
        lb = np.maximum(arr["minload"][rows], Gp - arr["rr"][rows]); ub = np.minimum(cap, Gp + arr["rr"][rows])
        bad = lb > ub; lb[bad] = arr["minload"][rows][bad]; ub[bad] = cap[bad]
        if lb.sum() > D or ub.sum() < D:
            continue
        wR, wF = knee
        G = best_response_dispatch(arr["Gobs"][rows], Gp, lb, ub, b, c, cap, D, 1.0, wR, wF)

        def unit_best(lam):
            out = np.empty(len(rows))
            for i in range(len(rows)):
                xs = np.linspace(lb[i], ub[i], 2001)
                fv = b[i] * xs + c[i] * xs ** 2 + wR * np.abs(xs - Gp[i]) + wF * (xs - Gp[i]) ** 2 / cap[i] - lam * xs
                out[i] = xs[np.argmin(fv)]
            return out
        lo, hi = -5.0, 5.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if unit_best(mid).sum() < D:
                lo = mid
            else:
                hi = mid
        Gd = feasible_start(unit_best(0.5 * (lo + hi)), lb, ub, D)
        phi = lambda X: float(np.sum(b * X + c * X ** 2 + wR * np.abs(X - Gp) + wF * (X - Gp) ** 2 / cap))
        gaps.append((phi(G) - phi(Gd)) / max(abs(phi(Gd)), 1e-9))
    g = np.array(gaps)
    return {"n_checked": int(len(g)), "median_rel_gap": float(np.median(g)), "p99_rel_gap": float(np.percentile(g, 99)),
            "share_game_not_worse": float(np.mean(g <= 1e-6))}


def main():
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads TO 6;")
    con.execute("SET memory_limit = '6GB';")
    b1, g1, p1, s1, knee, _, _, gap1, c1 = evaluate_period(con, "Development 2022", "r.year = 2022", "year = 2021",
                                                          MODEL_DIR / "twin_split1.pkl", knee=None)
    b2, g2, p2, s2, _, df2, arr2, gap2, c2 = evaluate_period(con, "Test 2023-2025", "r.year BETWEEN 2023 AND 2025", "year = 2022",
                                                            MODEL_DIR / "twin_split2.pkl", knee=knee)
    pd.concat([b1, b2]).to_csv(OUT_RESULTS / "table_T4_pillar2_dispatch_benchmark.csv", index=False)
    pd.concat([g1, g2]).to_csv(OUT_RESULTS / "table_T4b_pillar2_pareto_frontier_grid.csv", index=False)
    pd.concat([p1, p2]).to_csv(OUT_RESULTS / "table_T4c_pillar2_plant_and_tech_breakdown.csv", index=False)
    pd.concat([s1, s2]).to_csv(OUT_RESULTS / "table_T4d_pillar2_significance_and_sensitivity.csv", index=False)
    pd.concat([c1.assign(period="Development 2022"), c2.assign(period="Test 2023-2025")]).to_csv(OUT_RESULTS / "table_T4f_unit_emission_curves.csv", index=False)
    print(f"[Stage 03] dispatch tables saved; pymoo comparison on sampled 2023-2025 station-hours ({time.time() - t0:.0f}s)", flush=True)
    pm = pymoo_comparison(df2, arr2)
    pm.to_csv(OUT_RESULTS / "table_T4e_pillar2_frontier_quality_vs_nsga2_moead.csv", index=False)
    log = {"stage": "03_pillar2_potential_game_dispatch", "day_stride": DAY_STRIDE, "knee_weights": {"wR": knee[0], "wF": knee[1]},
           "weight_grid": {"wR": WR_GRID.tolist(), "wF": WF_GRID.tolist()}, "solver_gap_2022": gap1, "solver_gap_2023_2025": gap2,
           "pymoo_summary": {"n_hours": int(len(pm)), "mean_hv_exact": float(pm["hv_exact_potential_game"].mean()),
                             "mean_hv_nsga2": float(pm["hv_nsga2"].mean()), "mean_hv_moead": float(pm["hv_moead"].mean()),
                             "share_exact_ge_nsga2": float(np.mean(pm["hv_exact_potential_game"] >= pm["hv_nsga2"] - 1e-9)),
                             "share_exact_ge_moead": float(np.mean(pm["hv_exact_potential_game"] >= pm["hv_moead"] - 1e-9))} if len(pm) else {},
           "elapsed_seconds": round(time.time() - t0, 1)}
    with open(OUT_LOGS / "03_pillar2_potential_game_morl_dispatch.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"[Stage 03] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
