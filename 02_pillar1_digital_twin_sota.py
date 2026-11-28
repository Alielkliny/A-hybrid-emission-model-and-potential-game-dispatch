"""
Stage 02: Physics-residual Shapley-stacked digital twin of hourly unit CO2 mass.

Components (all fitted on the training partition of each split only):
  * Eq. (1) thermodynamic prior per technology class, fitted by bounded non-linear least squares:
        E = G (alpha + beta exp(-gamma L)) + d_cold I_cold + d_warm I_warm + d_hot I_hot + eta H_hat
    with H_hat the expected heat input from the prior-year full-load heat rate (measured heat input
    is never used as a predictor because reported CO2 mass is derived from it);
  * K = 7 base learners: the prior, three physics-residual learners (Huber LightGBM, CatBoost,
    XGBoost) and three direct learners (LightGBM, XGBoost, CatBoost) on the same features;
  * stacking weights come from the last training year for temporal tests and from out-of-fold
    predictions of 3-fold grouped cross-validation over all training stations or states for the
    spatial tests (super-learner stacking);
  * exact Shapley values of the cooperative game v(S) = -MAE(mean prediction of coalition S) on an
    inner validation partition, with v(empty) = -MAE of the training mean; learners with a
    non-positive Shapley value are removed and the remaining learners receive non-negative weights
    summing to one that minimise validation MAE (Shapley-pruned constrained stacking). Pure
    Shapley-value weights are reported as an ablation.
Ablations retrain the complete stack without a feature group. Baselines receive the full feature set.
Inference: 1,000-replicate unit-week block bootstrap, Diebold-Mariano tests with Newey-West variance,
block-level Wilcoxon signed-rank tests, Holm adjustment within each split.
"""
import os
import json
import time
import pickle
import warnings
from itertools import combinations
from math import factorial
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

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import stats
from scipy.optimize import least_squares, minimize
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

numba.set_num_threads(6)
torch.set_num_threads(6)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
XGB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.7)

ROOT = Path(__file__).resolve().parents[1]
DATA_RESULTS = ROOT / "results" / "ci_si1"
# CI_SI1_OUT_SUBDIR sends tables, logs and models of a development-selection run to its own folder
OUT_SUBDIR = os.environ.get("CI_SI1_OUT_SUBDIR", "").strip()
OUT_RESULTS = DATA_RESULTS / OUT_SUBDIR if OUT_SUBDIR else DATA_RESULTS
OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_LOGS = OUT_RESULTS if OUT_SUBDIR else ROOT / "logs" / "ci_si1"
MODEL_DIR = OUT_RESULTS / ("models_quick" if os.environ.get("CI_SI1_QUICK") == "1" else "models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PANEL_PATH = DATA_RESULTS / "panel_multiunit_dev_reserved.parquet"
N_BOOT = int(os.environ.get("CI_SI1_NBOOT", "1000"))
N_FOLDS = 3
ONLY_SPLITS = [int(x) for x in os.environ.get("CI_SI1_SPLITS", "").split(",") if x.strip()]
QUICK = os.environ.get("CI_SI1_QUICK") == "1"

OPS = ["gross_load_mw", "load_factor", "previous_load_mw", "load_change_mw", "load_change_prev_mw",
       "rolling_load_mean_6h", "operating_time_hours", "hours_since_start", "is_startup_hour",
       "is_partial_hour", "capacity_mw_prev_year", "min_stable_load_factor_prev_year",
       "heat_rate_at_max_load_prev_year", "ramp_up_rate_prev_year"]
WEATHER = ["temperature_c", "dewpoint_c", "relative_humidity_pct", "wind_speed_m_s", "air_density_proxy",
           "temp_density_interaction"]
TIME = ["hour_sin", "hour_cos", "season_sin", "season_cos", "dow_sin", "dow_cos"]
TECH = ["tech_coal_steam", "tech_gas_combined_cycle", "tech_gas_combustion_turbine"]
PHYS = ["expected_heat_mmbtu_proxy", "stoichiometric_co2_proxy", "ramp_intensity", "rolling_volatility_proxy"]
START = ["start_cold", "start_warm", "start_hot", "offline_hours_before_start"]
SIB = ["sib_load_mw", "sib_n_online", "sib_load_change_mw", "unit_load_share_in_plant",
       "sibling_load_factor_diff", "sib_ramp_intensity"]
TE = ["te_sib_to_unit_168h"]
ENT = ["tsallis_q15_24h", "tsallis_q15_168h", "shannon_24h", "shannon_168h"]
FULL = OPS + WEATHER + TIME + TECH + PHYS + START + SIB + TE + ENT
CONVENTIONAL = OPS + WEATHER + TIME + TECH
# Candidate feature sets. The deployed set (CI_SI1_FEATURE_BASE) is chosen on the 2022 temporal validation split
# only and is then given to the stack and to every baseline alike.
BASE_DROPS = {"full": [], "no_entropy": ENT, "no_entropy_te": ENT + TE, "no_entropy_sibling": ENT + SIB}
BASE_NAME = os.environ.get("CI_SI1_FEATURE_BASE", "no_entropy")
BASE = [c for c in FULL if c not in BASE_DROPS[BASE_NAME]]
FEATURE_SETS = {"full": BASE}
if any(c in BASE for c in TE):
    FEATURE_SETS["no_te"] = [c for c in BASE if c not in TE]
if any(c in BASE for c in ENT):
    FEATURE_SETS["no_entropy"] = [c for c in BASE if c not in ENT]
else:
    FEATURE_SETS["with_entropy"] = BASE + ENT
FEATURE_SETS["no_info_sibling"] = [c for c in BASE if c not in TE + ENT + SIB]
FS_LABEL = {"full": "Proposed Shapley stack", "no_te": "Ablation: without transfer entropy",
            "no_entropy": "Ablation: without Tsallis and Shannon entropy",
            "with_entropy": "Ablation: with windowed Tsallis and Shannon entropy",
            "no_info_sibling": "Ablation: without information and sibling features"}
REQUIRED = ["target_tonnes_co2", "gross_load_mw", "load_factor", "capacity_mw_prev_year",
            "heat_rate_at_max_load_prev_year", "expected_heat_mmbtu_proxy"]
LEARNERS = ["Physics prior (Eq. 1)", "Physics-residual LightGBM (Huber)", "Physics-residual CatBoost",
            "Physics-residual XGBoost", "Direct LightGBM", "Direct XGBoost", "Direct CatBoost"]


# ---------------------------------------------------------------- Eq. (1) prior
def prior_model(theta, G, L, Ic, Iw, Ih, H):
    a, b, g, dc, dw, dh, eta = theta
    return G * (a + b * np.exp(-g * L)) + dc * Ic + dw * Iw + dh * Ih + eta * H


def fit_prior(df: pd.DataFrame, seed: int = 7) -> dict:
    params = {}
    rng = np.random.default_rng(seed)
    for tech in ["coal_steam", "gas_combined_cycle", "gas_combustion_turbine"]:
        sub = df[df["technology"] == tech]
        if len(sub) > 150000:
            sub = sub.iloc[rng.choice(len(sub), 150000, replace=False)]
        G = sub["gross_load_mw"].to_numpy(float)
        L = np.clip(sub["load_factor"].to_numpy(float), 0.0, 1.5)
        Ic, Iw, Ih = (sub[c].to_numpy(float) for c in ("start_cold", "start_warm", "start_hot"))
        H = sub["expected_heat_mmbtu_proxy"].to_numpy(float)
        y = sub["target_tonnes_co2"].to_numpy(float)
        x0 = np.array([0.3, 0.2, 3.0, 5.0, 5.0, 2.0, 0.02])
        lo = np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0])
        hi = np.array([3.0, 5.0, 20.0, 500.0, 500.0, 500.0, 0.2])
        res = least_squares(lambda th: prior_model(th, G, L, Ic, Iw, Ih, H) - y, x0, bounds=(lo, hi),
                            loss="soft_l1", f_scale=5.0, max_nfev=400)
        params[tech] = res.x.tolist()
    return params


def predict_prior(params: dict, df: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(df))
    for tech, th in params.items():
        m = (df["technology"] == tech).to_numpy()
        if m.any():
            s = df.loc[m]
            out[m] = prior_model(np.asarray(th), s["gross_load_mw"].to_numpy(float),
                                 np.clip(s["load_factor"].to_numpy(float), 0.0, 1.5),
                                 s["start_cold"].to_numpy(float), s["start_warm"].to_numpy(float),
                                 s["start_hot"].to_numpy(float), s["expected_heat_mmbtu_proxy"].to_numpy(float))
    return np.maximum(out, 0.0)


# ---------------------------------------------------------------- learners
def make_learners():
    return {
        "res_lgb": lgb.LGBMRegressor(objective="huber", alpha=4.0, n_estimators=220, learning_rate=0.045,
                                     num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, reg_alpha=3.0, reg_lambda=8.0, force_col_wise=True,
                                     num_threads=6, random_state=42, verbose=-1),
        "res_cat": CatBoostRegressor(loss_function="RMSE", iterations=220, learning_rate=0.05, depth=6,
                                     l2_leaf_reg=8.0, thread_count=6, random_seed=42, verbose=0),
        "res_xgb": xgb.XGBRegressor(n_estimators=200, learning_rate=0.045, max_depth=6, min_child_weight=30,
                                    subsample=0.8, colsample_bytree=0.8, reg_alpha=3.0, reg_lambda=8.0,
                                    tree_method="hist", device=XGB_DEVICE, random_state=42),
        "dir_lgb": lgb.LGBMRegressor(n_estimators=220, learning_rate=0.045, num_leaves=45, min_child_samples=30,
                                     reg_alpha=2.0, reg_lambda=5.0, force_col_wise=True, num_threads=6,
                                     random_state=101, verbose=-1),
        "dir_xgb": xgb.XGBRegressor(n_estimators=220, learning_rate=0.045, max_depth=6, min_child_weight=30,
                                    subsample=0.8, colsample_bytree=0.8, tree_method="hist", device=XGB_DEVICE,
                                    random_state=7),
        "dir_cat": CatBoostRegressor(iterations=220, learning_rate=0.05, depth=6, l2_leaf_reg=8.0, thread_count=6,
                                     random_seed=7, verbose=0),
    }


def fit_stack_members(df_fit, y_fit, prior_fit, feats):
    m = make_learners()
    X = df_fit[feats]
    m["res_lgb"].fit(X, y_fit - prior_fit)
    m["res_cat"].fit(X, y_fit - prior_fit)
    m["res_xgb"].fit(X, y_fit - prior_fit)
    m["dir_lgb"].fit(X, y_fit)
    m["dir_xgb"].fit(X, y_fit)
    m["dir_cat"].fit(X, y_fit)
    return m


def member_predictions(m, df, prior, feats):
    X = df[feats]
    return np.column_stack([
        prior,
        prior + m["res_lgb"].predict(X),
        prior + m["res_cat"].predict(X),
        prior + m["res_xgb"].predict(X),
        m["dir_lgb"].predict(X),
        m["dir_xgb"].predict(X),
        m["dir_cat"].predict(X),
    ])


def shapley_values(P_val: np.ndarray, y_val: np.ndarray, v_empty: float) -> np.ndarray:
    K = P_val.shape[1]
    cache = {(): v_empty}

    def v(S):
        if S not in cache:
            cache[S] = -float(np.mean(np.abs(y_val - np.maximum(P_val[:, list(S)].mean(axis=1), 0.0))))
        return cache[S]

    phi = np.zeros(K)
    for k in range(K):
        others = [j for j in range(K) if j != k]
        for r in range(K):
            wgt = factorial(r) * factorial(K - r - 1) / factorial(K)
            for S in combinations(others, r):
                phi[k] += wgt * (v(tuple(sorted(S + (k,)))) - v(S))
    return phi


def shapley_weights(phi: np.ndarray) -> np.ndarray:
    pos = np.maximum(phi, 0.0)
    return pos / pos.sum() if pos.sum() > 0 else np.ones_like(phi) / len(phi)


def slsqp_weights(P_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_val), size=min(len(y_val), 40000), replace=False)
    V, yv = P_val[idx], y_val[idx]
    K = V.shape[1]
    res = minimize(lambda w: np.mean(np.abs(yv - V @ w)), np.ones(K) / K, method="SLSQP",
                   bounds=[(0.0, 1.0)] * K, constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                   options={"maxiter": 200, "ftol": 1e-7})
    w = np.clip(res.x, 0, 1)
    return w / w.sum()


def train_predict_mlp(X_tr, y_tr, X_te, epochs=25, batch_size=8192):
    torch.manual_seed(42)
    y_mean, y_std = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1.0)
    model = nn.Sequential(nn.Linear(X_tr.shape[1], 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(),
                          nn.Linear(128, 1)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    xt = torch.from_numpy(X_tr.astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32)).unsqueeze(1).to(DEVICE)
    n = len(xt)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = nn.functional.huber_loss(model(xt[idx]), yt[idx], delta=1.0)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(X_te.astype(np.float32)).to(DEVICE)).squeeze(1).cpu().numpy()
    del xt, yt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.maximum(0.0, out * y_std + y_mean)


# ---------------------------------------------------------------- inference helpers
@njit(fastmath=True)
def block_sums(y, p, codes, nb):
    out = np.zeros((nb, 5))
    for i in range(len(y)):
        b = codes[i]
        d = y[i] - p[i]
        out[b, 0] += 1.0
        out[b, 1] += abs(d)
        out[b, 2] += d * d
        out[b, 3] += y[i]
        out[b, 4] += y[i] * y[i]
    return out


@njit(parallel=True, fastmath=True)
def boot_metrics(bs, boot_idx):
    nbt, nb = boot_idx.shape
    mae = np.empty(nbt)
    rmse = np.empty(nbt)
    r2 = np.empty(nbt)
    for k in prange(nbt):
        n = 0.0; sae = 0.0; sse = 0.0; sy = 0.0; sy2 = 0.0
        for j in range(nb):
            b = boot_idx[k, j]
            n += bs[b, 0]; sae += bs[b, 1]; sse += bs[b, 2]; sy += bs[b, 3]; sy2 += bs[b, 4]
        mae[k] = sae / max(n, 1.0)
        rmse[k] = np.sqrt(sse / max(n, 1.0))
        r2[k] = 1.0 - sse / max(sy2 - sy * sy / max(n, 1.0), 1e-9)
    return mae, rmse, r2


@njit(parallel=True, fastmath=True)
def boot_mae_diff(bs_a, bs_b, boot_idx):
    nbt, nb = boot_idx.shape
    out = np.empty(nbt)
    for k in prange(nbt):
        n = 0.0; sa = 0.0; sb = 0.0
        for j in range(nb):
            b = boot_idx[k, j]
            n += bs_a[b, 0]; sa += bs_a[b, 1]; sb += bs_b[b, 1]
        out[k] = 100.0 * (sa - sb) / max(sa, 1e-9)
    return out


def dm_test_nw(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float, int]:
    d = loss_a - loss_b
    n = len(d)
    dc = d - d.mean()
    L = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    gamma0 = float(np.dot(dc, dc) / n)
    s = gamma0
    for l in range(1, L + 1):
        s += 2.0 * (1.0 - l / (L + 1.0)) * float(np.dot(dc[l:], dc[:-l]) / n)
    if s <= 0:
        return 0.0, 1.0, L
    z = float(d.mean() / np.sqrt(s / n))
    return z, float(2.0 * stats.norm.sf(abs(z))), L


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, p * (m - i)))
        out[k] = run
    return out


def main():
    t0 = time.time()
    df = pd.read_parquet(PANEL_PATH)
    n0 = len(df)
    df = df.dropna(subset=REQUIRED + WEATHER).reset_index(drop=True)
    if QUICK:
        df = df.sample(n=40000, random_state=1).sort_values(["unit_key", "hour_index"]).reset_index(drop=True)
    print(f"[Stage 02] Panel rows {n0:,} -> {len(df):,} after required-field filter (CUDA {DEVICE})", flush=True)
    df["block_key"] = df["unit_key"].astype(np.int64) * 100000 + df["hour_index"].astype(np.int64) // 168
    df_dev = df[df["dataset_split"] == "dev"]
    df_test = df[df["dataset_split"] == "test"]

    rng = np.random.default_rng(20260916)
    heldout_plants = set(int(x) for x in rng.choice(sorted(df_dev["plant_id_epa"].unique()), size=7, replace=False))
    heldout_states = set(str(x) for x in rng.choice(sorted(df_dev["state"].unique()), size=4, replace=False))
    splits = {
        "Split 1 temporal (2022)": (df_dev[df_dev["year"] < 2022], df_dev[df_dev["year"] == 2022]),
        "Split 2 out-of-time (2023-2025)": (df_dev, df_test),
        "Split 3 unseen facilities": (df_dev[~df_dev["plant_id_epa"].isin(heldout_plants)],
                                      df_dev[df_dev["plant_id_epa"].isin(heldout_plants)]),
        "Split 4 unseen states": (df_dev[~df_dev["state"].isin(heldout_states)],
                                  df_dev[df_dev["state"].isin(heldout_states)]),
    }

    reg_rows, sig_rows, sub_rows, weight_rows, imp_rows = [], [], [], [], []
    split_meta = {}
    for split_idx, (split_name, (tr, te)) in enumerate(splits.items(), start=1):
        if ONLY_SPLITS and split_idx not in ONLY_SPLITS:
            continue
        ts = time.time()
        tr = tr.reset_index(drop=True)
        te = te.reset_index(drop=True)
        y_tr = tr["target_tonnes_co2"].to_numpy(float)
        y_te = te["target_tonnes_co2"].to_numpy(float)
        if "unseen" in split_name:
            # grouped V-fold cross-validation over all training groups (super-learner stacking):
            # whole states for the unseen-state test, whole stations for the unseen-station test
            gcol = "state" if "states" in split_name else "plant_id_epa"
            groups = sorted(tr[gcol].unique())
            folds = [set(groups[i::N_FOLDS]) for i in range(N_FOLDS)]
            fold_masks = [tr[gcol].isin(f).to_numpy() for f in folds]
            y_val = y_tr
            pr_oof = np.zeros(len(tr))
            for fm in fold_masks:
                pp = fit_prior(tr[~fm])
                pr_oof[fm] = predict_prior(pp, tr[fm])
            v_empty = -float(np.mean(np.abs(y_tr - y_tr.mean())))
            print(f"[Stage 02] {split_name}: {N_FOLDS}-fold grouped CV over {len(groups)} {gcol} groups; train {len(tr):,} test {len(te):,}", flush=True)
        else:
            ymax = int(tr["year"].max())
            fit_sub = tr[tr["year"] < ymax]
            val_sub = tr[tr["year"] == ymax]
            y_fit = fit_sub["target_tonnes_co2"].to_numpy(float)
            y_val = val_sub["target_tonnes_co2"].to_numpy(float)
            prior_params_fit = fit_prior(fit_sub)
            pr_fit, pr_val = predict_prior(prior_params_fit, fit_sub), predict_prior(prior_params_fit, val_sub)
            v_empty = -float(np.mean(np.abs(y_val - y_fit.mean())))
            print(f"[Stage 02] {split_name}: fit {len(fit_sub):,} val {len(val_sub):,} train {len(tr):,} test {len(te):,}", flush=True)
        prior_params_tr = fit_prior(tr)
        pr_tr, pr_te = predict_prior(prior_params_tr, tr), predict_prior(prior_params_tr, te)

        def validation_matrix(feats):
            if "unseen" in split_name:
                P = np.zeros((len(tr), len(LEARNERS)))
                for fm in fold_masks:
                    sub_fit = tr[~fm]
                    pp = fit_prior(sub_fit)
                    m_f = fit_stack_members(sub_fit, y_tr[~fm], predict_prior(pp, sub_fit), feats)
                    P[fm] = member_predictions(m_f, tr[fm], pr_oof[fm], feats)
                return P
            m_f = fit_stack_members(fit_sub, y_fit, pr_fit, feats)
            return member_predictions(m_f, val_sub, pr_val, feats)

        preds = {}
        saved = {}
        for fs_name, feats in FEATURE_SETS.items():
            P_val = validation_matrix(feats)
            phi = shapley_values(P_val, y_val, v_empty)
            keep = np.flatnonzero(phi > 0.0)
            if len(keep) == 0:
                keep = np.arange(P_val.shape[1])
            w = np.zeros(P_val.shape[1])
            w[keep] = slsqp_weights(P_val[:, keep], y_val)
            m_tr = fit_stack_members(tr, y_tr, pr_tr, feats)
            P_te = member_predictions(m_tr, te, pr_te, feats)
            stack = np.maximum(P_te @ w, 0.0)
            label = FS_LABEL[fs_name]
            preds[label] = stack
            for k, nm in enumerate(LEARNERS):
                weight_rows.append({"split": split_name, "feature_set": fs_name, "learner": nm,
                                    "shapley_value_neg_mae": float(phi[k]), "stack_weight": float(w[k]),
                                    "validation_mae_alone": float(np.mean(np.abs(y_val - np.maximum(P_val[:, k], 0))))})
            if fs_name == "full":
                w_eq = np.ones(len(w)) / len(w)
                w_sh = shapley_weights(phi)
                best = int(np.argmin([np.mean(np.abs(y_val - np.maximum(P_val[:, k], 0))) for k in range(P_val.shape[1])]))
                preds["Ablation: equal weights"] = np.maximum(P_te @ w_eq, 0.0)
                preds["Ablation: Shapley-value weights"] = np.maximum(P_te @ w_sh, 0.0)
                preds[f"Ablation: best single learner ({LEARNERS[best]})"] = np.maximum(P_te[:, best], 0.0)
                for k, nm in enumerate(LEARNERS):
                    weight_rows.append({"split": split_name, "feature_set": "full_shapley_weights", "learner": nm,
                                        "shapley_value_neg_mae": float(phi[k]), "stack_weight": float(w_sh[k]),
                                        "validation_mae_alone": np.nan})
                gain = pd.Series(m_tr["res_lgb"].booster_.feature_importance("gain"), index=feats)
                gain = gain / gain.sum()
                for rnk, (fn, gv) in enumerate(gain.sort_values(ascending=False).items(), 1):
                    imp_rows.append({"split": split_name, "rank": rnk, "feature": fn, "gain_share": float(gv)})
                if split_idx in (1, 2):
                    saved = {"prior_params": prior_params_tr, "weights": w.tolist(), "features": feats,
                             "members": m_tr, "shapley_values": phi.tolist()}
        preds["Physics prior alone (Eq. 1)"] = pr_te
        preds["Stoichiometric heat-rate proxy"] = te["stoichiometric_co2_proxy"].to_numpy(float)

        # baselines on the full feature set
        Xtr, Xte = tr[BASE], te[BASE]
        b_lgb = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.045, num_leaves=45, min_child_samples=30,
                                  reg_alpha=2.0, reg_lambda=5.0, force_col_wise=True, num_threads=6,
                                  random_state=42, verbose=-1).fit(Xtr, y_tr)
        b_xgb = xgb.XGBRegressor(n_estimators=220, learning_rate=0.045, max_depth=6, min_child_weight=30,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist", device=XGB_DEVICE,
                                 random_state=42).fit(Xtr, y_tr)
        b_cat = CatBoostRegressor(iterations=220, learning_rate=0.05, depth=6, l2_leaf_reg=8.0, thread_count=6,
                                  random_seed=42, verbose=0).fit(Xtr, y_tr)
        med = Xtr.median()
        sc_mu = Xtr.fillna(med).mean()
        sc_sd = Xtr.fillna(med).std().replace(0, 1.0)
        Ztr = ((Xtr.fillna(med) - sc_mu) / sc_sd).to_numpy(np.float32)
        Zte = ((Xte.fillna(med) - sc_mu) / sc_sd).to_numpy(np.float32)
        b_ridge = Ridge(alpha=50.0).fit(Ztr, y_tr)
        preds["LightGBM"] = np.maximum(b_lgb.predict(Xte), 0)
        preds["XGBoost"] = np.maximum(b_xgb.predict(Xte), 0)
        preds["CatBoost"] = np.maximum(b_cat.predict(Xte), 0)
        preds["Multilayer perceptron"] = train_predict_mlp(Ztr, y_tr, Zte)
        preds["Ridge regression"] = np.maximum(b_ridge.predict(Zte), 0)
        b_conv = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.045, num_leaves=45, min_child_samples=30,
                                   reg_alpha=2.0, reg_lambda=5.0, force_col_wise=True, num_threads=6,
                                   random_state=42, verbose=-1).fit(tr[CONVENTIONAL], y_tr)
        preds["LightGBM (conventional features)"] = np.maximum(b_conv.predict(te[CONVENTIONAL]), 0)

        if saved:
            with open(MODEL_DIR / f"twin_split{split_idx}.pkl", "wb") as f:
                pickle.dump(saved, f)

        # ------------------------------------------------ metrics and inference
        order = np.lexsort((te["hour_index"].to_numpy(), te["unit_key"].to_numpy()))
        _, codes = np.unique(te["block_key"].to_numpy(), return_inverse=True)
        codes = codes.astype(np.int64)
        nb = int(codes.max() + 1)
        boot_idx = np.random.default_rng(42).integers(0, nb, size=(N_BOOT, nb), dtype=np.int64)
        prop = preds["Proposed Shapley stack"]
        bs_prop = block_sums(y_te, prop, codes, nb)
        blk_mae_prop = bs_prop[:, 1] / np.maximum(bs_prop[:, 0], 1)
        dm_p, wx_p, tmp = {}, {}, []
        for name, p in preds.items():
            p = np.asarray(p, float)
            e = y_te - p
            bs = block_sums(y_te, p, codes, nb)
            mae_b, rmse_b, r2_b = boot_metrics(bs, boot_idx)
            reg_rows.append({
                "split": split_name, "model": name, "n_test": int(len(y_te)), "n_blocks": nb,
                "mae_tco2": float(np.mean(np.abs(e))), "mae_ci95_low": float(np.percentile(mae_b, 2.5)),
                "mae_ci95_high": float(np.percentile(mae_b, 97.5)),
                "rmse_tco2": float(np.sqrt(np.mean(e ** 2))), "rmse_ci95_low": float(np.percentile(rmse_b, 2.5)),
                "rmse_ci95_high": float(np.percentile(rmse_b, 97.5)),
                "medae_tco2": float(median_absolute_error(y_te, p)), "r2": float(r2_score(y_te, p)),
                "r2_ci95_low": float(np.percentile(r2_b, 2.5)), "r2_ci95_high": float(np.percentile(r2_b, 97.5)),
                "bias_tco2": float(np.mean(p - y_te)), "wape_pct": float(100 * np.sum(np.abs(e)) / np.sum(y_te)),
            })
            if name == "Proposed Shapley stack":
                continue
            z, pdm, L = dm_test_nw(np.abs(e)[order], np.abs(y_te - prop)[order])
            blk = bs[:, 1] / np.maximum(bs[:, 0], 1)
            try:
                wst, pw = stats.wilcoxon(blk - blk_mae_prop)
            except Exception:
                wst, pw = 0.0, 1.0
            diff_b = boot_mae_diff(bs, bs_prop, boot_idx)
            dm_p[name], wx_p[name] = pdm, pw
            tmp.append({"split": split_name, "comparator_model": name,
                        "mae_reduction_pct": float(100 * (np.mean(np.abs(e)) - np.mean(np.abs(y_te - prop))) / np.mean(np.abs(e))),
                        "mae_reduction_ci95_low": float(np.percentile(diff_b, 2.5)),
                        "mae_reduction_ci95_high": float(np.percentile(diff_b, 97.5)),
                        "dm_stat": z, "dm_p": pdm, "dm_nw_lag": L, "wilcoxon_stat": float(wst), "wilcoxon_p": float(pw),
                        "cohens_d_blocks": float(np.mean(blk - blk_mae_prop) / max(np.std(blk - blk_mae_prop, ddof=1), 1e-9))})
        hdm, hwx = holm(dm_p), holm(wx_p)
        for r in tmp:
            r["dm_p_holm"] = hdm[r["comparator_model"]]
            r["wilcoxon_p_holm"] = hwx[r["comparator_model"]]
            sig_rows.append(r)

        ev = te[["technology", "load_factor", "is_startup_hour", "is_partial_hour", "start_cold", "start_warm", "start_hot"]].copy()
        ev["y"] = y_te
        ev["regime"] = np.where(ev["start_cold"] + ev["start_warm"] + ev["start_hot"] > 0, "Measured start hour",
                       np.where((ev["is_startup_hour"] > 0) | (ev["is_partial_hour"] > 0), "Startup or partial hour",
                       np.where(ev["load_factor"] < 0.45, "Low load (below 45%)",
                       np.where(ev["load_factor"] < 0.75, "Mid load (45% to 75%)", "High load (75% or more)"))))
        for axis in ["technology", "regime"]:
            for g, s in ev.groupby(axis):
                if len(s) < 30:
                    continue
                idx = s.index.to_numpy()
                row = {"split": split_name, "axis": axis, "subgroup": str(g), "n_hours": int(len(s))}
                for name in ["Proposed Shapley stack", "LightGBM", "CatBoost", "Physics prior alone (Eq. 1)"]:
                    row[f"mae::{name}"] = float(np.mean(np.abs(s["y"].to_numpy() - np.asarray(preds[name])[idx])))
                sub_rows.append(row)
        split_meta[split_name] = {"n_train": int(len(tr)), "n_test": int(len(te)), "n_fit": int(len(fit_sub)) if "unseen" not in split_name else None,
                                  "n_val": int(len(val_sub)) if "unseen" not in split_name else int(len(tr)),
                                  "validation": "last training year" if "unseen" not in split_name else f"{N_FOLDS}-fold grouped CV", "prior_params": prior_params_tr,
                                  "seconds": round(time.time() - ts, 1)}
        print(f"[Stage 02] {split_name} done in {time.time() - ts:.0f}s; proposed MAE "
              f"{np.mean(np.abs(y_te - prop)):.3f}, LightGBM {np.mean(np.abs(y_te - preds['LightGBM'])):.3f}", flush=True)

    outputs = {"table_T3_regression_all_splits.csv": reg_rows, "table_T3b_regression_significance_tests.csv": sig_rows,
               "table_T3c_regression_subgroups_regimes.csv": sub_rows, "table_T3d_shapley_feature_and_stack_weights.csv": weight_rows,
               "table_T3e_residual_lgbm_feature_gain.csv": imp_rows}
    done_splits = set(split_meta)
    for fname, rows in outputs.items():
        new_df = pd.DataFrame(rows)
        path = OUT_RESULTS / fname
        if ONLY_SPLITS and path.exists():
            old_df = pd.read_csv(path)
            new_df = pd.concat([old_df[~old_df["split"].isin(done_splits)], new_df], ignore_index=True)
            order = {k: i for i, k in enumerate(["Split 1 temporal (2022)", "Split 2 out-of-time (2023-2025)", "Split 3 unseen facilities", "Split 4 unseen states"])}
            new_df = new_df.sort_values("split", key=lambda c: c.map(order), kind="stable")
        new_df.to_csv(path, index=False)
    if ONLY_SPLITS:
        old_log_path = OUT_LOGS / "02_pillar1_digital_twin_sota.json"
        if old_log_path.exists():
            old_meta = json.loads(old_log_path.read_text(encoding="utf-8")).get("splits", {})
            old_meta.update(split_meta)
            split_meta = old_meta
    log = {"stage": "02_pillar1_digital_twin_sota", "n_bootstrap": N_BOOT, "feature_base": BASE_NAME,
           "features_full": BASE, "features_candidate_all": FULL,
           "features_conventional": CONVENTIONAL, "heldout_plants": sorted(heldout_plants),
           "heldout_states": sorted(heldout_states), "splits": split_meta,
           "elapsed_seconds": round(time.time() - t0, 1)}
    with open(OUT_LOGS / "02_pillar1_digital_twin_sota.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"[Stage 02] Finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
