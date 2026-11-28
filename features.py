"""Leakage-audited feature construction.

Three rules are enforced mechanically: no outcome-derived input (forbidden list in
the protocol); lags require exact one-hour spacing (a lag across a gap is missing,
never carried forward); unit characteristics come from the PREVIOUS reporting
year, so a test year never informs its own feature set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

KEYS = ["plant_id_epa", "emissions_unit_id_epa"]
EPOCH = pd.Timestamp("2000-01-01", tz="UTC")


def hour_index(timestamps: pd.Series) -> pd.Series:
    ts = pd.to_datetime(timestamps, utc=True)
    return ((ts - EPOCH) // pd.Timedelta("1h")).astype("int64")


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(frame.operating_datetime_utc, utc=True)
    frame["hour_index"] = hour_index(ts)
    frame["date_utc"] = ts.dt.floor("D")
    hour, doy, dow = ts.dt.hour, ts.dt.dayofyear, ts.dt.dayofweek
    frame["hour_sin"], frame["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    frame["season_sin"], frame["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    frame["dow_sin"], frame["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    return frame


def add_operational_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(KEYS + ["hour_index"]).reset_index(drop=True)
    grouped = frame.groupby(KEYS, observed=True, sort=False)
    exactly_one_hour = grouped.hour_index.diff().eq(1)
    previous_load = grouped.gross_load_mw.shift(1)
    previous_operating = grouped.operating_time_hours.shift(1)
    previous_load = previous_load.mask(previous_operating.eq(0), 0.0)
    frame["previous_load_mw"] = previous_load.where(exactly_one_hour)
    frame["load_change_mw"] = frame.gross_load_mw - frame.previous_load_mw
    frame["load_change_prev_mw"] = (frame.groupby(KEYS, observed=True, sort=False)
                                    .load_change_mw.shift(1).where(exactly_one_hour))
    frame["rolling_load_mean_6h"] = (frame.groupby(KEYS, observed=True, sort=False).gross_load_mw
                                     .transform(lambda s: s.shift(1).rolling(6, min_periods=3).mean()))
    frame["is_partial_hour"] = (frame.operating_time_hours > 0) & (frame.operating_time_hours < 1)
    was_off = previous_operating.eq(0) | previous_operating.isna() | ~exactly_one_hour
    frame["is_startup_hour"] = (frame.operating_time_hours > 0) & was_off
    operating = frame.operating_time_hours.gt(0)
    run_id = frame.is_startup_hour.astype("int64").groupby([frame.plant_id_epa, frame.emissions_unit_id_epa]).cumsum()
    position = frame.groupby(KEYS + [run_id.rename("run_id")], observed=True, sort=False).cumcount()
    frame["hours_since_start"] = np.where(operating, position, -1).astype("int64")
    return frame


def add_static_features(frame: pd.DataFrame, ops_characteristics: pd.DataFrame) -> pd.DataFrame:
    """Attach the PREVIOUS reporting year's operating characteristics."""
    ops = ops_characteristics.copy()
    ops["year"] = ops.report_year + 1
    columns = {"max_gross_load_mw": "capacity_mw_prev_year",
               "min_stable_load_factor": "min_stable_load_factor_prev_year",
               "heat_rate_at_max_load_factor_mmbtu_per_mwh": "heat_rate_at_max_load_prev_year",
               "ramp_up_rate_per_min": "ramp_up_rate_prev_year"}
    ops = (ops[["plant_id_epa", "emissions_unit_id_epa", "year", *columns]].rename(columns=columns)
           .drop_duplicates(["plant_id_epa", "emissions_unit_id_epa", "year"]))
    merged = frame.merge(ops, on=["plant_id_epa", "emissions_unit_id_epa", "year"], how="left", validate="many_to_one")
    assert len(merged) == len(frame)
    merged["load_factor"] = merged.gross_load_mw / merged.capacity_mw_prev_year
    return merged


def add_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Measured CO2 in tonnes, computed in float64. Never imputed; verified off hours are exactly zero."""
    frame["target_tonnes_co2"] = frame.co2_mass_tons.astype("float64") * config.SHORT_TON_TO_TONNE
    off = frame.operating_time_hours.eq(0)
    no_heat = frame.heat_content_mmbtu.isna() | frame.heat_content_mmbtu.eq(0)
    frame["is_verified_off_hour"] = off & no_heat
    frame["target_tonnes_co2"] = frame.target_tonnes_co2.mask(frame.is_verified_off_hour & frame.target_tonnes_co2.isna(), 0.0)
    frame["off_hour_with_heat_input"] = off & ~no_heat
    return frame


def build(frame: pd.DataFrame, ops_characteristics: pd.DataFrame, log=None) -> pd.DataFrame:
    frame = add_target(add_static_features(add_operational_features(add_time_features(frame.copy())), ops_characteristics))
    if log:
        log.info(f"features built: {len(frame)} unit-hours, {frame.shape[1]} columns")
    return frame


def leakage_audit(frame: pd.DataFrame, feature_names: list[str], source_frame: pd.DataFrame | None = None,
                  log=None) -> dict:
    """Mechanical checks that the feature matrix cannot see the outcome.

    Correlation is the wrong test (gross load is correlated with CO2 by physics);
    the test that separates leakage from physics is whether a univariate affine
    fit on the target reproduces the feature with essentially no residual.
    """
    config.assert_no_forbidden(feature_names)
    findings: dict = {"n_features": len(feature_names), "features": sorted(feature_names)}
    target = frame.target_tonnes_co2
    usable = target.notna()
    correlations, determinism = {}, {}
    for name in feature_names:
        series = frame[name]
        if not np.issubdtype(series.dtype, np.number):
            continue
        both = usable & series.notna()
        if both.sum() < 100:
            continue
        values = series[both].to_numpy(dtype=float)
        if np.nanstd(values) == 0:
            continue
        y = target[both].to_numpy(dtype=float)
        correlations[name] = float(np.corrcoef(values, y)[0, 1])
        design = np.column_stack([np.ones_like(y), y])
        beta = np.linalg.lstsq(design, values, rcond=None)[0]
        determinism[name] = float(np.std(values - design @ beta) / max(np.std(values), 1e-12))
    findings["target_correlation"] = correlations
    findings["deterministic_in_target"] = {k: v for k, v in determinism.items() if v < 1e-4}
    findings["high_correlation_but_not_deterministic"] = {
        k: v for k, v in correlations.items() if abs(v) > 0.99 and determinism.get(k, 1.0) >= 1e-4}
    basis = source_frame if source_frame is not None else frame
    ordered = basis.sort_values(KEYS + ["hour_index"])
    gap = ordered.groupby(KEYS, observed=True, sort=False).hour_index.diff().ne(1)
    findings["lagged_values_across_gaps"] = int((gap & ordered.previous_load_mw.notna()).sum())
    if log:
        log.info(f"leakage audit: {len(correlations)} features checked, "
                 f"{len(findings['deterministic_in_target'])} deterministic in the target, "
                 f"{findings['lagged_values_across_gaps']} lags across gaps")
    return findings
