"""Dataset validation: the checks run before any modelling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

KEYS = ["plant_id_epa", "emissions_unit_id_epa", "operating_datetime_utc"]
EXPECTED_COLUMNS = ["plant_id_epa", "emissions_unit_id_epa", "plant_id_eia", "state",
                    "operating_datetime_utc", "operating_time_hours", "gross_load_mw", "co2_mass_tons",
                    "co2_mass_measurement_code", "heat_content_mmbtu", "year"]


def schema_and_keys(frame: pd.DataFrame, log=None) -> dict:
    missing = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    duplicates = int(frame.duplicated(KEYS).sum())
    result = {"rows": int(len(frame)), "missing_expected_columns": missing,
              "duplicate_primary_keys": duplicates,
              "units_present": int(frame.groupby(["plant_id_epa", "emissions_unit_id_epa"], observed=True).ngroups),
              "plants_present": int(frame.plant_id_epa.nunique()),
              "years_present": sorted(int(y) for y in frame.year.unique())}
    if log:
        log.check("schema_has_expected_columns", not missing, f"missing: {missing}")
        log.check("primary_key_unique", duplicates == 0, f"{duplicates} duplicate plant/unit/hour keys")
    return result


def physical_ranges(frame: pd.DataFrame, log=None) -> dict:
    operating = frame.operating_time_hours.eq(1) & frame.gross_load_mw.gt(0) & frame.co2_mass_tons.gt(0)
    factor = (frame.loc[operating, "co2_mass_tons"].astype(float) * config.SHORT_TON_TO_TONNE
              / frame.loc[operating, "gross_load_mw"].astype(float))
    checks = {"negative_gross_load": int(frame.gross_load_mw.lt(0).sum()),
              "negative_co2": int(frame.co2_mass_tons.lt(0).sum()),
              "operating_time_outside_0_1": int(((frame.operating_time_hours < 0) | (frame.operating_time_hours > 1)).sum()),
              "implied_factor_tonnes_per_mwh": {"n": int(operating.sum()),
                                                "median": float(factor.median()) if operating.any() else None,
                                                "share_above_3": float(factor.gt(3).mean()) if operating.any() else None}}
    if log:
        log.check("no_negative_gross_load", checks["negative_gross_load"] == 0)
        log.check("no_negative_co2", checks["negative_co2"] == 0)
        log.check("operating_time_within_0_1", checks["operating_time_outside_0_1"] == 0)
        share = checks["implied_factor_tonnes_per_mwh"]["share_above_3"]
        log.check("implied_emission_factor_physically_plausible", share is None or share < 0.01,
                  f"median {checks['implied_factor_tonnes_per_mwh']['median']}")
    return checks


def time_alignment(frame: pd.DataFrame, log=None) -> dict:
    ordered = frame.sort_values(["plant_id_epa", "emissions_unit_id_epa", "operating_datetime_utc"])
    spacing = (ordered.groupby(["plant_id_epa", "emissions_unit_id_epa"], observed=True)
               .operating_datetime_utc.diff().dt.total_seconds() / 3600.0).dropna()
    result = {"share_exactly_one_hour": float((spacing == 1).mean()), "n_gaps": int((spacing > 1).sum()),
              "n_backwards_or_duplicate": int((spacing <= 0).sum()),
              "note": ("EPA reports in local standard time with no DST shift, so a reporting year's UTC "
                       "window extends into the following January; timestamps are kept in UTC.")}
    if log:
        log.check("no_backwards_or_duplicate_hours", result["n_backwards_or_duplicate"] == 0)
        log.check("hour_spacing_is_regular", result["share_exactly_one_hour"] > 0.98,
                  f"{100*result['share_exactly_one_hour']:.2f}% of steps are exactly one hour")
    return result


def missingness(frame: pd.DataFrame, columns: list[str], log=None) -> dict:
    operating = frame.operating_time_hours.gt(0)
    result = {"per_column": {c: {"missing": int(frame[c].isna().sum()), "share": float(frame[c].isna().mean())}
                             for c in columns if c in frame},
              "missing_target_while_operating": int((operating & frame.co2_mass_tons.isna()).sum()),
              "missing_target_while_off": int((~operating & frame.co2_mass_tons.isna()).sum())}
    if log:
        log.info(f"missingness: target missing while operating = {result['missing_target_while_operating']}, "
                 f"while off = {result['missing_target_while_off']}")
    return result


def target_conversion(frame: pd.DataFrame, log=None) -> dict:
    sample = frame.loc[frame.co2_mass_tons.notna()].head(100_000)
    implied = sample.target_tonnes_co2.astype("float64") / sample.co2_mass_tons.astype("float64").replace(0, np.nan)
    ratio = float(implied.dropna().median()) if len(implied.dropna()) else np.nan
    if log:
        log.check("short_ton_to_tonne_conversion_applied",
                  np.isnan(ratio) or abs(ratio - config.SHORT_TON_TO_TONNE) < 1e-9, f"observed ratio {ratio}")
    return {"expected_ratio": config.SHORT_TON_TO_TONNE, "observed_median_ratio": ratio}


def reserved_years_untouched(frame: pd.DataFrame, log=None) -> dict:
    present = sorted(set(int(y) for y in frame.year.unique()) & set(config.reserved_years()))
    if log:
        log.check("reserved_years_absent_from_development_data", not present,
                  f"reserved years found in development frame: {present}")
    return {"present_in_frame": present}
