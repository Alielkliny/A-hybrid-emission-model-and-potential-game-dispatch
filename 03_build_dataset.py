"""Stage 03 - weather acquisition, linkage, features, validation.

Downloads the ISD-Lite station-years for the cohort's plants (with the station
quality gate and bounded gap filling of protocol amendments A1-A2), builds the
hourly panel and writes it as two physically separate files: development years
and sealed reserved years. Only stage 10 opens the reserved file.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from ecr import config, features, paths, validate, weather
from ecr.runlog import StageLog, dump_json


def load_cohort_hours(units: pd.DataFrame, years: list[int], log) -> pd.DataFrame:
    import duckdb

    files = [paths.cems_year_file(y) for y in years if paths.cems_year_file(y).exists()]
    file_list = ", ".join(f"'{f.as_posix()}'" for f in files)
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET enable_progress_bar=false")
    con.register("cohort_keys", units[["plant_id_epa", "emissions_unit_id_epa"]].drop_duplicates())
    frame = con.execute(f"""
        SELECT c.* FROM read_parquet([{file_list}]) c
        JOIN cohort_keys k ON c.plant_id_epa = k.plant_id_epa
                          AND c.emissions_unit_id_epa = k.emissions_unit_id_epa
    """).df()
    con.close()
    before = frame.memory_usage(deep=True).sum() / 1e9
    for column in ("gross_load_mw", "co2_mass_tons", "heat_content_mmbtu", "operating_time_hours"):
        frame[column] = frame[column].astype("float32")
    for column, dtype in (("plant_id_epa", "int32"), ("plant_id_eia", "int32"), ("year", "int16")):
        frame[column] = frame[column].astype(dtype)
    log.info(f"cohort hours loaded: {len(frame)} rows across {len(files)} years "
             f"({before:.2f} GB -> {frame.memory_usage(deep=True).sum()/1e9:.2f} GB)")
    return frame


def build_weather(units: pd.DataFrame, candidates: pd.DataFrame, years: list[int], rule: dict, log):
    development = config.development_years()
    cohort_plants = set(units.plant_id_eia.dropna().astype(int))
    candidates = candidates[candidates.plant_id_eia.isin(cohort_plants)].copy()
    log.info(f"weather candidates restricted to {len(cohort_plants)} cohort plants")

    nearest = candidates[candidates.station_rank == 0]
    panel, manifest, missing, duplicates = weather.build_station_panel(
        [(s, y) for s in nearest.station_id.unique() for y in years], log=log)
    coverage = weather.station_coverage(panel, development)
    failing = set(coverage.loc[coverage.hourly_coverage < rule["min_station_hourly_coverage"], "station_id"])
    needs_fallback = nearest[nearest.station_id.isin(failing)].plant_id_eia.unique()
    if len(needs_fallback):
        extra = candidates[candidates.plant_id_eia.isin(needs_fallback) & (candidates.station_rank > 0)
                           & (candidates.distance_km <= rule["max_station_distance_km"])]
        log.info(f"fetching {extra.station_id.nunique()} fallback stations for {len(needs_fallback)} plants")
        if len(extra):
            extra_panel, extra_manifest, extra_missing, extra_dup = weather.build_station_panel(
                [(s, y) for s in extra.station_id.unique() for y in years], log=log)
            panel = pd.concat([panel, extra_panel], ignore_index=True)
            repeated = int(panel.duplicated(["station_id", "observation_utc"]).sum())
            panel = panel.drop_duplicates(["station_id", "observation_utc"], keep="first")
            manifest += extra_manifest
            missing += extra_missing
            duplicates += extra_dup + repeated
            coverage = weather.station_coverage(panel, development)

    chosen, choice_audit = weather.choose_stations(candidates, coverage, rule["min_station_hourly_coverage"],
                                                   rule["max_station_distance_km"], log=log)
    panel = panel[panel.station_id.isin(set(chosen.station_id))].copy()
    filled, fill_audit = weather.fill_short_gaps(panel, int(rule["max_weather_gap_fill_hours"]), log=log)
    dump_json(paths.SOURCE_METADATA / "weather_manifest_cohort.json", manifest)
    return filled, chosen, {"station_choice": choice_audit, "gap_filling": fill_audit,
                            "missing_station_years": missing, "duplicate_station_hours_dropped": duplicates,
                            "manifest_entries": len(manifest)}


def main() -> None:
    with StageLog("03_build_dataset", "Cohort hourly panel: weather acquisition, linkage, features, validation") as log:
        units = pd.read_parquet(paths.INTERIM / "cohort_units.parquet")
        candidates = pd.read_parquet(paths.INTERIM / "station_candidates.parquet")
        ops = pd.read_parquet(paths.RAW_PUDL / config.pudl_filename("ops_characteristics"))
        years, rule = config.years_all(), config.get("cohort", "rule")

        hourly = load_cohort_hours(units, years, log)
        hourly["emissions_unit_id_epa"] = hourly.emissions_unit_id_epa.astype(str)
        hourly["operating_datetime_utc"] = pd.to_datetime(hourly.operating_datetime_utc, utc=True)

        station_panel, chosen, quality_audit = build_weather(units, candidates, years, rule, log)
        chosen.to_parquet(paths.INTERIM / "chosen_stations.parquet", index=False)
        unit_station = (units[["plant_id_epa", "plant_id_eia"]].drop_duplicates("plant_id_epa")
                        .merge(chosen[["plant_id_eia", "station_id", "distance_km"]], on="plant_id_eia", how="left"))
        log.check("every_plant_has_a_station", unit_station.station_id.notna().all())

        linked, weather_audit = weather.link_to_units(hourly, station_panel, unit_station, log=log)
        weather_audit.update(quality_audit)
        match_rate = weather_audit["matched_station_hours"] / weather_audit["unit_hours"]
        log.check("weather_matched_for_most_unit_hours", match_rate > 0.90, f"match rate {match_rate:.4f}", fatal=False)
        lo, hi = weather_audit["temperature_range_c"]
        log.check("temperature_physically_plausible", -60 < lo and hi < 60, f"range [{lo}, {hi}] C")

        panel = features.build(linked, ops, log=log)
        panel = panel.merge(units[["plant_id_epa", "emissions_unit_id_epa", "technology", "capacity_mw_effective",
                                   "plant_name_eia", "state"]].rename(columns={"state": "cohort_state"}),
                            on=["plant_id_epa", "emissions_unit_id_epa"], how="left", validate="many_to_one")
        unit_keys = (panel[["plant_id_epa", "emissions_unit_id_epa"]].drop_duplicates()
                     .sort_values(["plant_id_epa", "emissions_unit_id_epa"]).reset_index(drop=True)
                     .reset_index().rename(columns={"index": "unit_key"}))
        panel = panel.merge(unit_keys, on=["plant_id_epa", "emissions_unit_id_epa"], how="left")
        plant_keys = (panel[["plant_id_epa"]].drop_duplicates().sort_values("plant_id_epa")
                      .reset_index(drop=True).reset_index().rename(columns={"index": "plant_key"}))
        panel = panel.merge(plant_keys, on="plant_id_epa", how="left")
        fallback = (panel[panel.year.isin(config.development_years())]
                    .groupby("unit_key", observed=True).gross_load_mw.max().rename("capacity_fallback_mw"))
        panel = panel.merge(fallback, on="unit_key", how="left")
        used_fallback = int(panel.capacity_mw_prev_year.isna().sum())
        panel["load_factor"] = panel.load_factor.fillna(panel.gross_load_mw / panel.capacity_fallback_mw)

        schema = validate.schema_and_keys(panel, log=log)
        ranges = validate.physical_ranges(panel, log=log)
        timing = validate.time_alignment(panel, log=log)
        gaps = validate.missingness(panel, ["gross_load_mw", "co2_mass_tons", "temperature_c",
                                            "dewpoint_c", "wind_speed_m_s", "capacity_mw_prev_year"], log=log)
        conversion = validate.target_conversion(panel, log=log)

        if "weather_filled" not in panel:
            panel["weather_filled"] = False
        by_year = (panel.assign(_has=panel.temperature_c.notna(), _filled=panel.weather_filled.fillna(False))
                   .groupby("year", observed=True)
                   .agg(unit_hours=("_has", "size"), with_temperature=("_has", "sum"), interpolated=("_filled", "sum"))
                   .reset_index())
        by_year["coverage"] = by_year.with_temperature / by_year.unit_hours
        by_year["interpolated_share"] = by_year.interpolated / by_year.unit_hours
        log.info("weather coverage by year: " + ", ".join(f"{int(r.year)}={r.coverage:.3f}" for r in by_year.itertuples()))
        dev_cov = by_year[by_year.year.isin(config.development_years())].coverage.min()
        log.check("development_years_have_high_weather_coverage", dev_cov > 0.93, f"lowest {dev_cov:.4f}")

        reserved_years = set(config.reserved_years())
        development = panel[~panel.year.isin(reserved_years)].copy()
        reserved = panel[panel.year.isin(reserved_years)].copy()
        validate.reserved_years_untouched(development, log=log)
        dev_path, res_path = paths.PROCESSED / "cohort_hourly_development.parquet", paths.PROCESSED / "cohort_hourly_reserved.parquet"
        development.to_parquet(dev_path, index=False)
        reserved.to_parquet(res_path, index=False)
        log.info(f"development panel {len(development)} rows; reserved panel {len(reserved)} rows (sealed)")

        log.finish({"schema": schema, "physical_ranges": ranges, "time_alignment": timing, "missingness": gaps,
                    "target_conversion": conversion, "weather_link": weather_audit,
                    "weather_coverage_by_year": by_year.to_dict(orient="records"),
                    "panel_rows_total": int(len(panel)), "development_rows": int(len(development)),
                    "reserved_rows": int(len(reserved)), "units": int(panel.unit_key.nunique()),
                    "plants": int(panel.plant_key.nunique()),
                    "technology_counts": panel.drop_duplicates("unit_key").technology.value_counts().to_dict(),
                    "capacity_fallback_unit_hours": used_fallback,
                    "total_measured_tonnes": float(panel.target_tonnes_co2.sum()),
                    "artifacts": {"development": paths.rel(dev_path), "reserved": paths.rel(res_path)}},
                   inputs=[paths.PROTOCOL, paths.INTERIM / "cohort_units.parquet"])


if __name__ == "__main__":
    main()
