"""Rule-based cohort construction with an audited EPA-EIA crosswalk.

Two things this module refuses to do, because both would be invalidating:
assign a technology from a plant name (technology comes from the EPA-CAMD/EIA
crosswalk joined to EIA-860, and a unit whose generators disagree is excluded and
counted), and choose units by model performance (plants are ranked inside a
stratum by recorded operating hours, fixed before any model exists).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, paths

TECHNOLOGY_MAP = {
    "Conventional Steam Coal": "coal_steam",
    "Natural Gas Fired Combined Cycle": "gas_combined_cycle",
    "Natural Gas Fired Combustion Turbine": "gas_combustion_turbine",
}
PRIME_MOVER_MAP = {
    ("ST", "coal"): "coal_steam",
    ("CA", "gas"): "gas_combined_cycle",
    ("CT", "gas"): "gas_combined_cycle",
    ("CS", "gas"): "gas_combined_cycle",
    ("GT", "gas"): "gas_combustion_turbine",
}
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def unit_year_activity(years: list[int], log=None) -> pd.DataFrame:
    """One row per EPA emissions unit and reporting year, straight off the local files."""
    import duckdb

    files = [paths.cems_year_file(y) for y in years]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"CEMS year files not acquired: {missing}")
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET enable_progress_bar=false")
    file_list = ", ".join(f"'{f.as_posix()}'" for f in files)
    frame = con.execute(f"""
        SELECT plant_id_epa, emissions_unit_id_epa,
               any_value(plant_id_eia) AS plant_id_eia, any_value(state) AS state, year,
               count(*) AS rows_total,
               sum(CASE WHEN operating_time_hours > 0 THEN 1 ELSE 0 END) AS operating_rows,
               sum(coalesce(operating_time_hours, 0)) AS operating_hours,
               sum(CASE WHEN co2_mass_measurement_code = 'Measured' AND operating_time_hours = 1
                        THEN 1 ELSE 0 END) AS measured_full_hours,
               sum(coalesce(co2_mass_tons, 0)) AS co2_short_tons,
               max(gross_load_mw) AS max_gross_load_mw,
               min(operating_datetime_utc) AS first_hour_utc,
               max(operating_datetime_utc) AS last_hour_utc
        FROM read_parquet([{file_list}])
        GROUP BY plant_id_epa, emissions_unit_id_epa, year
    """).df()
    con.close()
    if log:
        log.info(f"unit-year activity: {len(frame)} rows, {frame.plant_id_epa.nunique()} EPA plants, "
                 f"{frame.year.nunique()} years")
    return frame


def technology_assignment(years: list[int], log=None) -> tuple[pd.DataFrame, dict]:
    """One technology per EPA unit, with match quality recorded."""
    crosswalk = pd.read_parquet(paths.RAW_PUDL / config.pudl_filename("crosswalk"))
    generators = pd.read_parquet(
        paths.RAW_PUDL / config.pudl_filename("generators_860"),
        columns=["plant_id_eia", "generator_id", "report_date", "prime_mover_code",
                 "fuel_type_code_pudl", "technology_description", "capacity_mw",
                 "minimum_load_mw", "operational_status_code"],
    )
    generators["report_year"] = pd.to_datetime(generators.report_date).dt.year
    generators = generators[generators.report_year.between(min(years), max(years))]
    generators = (generators.sort_values("report_year")
                  .groupby(["plant_id_eia", "generator_id"], as_index=False, observed=True).last())
    generators["tech_from_description"] = generators.technology_description.map(TECHNOLOGY_MAP)
    generators["tech_from_prime_mover"] = [PRIME_MOVER_MAP.get((pm, ft)) for pm, ft in
                                           zip(generators.prime_mover_code, generators.fuel_type_code_pudl)]
    links = (crosswalk.loc[crosswalk.report_year.between(min(years), max(years)),
                           ["plant_id_epa", "emissions_unit_id_epa", "plant_id_eia", "generator_id"]]
             .dropna(subset=["generator_id"]).drop_duplicates())
    linked = links.merge(generators, on=["plant_id_eia", "generator_id"], how="left")

    records = []
    for (plant_epa, unit), frame in linked.groupby(["plant_id_epa", "emissions_unit_id_epa"], observed=True):
        technologies = set(frame.tech_from_description.dropna())
        cross_check = set(frame.tech_from_prime_mover.dropna())
        if len(technologies) == 1:
            technology, quality = technologies.pop(), "unique_technology"
        elif not technologies:
            technology, quality = None, "no_mapped_technology"
        else:
            technology, quality = None, "conflicting_technology"
        records.append({
            "plant_id_epa": plant_epa, "emissions_unit_id_epa": unit,
            "plant_id_eia": frame.plant_id_eia.iloc[0], "technology": technology,
            "match_quality": quality, "n_generators_linked": frame.generator_id.nunique(),
            "prime_mover_agrees": bool(technology is not None and len(cross_check) == 1
                                       and next(iter(cross_check)) == technology),
            "capacity_mw": float(frame.capacity_mw.sum()) if frame.capacity_mw.notna().any() else np.nan,
            "technology_descriptions": "|".join(sorted(set(frame.technology_description.dropna()))),
        })
    assignment = pd.DataFrame.from_records(records)
    assigned = assignment[assignment.technology.notna()]
    audit = {
        "crosswalk_rows_in_window": int(len(links)),
        "epa_units_linked": int(len(assignment)),
        "match_quality_counts": assignment.match_quality.value_counts().to_dict(),
        "units_with_multiple_generators": int((assignment.n_generators_linked > 1).sum()),
        "prime_mover_agreement_rate_among_assigned": float(assigned.prime_mover_agrees.mean()) if len(assigned) else None,
        "technology_counts": assignment.technology.value_counts(dropna=False).to_dict(),
        "rule": ("A unit is assigned a technology only when every linked EIA generator maps to the "
                 "same stratum; conflicts are excluded and counted, never resolved by vote or name."),
    }
    if log:
        log.info(f"technology assignment: {audit['match_quality_counts']}; "
                 f"prime-mover cross-check agreement {audit['prime_mover_agreement_rate_among_assigned']}")
    return assignment, audit


def nearest_stations(plants: pd.DataFrame, years: list[int], max_distance_km: float,
                     n_candidates: int = 3, active_tolerance_days: int = 60, log=None) -> pd.DataFrame:
    """Nearest ISD stations active over the study window, with fallback candidates.

    The inventory's END column is bounded by NOAA's refresh date, so the rule is
    "began before the study window and was still reporting at the inventory's own
    horizon", and the horizon is recorded so a shortfall is visible.
    """
    stations = pd.read_csv(paths.RAW / "isd-history.csv", dtype={"USAF": str, "WBAN": str})
    begins = pd.to_datetime(stations.BEGIN.astype(str), format="%Y%m%d", errors="coerce")
    ends = pd.to_datetime(stations.END.astype(str), format="%Y%m%d", errors="coerce")
    study_start, study_end = pd.Timestamp(f"{min(years)}-01-01"), pd.Timestamp(f"{max(years)}-12-31")
    horizon = ends.max()
    required_end = min(study_end, horizon - pd.Timedelta(days=active_tolerance_days))
    keep = ((begins <= study_start) & (ends >= required_end) & stations.LAT.notna()
            & stations.LON.notna() & stations.USAF.ne("999999"))
    stations = stations[keep].copy()
    if stations.empty:
        raise RuntimeError(f"no ISD station spans {study_start.date()} to {required_end.date()}")
    stations["station_id"] = stations.USAF + "-" + stations.WBAN

    rows = []
    for plant in plants.itertuples():
        distance = haversine_km(plant.latitude, plant.longitude, stations.LAT.values, stations.LON.values)
        for rank, idx in enumerate(np.argsort(distance)[:n_candidates]):
            rows.append({"plant_id_eia": int(plant.plant_id_eia), "station_rank": rank,
                         "station_id": stations.station_id.iloc[idx],
                         "station_name": stations["STATION NAME"].iloc[idx],
                         "station_lat": float(stations.LAT.iloc[idx]), "station_lon": float(stations.LON.iloc[idx]),
                         "distance_km": float(distance[idx])})
    frame = pd.DataFrame(rows)
    frame["within_cap"] = frame.distance_km <= max_distance_km
    frame.attrs.update({"inventory_horizon": str(horizon.date()), "required_end": str(required_end.date()),
                        "weather_shortfall_days": int((study_end - horizon).days)})
    if log:
        primary = frame[frame.station_rank == 0]
        log.info(f"station inventory: {len(stations)} stations active through {required_end.date()} "
                 f"(horizon {horizon.date()}, {max((study_end - horizon).days, 0)} days short of study end)")
        log.info(f"station assignment: {len(primary)} plants, median {primary.distance_km.median():.1f} km, "
                 f"{int((~primary.within_cap).sum())} beyond {max_distance_km} km")
    return frame


def select_cohort(activity: pd.DataFrame, assignment: pd.DataFrame, plants: pd.DataFrame,
                  stations: pd.DataFrame, log=None) -> tuple[pd.DataFrame, dict]:
    rule = config.get("cohort", "rule")
    required_years = list(rule["required_years"])
    flow: list[dict] = []

    def record(step: str, units: pd.DataFrame, note: str = "") -> None:
        flow.append({"step": step,
                     "epa_units": int(len(units.drop_duplicates(["plant_id_epa", "emissions_unit_id_epa"]))),
                     "epa_plants": int(units.plant_id_epa.nunique()), "note": note})
        if log:
            log.info(f"selection [{step}] units={flow[-1]['epa_units']} plants={flow[-1]['epa_plants']} {note}")

    units = activity.drop_duplicates(["plant_id_epa", "emissions_unit_id_epa"])[["plant_id_epa", "emissions_unit_id_epa"]]
    record("all_units_in_cems_window", units)

    hours = activity[activity.year.isin(required_years)].pivot_table(
        index=["plant_id_epa", "emissions_unit_id_epa"], columns="year", values="operating_hours",
        aggfunc="sum", observed=True).reindex(columns=required_years)
    qualifies = (hours.fillna(0) >= rule["min_operating_hours_per_year"]).all(axis=1)
    units = hours.index[qualifies].to_frame(index=False)
    record("operating_hours_in_every_required_year", units,
           f">= {rule['min_operating_hours_per_year']} h in each of {required_years}")

    units = units.merge(assignment, on=["plant_id_epa", "emissions_unit_id_epa"], how="left")
    units = units[units.technology.isin(rule["technology_strata"])]
    record("audited_technology_in_strata", units)

    observed_max = (activity[activity.year.isin(required_years)]
                    .groupby(["plant_id_epa", "emissions_unit_id_epa"], observed=True)
                    .max_gross_load_mw.max().rename("observed_max_load_mw").reset_index())
    units = units.merge(observed_max, on=["plant_id_epa", "emissions_unit_id_epa"], how="left")
    units["capacity_mw_effective"] = units.capacity_mw.fillna(units.observed_max_load_mw)
    units = units[units.capacity_mw_effective >= rule["min_unit_capacity_mw"]]
    record("capacity_floor", units, f">= {rule['min_unit_capacity_mw']} MW")

    unit_state = activity.groupby(["plant_id_epa", "emissions_unit_id_epa"], observed=True).state.first().reset_index()
    units = units.merge(unit_state, on=["plant_id_epa", "emissions_unit_id_epa"], how="left")
    units = units.merge(plants[["plant_id_eia", "plant_name_eia", "latitude", "longitude"]], on="plant_id_eia", how="left")
    units = units[units.latitude.notna() & units.longitude.notna()]
    record("plant_coordinates_available", units)

    primary = stations[stations.station_rank == 0]
    units = units.merge(primary[["plant_id_eia", "station_id", "distance_km"]], on="plant_id_eia", how="left")
    units = units[units.distance_km.notna() & (units.distance_km <= rule["max_station_distance_km"])]
    record("weather_station_within_cap", units, f"<= {rule['max_station_distance_km']} km")

    plant_hours = (activity[activity.year.isin(required_years)].groupby("plant_id_epa", observed=True)
                   .agg(total_measured_operating_hours=("measured_full_hours", "sum")).reset_index())
    plant_level = (units.groupby("plant_id_epa", observed=True)
                   .agg(plant_id_eia=("plant_id_eia", "first"), plant_name=("plant_name_eia", "first"),
                        state=("state", "first"), n_units=("emissions_unit_id_epa", "nunique"),
                        capacity_mw=("capacity_mw_effective", "sum"))
                   .reset_index().merge(plant_hours, on="plant_id_epa", how="left"))
    dominant = (units.groupby(["plant_id_epa", "technology"], observed=True).size().rename("n").reset_index()
                .sort_values(["plant_id_epa", "n"], ascending=[True, False]).drop_duplicates("plant_id_epa")
                [["plant_id_epa", "technology"]].rename(columns={"technology": "stratum"}))
    plant_level = plant_level.merge(dominant, on="plant_id_epa", how="left")

    selected, per_state, stratum_detail = [], {}, {}
    for stratum in rule["technology_strata"]:
        candidates = plant_level[plant_level.stratum == stratum].sort_values(rule["rank_within_stratum_by"], ascending=False)
        taken = []
        for row in candidates.itertuples():
            if len(taken) >= rule["plants_per_stratum"]:
                break
            if per_state.get(row.state, 0) >= rule["max_plants_per_state"]:
                continue
            taken.append(row.plant_id_epa)
            per_state[row.state] = per_state.get(row.state, 0) + 1
        selected.extend(taken)
        stratum_detail[stratum] = {"candidates": int(len(candidates)), "selected": len(taken)}
        if log:
            log.info(f"stratum {stratum}: {len(taken)} of {len(candidates)} candidate plants selected")

    cohort_units = units[units.plant_id_epa.isin(selected)].copy()
    record("final_cohort", cohort_units, f"{len(selected)} plants")
    states = sorted(set(cohort_units.state.dropna()))
    audit = {
        "rule": rule, "selection_flow": flow, "stratum_detail": stratum_detail,
        "n_plants": int(cohort_units.plant_id_epa.nunique()), "n_units": int(len(cohort_units)),
        "n_states": len(states), "states": states,
        "plants_per_state": cohort_units.drop_duplicates("plant_id_epa").state.value_counts().to_dict(),
        "units_per_technology": cohort_units.technology.value_counts().to_dict(),
        "capacity_mw_total": float(cohort_units.capacity_mw_effective.sum()),
        "station_distance_km": {"median": float(cohort_units.distance_km.median()),
                                "max": float(cohort_units.distance_km.max())},
        "representativeness_note": ("Rule-selected sample of large, regularly operating US fossil units "
                                    "with a nearby long-record weather station; not nationally representative."),
    }
    return cohort_units, audit
