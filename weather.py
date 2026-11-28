"""NOAA ISD-Lite decoding, station quality gating, bounded gap filling and linkage.

ISD-Lite is a fixed-width hourly product with -9999 missing codes and scaled
integers; the decode is explicit. Timestamps are UTC, as are CEMS timestamps.

Protocol amendments A1 and A2 live here: a station must actually report to be
used (nearest station that clears an hourly-coverage floor, else the next one
inside the distance cap), and weather covariates are interpolated across gaps of
at most a few hours between two real observations, every filled value flagged.
The emissions outcome is never filled anywhere.
"""
from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd

from . import acquire, paths

ISD_COLUMNS = ["year", "month", "day", "hour", "temperature_c", "dewpoint_c",
               "sea_level_pressure_hpa", "wind_direction_deg", "wind_speed_m_s",
               "sky_cover_code", "precip_1h_mm", "precip_6h_mm"]
SCALED_BY_TEN = ["temperature_c", "dewpoint_c", "sea_level_pressure_hpa", "wind_speed_m_s"]
PRECIP = ["precip_1h_mm", "precip_6h_mm"]
FILLABLE = ["temperature_c", "dewpoint_c", "sea_level_pressure_hpa", "wind_speed_m_s"]


def decode_isd_lite(raw: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(gzip.decompress(raw)), sep=r"\s+", header=None, names=ISD_COLUMNS)
    frame["observation_utc"] = pd.to_datetime(frame[["year", "month", "day", "hour"]], utc=True)
    for column in ISD_COLUMNS[4:]:
        frame[column] = frame[column].replace(-9999, np.nan)
    for column in SCALED_BY_TEN:
        frame[column] = frame[column] / 10.0
    for column in PRECIP:
        frame[column + "_trace"] = frame[column].eq(-1)
        frame[column] = frame[column].mask(frame[column].eq(-1), 0) / 10.0
    return frame.drop(columns=["year", "month", "day", "hour"])


def relative_humidity(temperature_c: pd.Series, dewpoint_c: pd.Series) -> pd.Series:
    a, b = 17.625, 243.04
    with np.errstate(over="ignore", invalid="ignore"):
        rh = 100.0 * np.exp(a * dewpoint_c / (b + dewpoint_c)) / np.exp(a * temperature_c / (b + temperature_c))
    return pd.Series(np.clip(rh, 0, 100), index=temperature_c.index)


def air_density_proxy(temperature_c: pd.Series, pressure_hpa: pd.Series) -> pd.Series:
    return pressure_hpa.fillna(1013.25) * 100.0 / (287.058 * (temperature_c + 273.15))


def build_station_panel(station_years: list[tuple[str, int]], log=None):
    """Download (if needed) and decode every required station-year."""
    frames, manifest, missing = [], [], []
    for station_id, year in sorted(set(station_years)):
        record = acquire.isd_lite_station_year(station_id, year, log=log)
        if record is None:
            missing.append({"station_id": station_id, "year": year})
            continue
        frame = decode_isd_lite((paths.ROOT / record["file"]).read_bytes())
        frame["station_id"] = station_id
        frames.append(frame)
        manifest.append({"station_id": station_id, "year": year, **record})
    if not frames:
        raise RuntimeError("no ISD-Lite station-years could be decoded")
    panel = pd.concat(frames, ignore_index=True)
    duplicates = int(panel.duplicated(["station_id", "observation_utc"]).sum())
    panel = panel.drop_duplicates(["station_id", "observation_utc"], keep="first")
    panel["relative_humidity_pct"] = relative_humidity(panel.temperature_c, panel.dewpoint_c)
    panel["pressure_is_imputed"] = panel.sea_level_pressure_hpa.isna()
    panel["air_density_proxy"] = air_density_proxy(panel.temperature_c, panel.sea_level_pressure_hpa)
    if log:
        log.info(f"weather panel: {len(panel)} station-hours, {panel.station_id.nunique()} stations, "
                 f"{duplicates} duplicate station-hours dropped, {len(missing)} missing station-years")
    return panel, manifest, missing, duplicates


def station_coverage(panel: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    subset = panel[panel.observation_utc.dt.year.isin(years)]
    expected = sum(8784 if y % 4 == 0 else 8760 for y in years)
    counts = (subset.groupby("station_id", observed=True)
              .agg(observed_hours=("observation_utc", "size"), temperature_hours=("temperature_c", "count"))
              .reset_index())
    counts["expected_hours"] = expected
    counts["hourly_coverage"] = counts.observed_hours / expected
    counts["temperature_coverage"] = counts.temperature_hours / expected
    return counts


def choose_stations(candidates: pd.DataFrame, coverage: pd.DataFrame, min_coverage: float,
                    max_distance_km: float, log=None) -> tuple[pd.DataFrame, dict]:
    """Nearest station that actually reports (amendment A1); fallback counted, never silent."""
    merged = candidates.merge(coverage[["station_id", "hourly_coverage", "temperature_coverage"]],
                              on="station_id", how="left")
    merged["hourly_coverage"] = merged.hourly_coverage.fillna(0.0)
    chosen, notes = [], []
    for plant, frame in merged.groupby("plant_id_eia", observed=True):
        frame = frame.sort_values("station_rank")
        eligible = frame[(frame.distance_km <= max_distance_km) & (frame.hourly_coverage >= min_coverage)]
        if len(eligible):
            pick = eligible.iloc[0]
            status = "nearest" if pick.station_rank == 0 else f"fallback_rank_{int(pick.station_rank)}"
        else:
            pick = frame.sort_values("hourly_coverage", ascending=False).iloc[0]
            status = "no_candidate_met_coverage_floor"
        chosen.append({"plant_id_eia": int(plant), "station_id": pick.station_id,
                       "station_name": pick.station_name, "distance_km": float(pick.distance_km),
                       "station_rank": int(pick.station_rank), "hourly_coverage": float(pick.hourly_coverage),
                       "selection_status": status})
        if status != "nearest":
            notes.append(chosen[-1])
    frame = pd.DataFrame(chosen)
    audit = {"min_hourly_coverage_required": min_coverage, "plants": int(len(frame)),
             "used_nearest_station": int((frame.selection_status == "nearest").sum()),
             "used_fallback_station": int(frame.selection_status.str.startswith("fallback").sum()),
             "no_candidate_met_floor": int((frame.selection_status == "no_candidate_met_coverage_floor").sum()),
             "changed_or_flagged": notes, "median_distance_km": float(frame.distance_km.median()),
             "max_distance_km": float(frame.distance_km.max())}
    if log:
        log.info(f"station choice: {audit['used_nearest_station']} nearest, {audit['used_fallback_station']} "
                 f"fell back, {audit['no_candidate_met_floor']} had no candidate above the floor")
        for note in notes:
            log.info(f"  plant {note['plant_id_eia']}: rank {note['station_rank']} {note['station_id']} at "
                     f"{note['distance_km']:.1f} km, coverage {note['hourly_coverage']:.3f} ({note['selection_status']})")
    return frame, audit


def fill_short_gaps(panel: pd.DataFrame, max_gap_hours: int, log=None) -> tuple[pd.DataFrame, dict]:
    """Interpolate weather covariates across gaps of at most ``max_gap_hours`` (amendment A2)."""
    duplicate_rows = int(panel.duplicated(["station_id", "observation_utc"]).sum())
    panel = panel.drop_duplicates(["station_id", "observation_utc"], keep="first")
    frames, stats = [], []
    for station, chunk in panel.groupby("station_id", observed=True):
        chunk = chunk.sort_values("observation_utc")
        grid = pd.date_range(chunk.observation_utc.min(), chunk.observation_utc.max(), freq="h", tz="UTC")
        reindexed = chunk.set_index("observation_utc").reindex(grid)
        reindexed.index.name = "observation_utc"
        observed = reindexed.temperature_c.notna().to_numpy()
        for column in FILLABLE:
            if column in reindexed:
                reindexed[column] = reindexed[column].interpolate(method="time", limit=max_gap_hours,
                                                                  limit_area="inside")
        after = int(reindexed.temperature_c.notna().sum())
        reindexed["station_id"] = station
        reindexed["weather_filled"] = (~observed) & reindexed.temperature_c.notna().to_numpy()
        stats.append({"station_id": station, "grid_hours": int(len(grid)),
                      "observed_temperature_hours": int(observed.sum()),
                      "filled_temperature_hours": after - int(observed.sum()),
                      "unfilled_hours": int(len(grid)) - after})
        frames.append(reindexed.reset_index())
    filled = pd.concat(frames, ignore_index=True)
    filled["relative_humidity_pct"] = relative_humidity(filled.temperature_c, filled.dewpoint_c)
    filled["pressure_is_imputed"] = filled.sea_level_pressure_hpa.isna()
    filled["air_density_proxy"] = air_density_proxy(filled.temperature_c, filled.sea_level_pressure_hpa)
    summary = pd.DataFrame(stats)
    available = summary.observed_temperature_hours.sum() + summary.filled_temperature_hours.sum()
    audit = {"max_gap_fill_hours": max_gap_hours,
             "duplicate_station_hours_removed_before_gridding": duplicate_rows,
             "grid_hours_total": int(summary.grid_hours.sum()),
             "observed_temperature_hours": int(summary.observed_temperature_hours.sum()),
             "filled_temperature_hours": int(summary.filled_temperature_hours.sum()),
             "unfilled_hours": int(summary.unfilled_hours.sum()),
             "filled_share_of_available": float(summary.filled_temperature_hours.sum() / max(available, 1)),
             "by_station": summary.to_dict(orient="records"),
             "rule": ("Linear interpolation in time between two real observations at most the stated "
                      "hours apart; never extrapolated; covariates only, the CO2 outcome is never filled.")}
    if log:
        log.info(f"weather gap filling: {audit['filled_temperature_hours']} hours filled, "
                 f"{audit['unfilled_hours']} left unfilled, "
                 f"{100 * audit['filled_share_of_available']:.2f}% of available values interpolated")
    return filled, audit


def link_to_units(hourly: pd.DataFrame, panel: pd.DataFrame, unit_station: pd.DataFrame, log=None):
    """Many-to-one join of station hours onto unit hours, with a full audit."""
    before = len(hourly)
    hourly = hourly.merge(unit_station[["plant_id_epa", "station_id", "distance_km"]],
                          on="plant_id_epa", how="left", validate="many_to_one")
    linked = hourly.merge(panel, left_on=["station_id", "operating_datetime_utc"],
                          right_on=["station_id", "observation_utc"], how="left",
                          validate="many_to_one", indicator="weather_join")
    assert len(linked) == before, "weather join changed the number of unit-hours"
    audit = {"unit_hours": int(before),
             "matched_station_hours": int(linked.weather_join.eq("both").sum()),
             "unmatched_station_hours": int(linked.weather_join.eq("left_only").sum()),
             "temperature_available": int(linked.temperature_c.notna().sum()),
             "temperature_range_c": [float(linked.temperature_c.min()), float(linked.temperature_c.max())],
             "by_plant": linked.groupby("plant_id_epa", observed=True)
             .agg(hours=("temperature_c", "size"), temperature_available=("temperature_c", "count"))
             .reset_index().to_dict(orient="records"),
             "note": ("Observed surface weather rounded to the nearest hour by ISD-Lite, joined many-to-one "
                      "from the chosen station; a retrospective observation, not a forecast vintage.")}
    if log:
        log.info(f"weather link: {audit['matched_station_hours']}/{audit['unit_hours']} unit-hours matched, "
                 f"temperature available for {audit['temperature_available']}")
    return linked.drop(columns=["observation_utc"]), audit
