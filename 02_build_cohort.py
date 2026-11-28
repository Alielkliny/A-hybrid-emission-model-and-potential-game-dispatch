"""Stage 02 - execute the frozen cohort selection rule and audit the crosswalk.

The rule is applied to development-year behaviour only, so the reserved years
cannot influence which units are studied.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import pandas as pd

from ecr import cohort, config, paths
from ecr.runlog import StageLog


def main() -> None:
    with StageLog("02_build_cohort", "Rule-based cohort selection with audited EPA-EIA crosswalk") as log:
        years = config.years_all()
        rule = config.get("cohort", "rule")

        activity = cohort.unit_year_activity(years, log=log)
        activity.to_parquet(paths.INTERIM / "unit_year_activity.parquet", index=False)

        assignment, crosswalk_audit = cohort.technology_assignment(years, log=log)
        log.check("crosswalk_links_units", crosswalk_audit["epa_units_linked"] > 1000,
                  f"{crosswalk_audit['epa_units_linked']} EPA units linked")
        agreement = crosswalk_audit["prime_mover_agreement_rate_among_assigned"]
        log.check("prime_mover_cross_check_agrees", agreement is not None and agreement > 0.90,
                  f"agreement {agreement:.3f}")

        plants = pd.read_parquet(paths.RAW_PUDL / config.pudl_filename("plants"),
                                 columns=["plant_id_eia", "plant_name_eia", "state", "latitude", "longitude"])
        plants = plants[plants.plant_id_eia.isin(set(assignment.plant_id_eia.dropna().astype(int)))
                        & plants.latitude.notna() & plants.longitude.notna()]

        stations = cohort.nearest_stations(plants, years, rule["max_station_distance_km"], n_candidates=3, log=log)
        stations.to_parquet(paths.INTERIM / "station_candidates.parquet", index=False)

        units, selection = cohort.select_cohort(activity, assignment, plants, stations, log=log)
        units.to_parquet(paths.INTERIM / "cohort_units.parquet", index=False)

        log.check("cohort_covers_minimum_states", selection["n_states"] >= rule["min_states"],
                  f"{selection['n_states']} states")
        log.check("all_three_strata_populated",
                  all(selection["stratum_detail"][s]["selected"] > 0 for s in rule["technology_strata"]))
        log.check("no_plant_exceeds_state_cap",
                  max(selection["plants_per_state"].values()) <= rule["max_plants_per_state"])
        log.check("cohort_is_larger_than_the_pilot", selection["n_units"] >= 30,
                  f"{selection['n_units']} units at {selection['n_plants']} plants")

        keys = units.set_index(["plant_id_epa", "emissions_unit_id_epa"]).index
        reserved = activity[activity.year.isin(config.reserved_years())
                            & activity.set_index(["plant_id_epa", "emissions_unit_id_epa"]).index.isin(keys)]
        attrition = (reserved.groupby("year", observed=True)
                     .agg(units_with_any_operation=("operating_hours", lambda s: int((s > 0).sum())),
                          total_operating_hours=("operating_hours", "sum")).reset_index().to_dict(orient="records"))
        log.finish({"crosswalk_audit": crosswalk_audit, "selection": selection,
                    "reserved_year_availability": attrition,
                    "station_inventory": dict(stations.attrs)},
                   inputs=[paths.PROTOCOL, paths.RAW_PUDL / config.pudl_filename("crosswalk")])


if __name__ == "__main__":
    main()
