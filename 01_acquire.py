"""Stage 01 - acquire the pinned public sources.

Fetches the PUDL dimension tables, the NOAA station inventory and one local
parquet file per CEMS reporting year. Weather station-year files are fetched in
stage 03 once the cohort's plants (hence stations) are known. Resumable: complete
files are hashed and reused. Pass ``--full-archive`` to also pull the entire
4.88 GB national CEMS object.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import sys

from ecr import acquire, config, paths
from ecr.runlog import StageLog

SMALL_TABLES = ["plants", "ops_characteristics", "crosswalk", "subplants",
                "generators_860", "generators_entity"]


def main(years: list[int] | None = None, full_archive: bool = False) -> None:
    years = years or config.years_all()
    with StageLog("01_acquire", "Pinned acquisition of PUDL CEMS/EIA tables and NOAA station inventory") as log:
        log.info(f"PUDL release {config.get('sources', 'pudl_release')}; years {years}")
        small = acquire.fetch_pudl_tables(SMALL_TABLES, log=log)
        for record in small:
            log.event("download", source="pudl_table", **record)
        inventory = acquire.isd_history(log=log)
        log.event("download", source="noaa_isd_history", **inventory)

        cems = []
        for year in years:
            record = acquire.extract_cems_year(year, log=log)
            cems.append(record)
            log.event("cems_year", **record)

        archive = None
        if full_archive:
            archive = acquire.download_full_cems_archive(log=log)
            log.event("download", source="cems_full_archive", **archive)

        total_rows = sum(r["rows"] for r in cems)
        log.check("all_requested_years_present",
                  len(cems) == len(years) and all(r["rows"] > 0 for r in cems),
                  f"{len(cems)} year files, {total_rows} rows")
        log.check("cems_year_files_nonempty", all(r["bytes"] > 1_000_000 for r in cems))
        log.finish({
            "pudl_release": config.get("sources", "pudl_release"),
            "pudl_tables": small,
            "noaa_station_inventory": inventory,
            "cems_years": cems,
            "cems_total_rows": total_rows,
            "cems_total_bytes": sum(r["bytes"] for r in cems),
            "cems_full_archive": archive,
            "columns_retained": acquire.CEMS_COLUMNS,
            "attribution": config.get("sources", "attribution"),
            "licence_note": config.get("sources", "licence_note"),
        }, inputs=[paths.PROTOCOL])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main([int(a) for a in args] or None, full_archive="--full-archive" in sys.argv)
