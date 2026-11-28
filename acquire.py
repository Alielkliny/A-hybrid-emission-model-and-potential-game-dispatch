"""Resumable acquisition of the pinned public sources.

The link to the PUDL S3 bucket measures ~1.5 MB/s and does not speed up with
concurrent range requests, so the 4.88 GB hourly CEMS object is never pulled whole
by default. Each reporting year is extracted separately with column pruning
through DuckDB's parquet reader, which pushes the ``year`` predicate into the
row-group statistics. Each year lands in its own local file, so an interrupted
acquisition resumes at year granularity.

Nothing here modifies or fabricates a value: files are fetched, hashed, recorded.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests

from . import config, paths
from .runlog import sha256_file

# Columns the study uses. SO2/NOx and steam load are not part of the target or
# feature set and are pruned at extraction to cut transfer volume.
CEMS_COLUMNS = [
    "state", "plant_id_eia", "plant_id_epa", "emissions_unit_id_epa",
    "operating_datetime_utc", "operating_time_hours", "gross_load_mw",
    "co2_mass_tons", "co2_mass_measurement_code", "heat_content_mmbtu", "year",
]
USER_AGENT = "energy-carbon-research/1.0 (academic reproducibility package)"


def http_download(url: str, target: Path, chunk_bytes: int = 4 << 20, retries: int = 6,
                  log=None) -> dict:
    """Stream a URL to disk with resume-on-retry and a recorded hash."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, timeout=30, headers={"User-Agent": USER_AGENT}, allow_redirects=True)
    head.raise_for_status()
    expected = int(head.headers.get("Content-Length", 0))
    if target.exists() and expected and target.stat().st_size == expected:
        if log:
            log.info(f"cached {target.name} ({expected} bytes)")
    else:
        tmp = target.with_suffix(target.suffix + ".partial")
        start = tmp.stat().st_size if tmp.exists() else 0
        attempt, t0 = 0, time.time()
        while start < expected or expected == 0:
            try:
                headers = {"User-Agent": USER_AGENT}
                if expected:
                    headers["Range"] = f"bytes={start}-"
                with requests.get(url, headers=headers, timeout=120, stream=True) as response:
                    response.raise_for_status()
                    with tmp.open("ab" if start else "wb") as fh:
                        for block in response.iter_content(chunk_size=chunk_bytes):
                            fh.write(block)
                            start += len(block)
                if expected == 0:
                    break
            except Exception as exc:
                attempt += 1
                if attempt > retries:
                    raise
                if log:
                    log.warn(f"retry {attempt}/{retries} for {target.name} at byte {start}: {exc}")
                time.sleep(2 * attempt)
                start = tmp.stat().st_size if tmp.exists() else 0
        tmp.replace(target)
        if log:
            rate = target.stat().st_size / 1e6 / max(time.time() - t0, 1e-9)
            log.info(f"downloaded {target.name} {target.stat().st_size} bytes at {rate:.2f} MB/s")
    return {"file": paths.rel(target), "url": url, "bytes": target.stat().st_size,
            "sha256": sha256_file(target), "retrieved_utc": datetime.now(timezone.utc).isoformat()}


def fetch_pudl_tables(table_keys: Iterable[str], log=None) -> list[dict]:
    return [{"table_key": key, **http_download(config.pudl_url(key),
                                               paths.RAW_PUDL / config.pudl_filename(key), log=log)}
            for key in table_keys]


def _duckdb_connection(threads: int = 4, memory_gb: int = 4):
    import duckdb

    con = duckdb.connect()
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{memory_gb}GB'")
    con.execute("SET http_timeout=300")
    con.execute("SET http_retries=8")
    con.execute("SET http_retry_wait_ms=2000")
    con.execute("SET enable_progress_bar=false")
    return con


def extract_cems_year(year: int, log=None, overwrite: bool = False) -> dict:
    """Pull one reporting year of hourly CEMS to a local parquet file."""
    import pyarrow.parquet as pq

    target = paths.cems_year_file(year)
    url = config.pudl_url("cems")
    query = f"SELECT {', '.join(CEMS_COLUMNS)} FROM read_parquet('{url}') WHERE year = {year}"
    if target.exists() and not overwrite:
        rows = pq.ParquetFile(target).metadata.num_rows
        if log:
            log.info(f"cached CEMS {year}: {rows} rows, {target.stat().st_size} bytes")
        return {"year": year, "file": paths.rel(target), "rows": int(rows),
                "bytes": target.stat().st_size, "sha256": sha256_file(target),
                "query": query, "cached": True}
    con = _duckdb_connection()
    t0 = time.time()
    tmp = target.with_suffix(".parquet.partial")
    con.execute(f"COPY ({query}) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    tmp.replace(target)
    rows = pq.ParquetFile(target).metadata.num_rows
    elapsed = time.time() - t0
    if log:
        log.info(f"extracted CEMS {year}: {rows} rows, {target.stat().st_size/1e6:.1f} MB, {elapsed:.0f}s")
    return {"year": year, "file": paths.rel(target), "rows": int(rows),
            "bytes": target.stat().st_size, "sha256": sha256_file(target),
            "query": query, "seconds": round(elapsed, 1), "cached": False}


def download_full_cems_archive(log=None) -> dict:
    """Optionally pull the entire national CEMS object (4.88 GB, 1995-2025).

    Not used by the study pipeline, which extracts years; provided for a complete
    local archive when disk and patience allow.
    """
    return http_download(config.pudl_url("cems"), paths.RAW_PUDL / config.pudl_filename("cems"), log=log)


def isd_history(log=None) -> dict:
    return http_download(config.get("sources", "noaa_isd_history"), paths.RAW / "isd-history.csv", log=log)


def isd_lite_station_year(station_id: str, year: int, log=None) -> dict | None:
    """One ISD-Lite station-year file. Missing station-years are normal and return None."""
    filename = f"{station_id}-{year}.gz"
    url = f"{config.get('sources', 'noaa_isd_lite_base')}{year}/{filename}"
    target = paths.RAW_WEATHER / filename
    if target.exists() and target.stat().st_size > 0:
        return {"file": paths.rel(target), "url": url, "bytes": target.stat().st_size,
                "sha256": sha256_file(target), "retrieved_utc": "cached"}
    try:
        response = requests.get(url, timeout=90, headers={"User-Agent": USER_AGENT})
        if response.status_code == 404:
            if log:
                log.warn(f"ISD-Lite missing: {filename}")
            return None
        response.raise_for_status()
        target.write_bytes(response.content)
    except Exception as exc:
        if log:
            log.warn(f"ISD-Lite failed {filename}: {exc}")
        return None
    return {"file": paths.rel(target), "url": url, "bytes": target.stat().st_size,
            "sha256": sha256_file(target), "retrieved_utc": datetime.now(timezone.utc).isoformat()}
