"""Canonical filesystem layout. Import this; never hard-code paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
PROTOCOL = CONFIG / "protocol.yaml"
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_PUDL = RAW / "pudl"
RAW_WEATHER = RAW / "weather"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
SOURCE_METADATA = ROOT / "source_metadata"
PIPELINE = ROOT / "pipeline"
TESTS = ROOT / "tests"

for _p in (RAW_PUDL, RAW_WEATHER, INTERIM, PROCESSED, LOGS, RESULTS, TABLES, FIGURES, SOURCE_METADATA):
    _p.mkdir(parents=True, exist_ok=True)


def cems_year_file(year: int) -> Path:
    return RAW_PUDL / f"cems_{year}.parquet"


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()
