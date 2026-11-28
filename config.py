"""Typed, read-only access to the frozen protocol."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from . import paths

SHORT_TON_TO_TONNE = 0.90718474


@lru_cache(maxsize=1)
def protocol() -> dict[str, Any]:
    return yaml.safe_load(paths.PROTOCOL.read_text(encoding="utf-8"))


def get(*keys: str, default: Any = None) -> Any:
    node: Any = protocol()
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def years_all() -> list[int]:
    return list(get("cohort", "years_all"))


def development_years() -> list[int]:
    return list(get("cohort", "development_years"))


def reserved_years() -> list[int]:
    return list(get("cohort", "reserved_final_test_years"))


def feature_list(kind: str) -> list[str]:
    return list(get("features", kind, default=[]))


def forbidden_features() -> set[str]:
    return set(get("features", "forbidden_always", default=[]))


def alpha_grid() -> list[float]:
    return [float(a) for a in get("alpha_grid")]


def window_grid() -> list[int]:
    return [int(w) for w in get("window_hours_grid")]


def seed() -> int:
    return int(get("compute", "random_seed", default=20260916))


def pudl_url(table_key: str) -> str:
    name = get("sources", "pudl_tables", table_key)
    if name is None:
        raise KeyError(f"unknown pudl table key: {table_key}")
    return get("sources", "pudl_base_url") + name


def pudl_filename(table_key: str) -> str:
    return get("sources", "pudl_tables", table_key)


def assert_no_forbidden(features: list[str]) -> None:
    bad = sorted(set(features) & forbidden_features())
    if bad:
        raise ValueError(f"Forbidden outcome-derived features in model inputs: {bad}")
