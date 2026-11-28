"""Run logging, provenance capture and result serialisation.

Every pipeline stage opens a :class:`StageLog`, which writes a human log, a
structured JSONL event stream (what figures and tables are later built from) and
a results document carrying the protocol hash, environment and input hashes, so a
number can never be separated from the code and data that produced it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import paths

_ISO = "%Y-%m-%dT%H:%M:%S"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def protocol_hash() -> str:
    return sha256_file(paths.PROTOCOL)


def environment() -> dict[str, Any]:
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "pyarrow", "scipy", "sklearn", "numba", "xgboost",
                 "lightgbm", "catboost", "statsmodels", "duckdb", "matplotlib", "torch"):
        try:
            versions[name] = getattr(__import__(name), "__version__", "unknown")
        except Exception:
            versions[name] = "not installed"
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = {"name": torch.cuda.get_device_name(0),
                   "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)}
    except Exception:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": __import__("os").cpu_count(), "packages": versions, "gpu": gpu}


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return obj


def dump_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, default=str), encoding="utf-8")
    return path


@dataclass
class StageLog:
    stage: str
    description: str = ""
    started: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)
    _logger: logging.Logger | None = None
    _jsonl: Any = None

    def __post_init__(self) -> None:
        paths.LOGS.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f"ecr.{self.stage}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False
        fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", _ISO)
        for handler in (logging.FileHandler(paths.LOGS / f"{self.stage}.log", mode="a", encoding="utf-8"),
                        logging.StreamHandler(sys.stdout)):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
        self._logger = logger
        self._jsonl = (paths.LOGS / f"{self.stage}.jsonl").open("a", encoding="utf-8")
        self.info("=" * 78)
        self.info(f"STAGE {self.stage} START :: {self.description}")
        self.info(f"protocol_sha256={protocol_hash()[:16]}  utc={datetime.now(timezone.utc).isoformat()}")

    def info(self, message: str) -> None:
        self._logger.info(message)

    def warn(self, message: str) -> None:
        self._logger.warning(message)

    def error(self, message: str) -> None:
        self._logger.error(message)

    def event(self, _kind: str, **payload: Any) -> dict[str, Any]:
        """Structured event. The name is positional so payloads may carry a 'kind'."""
        record = {"utc": datetime.now(timezone.utc).isoformat(), "stage": self.stage,
                  "kind": _kind, **_jsonable(payload)}
        self.events.append(record)
        self._jsonl.write(json.dumps(record, default=str) + "\n")
        self._jsonl.flush()
        return record

    def check(self, name: str, condition: bool, detail: str = "", fatal: bool = True) -> bool:
        status = "PASS" if condition else "FAIL"
        self.event("check", name=name, status=status, detail=detail, fatal=fatal)
        line = f"CHECK {status:4s} {name}" + (f" :: {detail}" if detail else "")
        (self.info if condition else self.error)(line)
        if not condition and fatal:
            raise AssertionError(f"Validation check failed: {name} :: {detail}")
        return bool(condition)

    def finish(self, result: dict[str, Any], inputs: list[Path] | None = None) -> Path:
        elapsed = time.time() - self.started
        checks = [e for e in self.events if e["kind"] == "check"]
        import yaml

        document = {
            "stage": self.stage,
            "description": self.description,
            "protocol_sha256": protocol_hash(),
            "protocol_version": yaml.safe_load(paths.PROTOCOL.read_text(encoding="utf-8")).get("protocol_version"),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(elapsed, 2),
            "environment": environment(),
            "input_files": [{"file": paths.rel(Path(p)), "sha256": sha256_file(Path(p)),
                             "bytes": Path(p).stat().st_size}
                            for p in (inputs or []) if Path(p).exists()],
            "checks": {"total": len(checks), "passed": sum(c["status"] == "PASS" for c in checks),
                       "failed": sum(c["status"] == "FAIL" for c in checks), "detail": checks},
            "result": result,
        }
        out = dump_json(paths.RESULTS / f"{self.stage}.json", document)
        self.info(f"STAGE {self.stage} DONE  :: {elapsed:.1f}s  ->  {paths.rel(out)}")
        self.info(f"checks passed {document['checks']['passed']}/{document['checks']['total']}")
        self._jsonl.close()
        return out

    def __enter__(self) -> "StageLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.error(f"STAGE {self.stage} FAILED :: {exc_type.__name__}: {exc}")
            try:
                self._jsonl.close()
            except Exception:
                pass
        return False
