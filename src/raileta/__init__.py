"""RailETA. Run from the repository root."""

import json
import tomllib
from pathlib import Path

CONFIG = tomllib.loads(Path("configs/rail.toml").read_text(encoding="utf-8"))
DATA = Path("data/processed")
REPORTS = Path("reports")
MODELS = Path("models")
METRICS = REPORTS / "metrics.json"


def read_metrics():
    return json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}


def record(**sections):
    REPORTS.mkdir(exist_ok=True)
    result = read_metrics() | sections
    result["periods"] = CONFIG["data"]
    result["runtime"] = {"python": "3.11", "project": "SIH26028"}
    METRICS.write_text(
        json.dumps(result, indent=2, allow_nan=False, default=int) + "\n", encoding="utf-8"
    )
    print(json.dumps(sections, default=int)[:1800])
