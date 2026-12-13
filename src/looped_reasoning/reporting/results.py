"""Read versioned run summaries without importing experiment dependencies."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Metric:
    run_id: str
    benchmark: str
    split: str
    protocol: str
    name: str
    method: str
    depth: int | None
    value: float
    n: int


def visible_directories(parent: Path) -> list[Path]:
    return sorted(
        path for path in parent.glob("*") if path.is_dir() and not path.name.startswith(".")
    )


def read_metrics(run: Path) -> list[Metric]:
    path = run / "metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
        raise ValueError("metrics.json must contain an integer schema_version.")
    if payload["schema_version"] != 1:
        raise ValueError(f"Unsupported metric schema version {payload['schema_version']}.")

    records = payload.get("metrics")
    if not isinstance(records, list):
        raise ValueError("metrics.json must contain a metrics list.")

    metrics = []
    keys = set()
    label_fields = ("benchmark", "split", "protocol", "name", "method")
    for number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Metric row {number} must be an object.")
        labels = {field: record.get(field) for field in label_fields}
        for field, label in labels.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Metric row {number} needs a nonempty {field}.")
            labels[field] = label.strip()

        depth = record.get("depth")
        if depth is not None and (type(depth) is not int or depth < 0):
            raise ValueError(f"Metric row {number} needs a nonnegative integer depth or null.")
        value = record.get("value")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Metric row {number} needs a finite numeric value.")
        n = record.get("n")
        if type(n) is not int or n <= 0:
            raise ValueError(f"Metric row {number} needs a positive integer sample count.")

        key = (*labels.values(), depth)
        if key in keys:
            raise ValueError(f"Metric row {number} duplicates an earlier measurement.")
        keys.add(key)
        metrics.append(Metric(run_id=run.name, depth=depth, value=value, n=n, **labels))

    return metrics
