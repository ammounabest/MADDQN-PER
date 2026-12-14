"""Normalisation des observations locales MADQN (calculee sur transitions.csv)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dqn_features import LOCAL_OBS_DIM, _float, row_is_valid

_NORM_FLOOR = 1e-3

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NORM_FILE = DATA_DIR / "madqn_norm.json"

# Echelles de repli si pas de stats (ordre = local_state_features).
DEFAULT_SCALES = np.array(
    [1000.0, 20000.0, 50000.0, 50000.0, 1.0, 1.0, 120.0, 0.05, 1.0],
    dtype=np.float64,
)


@dataclass
class LocalNormStats:
    scales: np.ndarray

    def to_dict(self) -> dict:
        return {"scales": self.scales.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "LocalNormStats":
        scales = np.array(data.get("scales", DEFAULT_SCALES), dtype=np.float64)
        if scales.shape[0] != LOCAL_OBS_DIM:
            scales = DEFAULT_SCALES.copy()
        return cls(scales=_safe_scales(scales))

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        return (raw / self.scales).astype(np.float32)


def _safe_scales(scales: np.ndarray) -> np.ndarray:
    out = np.maximum(np.abs(scales), _NORM_FLOOR)
    return out


def _raw_local_from_row(row: dict, node_index: int) -> np.ndarray:
    prefix = f"node_{node_index}_"
    return np.array([
        float(row["module_mips"]),
        float(row["module_ram"]),
        _float(row, prefix + "free_cpu"),
        _float(row, prefix + "free_ram"),
        _float(row, prefix + "cpu_util"),
        _float(row, prefix + "ram_util"),
        _float(row, prefix + "uplink_latency"),
        _float(row, prefix + "rate_per_mips"),
        _float(row, prefix + "energy"),
    ], dtype=np.float64)


def compute_local_norm_from_rows(rows: list[dict], percentile: float = 95.0) -> LocalNormStats:
    if not rows:
        return LocalNormStats(scales=DEFAULT_SCALES.copy())
    cols: list[list[float]] = [[] for _ in range(LOCAL_OBS_DIM)]
    for row in rows:
        if not row_is_valid(row, require_action=False):
            continue
        n = int(row["action_space_size"])
        for i in range(n):
            vec = _raw_local_from_row(row, i)
            for j in range(LOCAL_OBS_DIM):
                cols[j].append(float(vec[j]))
    scales = DEFAULT_SCALES.copy()
    for j in range(LOCAL_OBS_DIM):
        if cols[j]:
            scales[j] = float(np.percentile(cols[j], percentile))
    return LocalNormStats(scales=_safe_scales(scales))


def save_norm_stats(stats: LocalNormStats, path: Path | None = None) -> None:
    path = path or NORM_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(stats.to_dict(), f, indent=2)


def load_norm_stats(path: Path | None = None) -> LocalNormStats:
    path = path or NORM_FILE
    if not path.exists():
        return LocalNormStats(scales=DEFAULT_SCALES.copy())
    with path.open(encoding="utf-8-sig") as f:
        return LocalNormStats.from_dict(json.load(f))
