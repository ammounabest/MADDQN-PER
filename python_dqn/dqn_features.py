"""Extraction des features depuis transitions.csv / predict_state.csv."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRANSITIONS_FILE = DATA_DIR / "transitions.csv"
PREDICT_STATE_FILE = DATA_DIR / "predict_state.csv"


def _float(row: dict, key: str, default: float = 0.0) -> float:
    if key not in row or row[key] in ("", None):
        return default
    try:
        return float(row[key])
    except ValueError:
        return default


def row_is_valid(row: dict, require_action: bool = True) -> bool:
    try:
        int(row["action_space_size"])
        if require_action:
            int(row["action_index"])
        _float(row, "module_mips")
        size = int(row["action_space_size"])
        for i in range(size):
            prefix = f"node_{i}_"
            _float(row, prefix + "cpu_util")
            _float(row, prefix + "free_cpu")
        return True
    except (KeyError, ValueError):
        return False


def state_features(row: dict) -> np.ndarray:
    action_space_size = int(row["action_space_size"])
    features = [float(row["module_mips"]), float(row["module_ram"])]
    for i in range(action_space_size):
        prefix = f"node_{i}_"
        features.extend([
            _float(row, prefix + "free_cpu"),
            _float(row, prefix + "free_ram"),
            _float(row, prefix + "cpu_util"),
            _float(row, prefix + "ram_util"),
            _float(row, prefix + "uplink_latency"),
            _float(row, prefix + "rate_per_mips"),
            _float(row, prefix + "energy"),
        ])
    return np.array(features, dtype=float)


# Obs locale agent i : module + noeud i (MADQN / IQL partage de poids).
LOCAL_OBS_DIM = 2 + 7


def local_state_features(
    row: dict,
    node_index: int,
    norm_stats: "LocalNormStats | None" = None,
) -> np.ndarray:
    from madqn_norm import LocalNormStats, _raw_local_from_row

    raw = _raw_local_from_row(row, node_index)
    if norm_stats is not None:
        return norm_stats.normalize(raw)
    return raw.astype(np.float32)


def parse_nodes(row: dict) -> list[dict]:
    action_space_size = int(row["action_space_size"])
    nodes = []
    for i in range(action_space_size):
        prefix = f"node_{i}_"
        nodes.append({
            "index": i,
            "id": int(float(row[prefix + "id"])),
            "name": row[prefix + "name"],
            "free_cpu": _float(row, prefix + "free_cpu"),
            "free_ram": _float(row, prefix + "free_ram"),
            "cpu_util": _float(row, prefix + "cpu_util"),
            "ram_util": _float(row, prefix + "ram_util"),
            "uplink_latency": _float(row, prefix + "uplink_latency"),
            "rate_per_mips": _float(row, prefix + "rate_per_mips"),
            "energy": _float(row, prefix + "energy"),
        })
    return nodes


def feasible_node_indices(row: dict, nodes: list[dict] | None = None) -> list[int]:
    """Indices faisables (CPU/RAM) — aligne train MADQN et predict."""
    nodes = nodes if nodes is not None else parse_nodes(row)
    module_mips = float(row.get("module_mips", 0) or 0)
    module_ram = float(row.get("module_ram", 0) or 0)
    fog_valid: list[int] = []
    cloud_valid: list[int] = []
    for node in nodes:
        if node["free_cpu"] + 1e-6 < module_mips or node["free_ram"] + 1e-6 < module_ram:
            continue
        if str(node.get("name", "")).lower() == "cloud":
            cloud_valid.append(node["index"])
        else:
            fog_valid.append(node["index"])
    if fog_valid:
        return fog_valid
    if cloud_valid:
        return cloud_valid
    return [node["index"] for node in nodes]


def row_q_values_local(row: dict, agent_q_fn) -> np.ndarray:
    """Q_i pour chaque noeud i (agent_q_fn: local_obs -> scalar Q)."""
    n = int(row["action_space_size"])
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        out[i] = float(agent_q_fn(local_state_features(row, i)))
    return out


def greedy_action(nodes: list[dict]) -> int:
    best = 0
    best_score = float("-inf")
    for node in nodes:
        is_cloud = str(node.get("name", "")).lower() == "cloud"
        score = (
            node["free_cpu"]
            - 0.5 * node["cpu_util"]
            - 0.3 * node["ram_util"]
            - 4.0 * node["uplink_latency"]
            - 1200.0 * node["rate_per_mips"]
            - 0.00012 * node["energy"]
            - (5000.0 if is_cloud else 0.0)
        )
        if score > best_score:
            best_score = score
            best = node["index"]
    return best
