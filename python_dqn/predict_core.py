"""Logique partagee entre predict.py et predict_server.py."""
from __future__ import annotations

import os
import random
import re
from pathlib import Path

import numpy as np

from dqn_algo import LEGACY_MODEL_FILE, model_file_from_name, resolve_algo
from dqn_features import PREDICT_STATE_FILE, parse_nodes, row_is_valid, state_features
from dqn_model import DQNAgent
from madqn_model import MADQNAgent
from dqn_config import (
    EVAL_ENERGY_BIAS,
    EVAL_ENERGY_REF,
    EVAL_UPLINK_BIAS,
    EVAL_UPLINK_REF_MS,
    Q_TIE_MARGIN,
    REWARD_ENERGY_WEIGHT,
    REWARD_LATENCY_WEIGHT,
)
from dqn_session import get_epsilon, load_session

_agent: DQNAgent | MADQNAgent | None = None
_agent_loaded = False
_active_model_path: Path | None = None


def resolve_predict_model_path() -> Path | None:
    """Ordre: env DQN_MODEL_FILE -> dqn_session.json predict_model -> modeles separes."""
    env = os.environ.get("DQN_MODEL_FILE", "").strip()
    if env:
        p = model_file_from_name(env)
        if p.exists():
            return p

    session = load_session()
    session_model = session.get("predict_model")
    if session_model:
        p = model_file_from_name(str(session_model))
        if p.exists():
            return p

    for candidate in (
        resolve_algo("dqn").model_file,
        resolve_algo("ddqn").model_file,
        resolve_algo("madqn").model_file,
        LEGACY_MODEL_FILE,
    ):
        if candidate.exists():
            return candidate
    return None


def load_agent(force_reload: bool = False, model_path: Path | None = None) -> DQNAgent | MADQNAgent | None:
    global _agent, _agent_loaded, _active_model_path
    path = model_path or resolve_predict_model_path()

    if force_reload:
        _agent = None
        _agent_loaded = False
        _active_model_path = None

    if not _agent_loaded or (path is not None and path != _active_model_path):
        _agent = None
        if path is not None:
            name = path.name.lower()
            if "madqn" in name:
                _agent = MADQNAgent.load(path)
            if _agent is None:
                _agent = DQNAgent.load(path)
        _active_model_path = path
        _agent_loaded = True
    return _agent


def read_predict_state_row() -> dict | None:
    if not PREDICT_STATE_FILE.exists():
        return None
    import csv

    with PREDICT_STATE_FILE.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row_is_valid(row, require_action=False):
                return row
    return None


def fog_sort_key(node: dict) -> tuple[int, int]:
    """Ordre First-Fit : fog1, fog2, ... puis cloud en dernier."""
    name = str(node.get("name", "")).lower()
    if name == "cloud":
        return (10_000, node["index"])
    match = re.match(r"fog(\d+)", name)
    if match:
        return (int(match.group(1)), node["index"])
    return (5_000, node["index"])


def latency_sort_key(node: dict) -> tuple[float, int, int]:
    """Prefere faible uplink (meilleure latence), puis petit index fog."""
    name = str(node.get("name", "")).lower()
    uplink = float(node.get("uplink_latency", 0.0) or 0.0)
    if name == "cloud":
        return (1e9, 10_000, node["index"])
    fog_rank, idx = fog_sort_key(node)
    return (uplink, fog_rank, idx)


def feasible_indices(row: dict, nodes: list[dict]) -> list[int]:
    """Ne garde que les noeuds avec assez de CPU/RAM. Prefere le fog au cloud."""
    module_mips = float(row.get("module_mips", 0) or 0)
    module_ram = float(row.get("module_ram", 0) or 0)
    fog_valid: list[dict] = []
    cloud_valid: list[dict] = []
    for node in nodes:
        if node["free_cpu"] + 1e-6 < module_mips or node["free_ram"] + 1e-6 < module_ram:
            continue
        if str(node.get("name", "")).lower() == "cloud":
            cloud_valid.append(node)
        else:
            fog_valid.append(node)
    fog_valid.sort(key=latency_sort_key)
    if fog_valid:
        return [n["index"] for n in fog_valid]
    if cloud_valid:
        return [n["index"] for n in cloud_valid]
    return [node["index"] for node in sorted(nodes, key=latency_sort_key)]


def madqn_sort_key(node: dict) -> tuple[float, int, int]:
    """Tie-break aligne reward 0.6 latence + 0.4 energie."""
    name = str(node.get("name", "")).lower()
    uplink = float(node.get("uplink_latency", 0.0) or 0.0)
    energy = float(node.get("energy", 0.0) or 0.0)
    if name == "cloud":
        return (1e9, 10_000, node["index"])
    composite = (
        REWARD_LATENCY_WEIGHT * (uplink / max(EVAL_UPLINK_REF_MS, 1e-6))
        + REWARD_ENERGY_WEIGHT * (energy / max(EVAL_ENERGY_REF, 1e-6))
    )
    fog_rank, idx = fog_sort_key(node)
    return (composite, fog_rank, idx)


def _action_with_ff_tiebreak_q(
    q: np.ndarray,
    valid: list[int],
    nodes: list[dict],
    tie_margin: float | None = None,
    sort_key_fn=None,
) -> int:
    """Max Q ; a Q proche, tie-break latence (et energie pour MADQN)."""
    margin_scale = tie_margin if tie_margin is not None else Q_TIE_MARGIN
    key_fn = sort_key_fn or latency_sort_key
    best_q = max(float(q[i]) for i in valid if 0 <= i < len(q))
    margin = margin_scale * (abs(best_q) + 1.0)
    candidates = [i for i in valid if 0 <= i < len(q) and float(q[i]) >= best_q - margin]
    node_by_idx = {n["index"]: n for n in nodes}
    candidates.sort(
        key=lambda i: key_fn(
            node_by_idx.get(i, {"name": "", "index": i, "uplink_latency": 0.0, "energy": 0.0})
        )
    )
    return int(candidates[0])


def _madqn_select_action(agent: MADQNAgent, row: dict, valid: list[int], nodes: list[dict]) -> int:
    """Q local + leger biais latence ; tie-break elargi si Q proches."""
    node_by_idx = {n["index"]: n for n in nodes}
    scored: list[tuple[int, float]] = []
    for i in valid:
        q = agent.q_scalar(agent._local_obs(row, i))
        uplink = float(node_by_idx[i].get("uplink_latency", 0.0) or 0.0)
        energy = float(node_by_idx[i].get("energy", 0.0) or 0.0)
        score = (
            q
            - EVAL_UPLINK_BIAS * (uplink / max(EVAL_UPLINK_REF_MS, 1e-6))
            - EVAL_ENERGY_BIAS * (energy / max(EVAL_ENERGY_REF, 1e-6))
        )
        scored.append((i, score))
    best_score = max(s for _, s in scored)
    margin = Q_TIE_MARGIN * (abs(best_score) + 1.0)
    candidates = [i for i, s in scored if s >= best_score - margin]
    if len(candidates) == 1:
        return int(candidates[0])
    q_arr = np.full(int(row["action_space_size"]), -np.inf, dtype=np.float32)
    for i, s in scored:
        q_arr[i] = s
    return _action_with_ff_tiebreak_q(
        q_arr, candidates, nodes,
        tie_margin=0.0,
        sort_key_fn=madqn_sort_key,
    )


def _dqn_action_with_ff_tiebreak(
    agent: DQNAgent,
    state,
    valid: list[int],
    nodes: list[dict],
) -> int:
    q = agent.q_values(state)
    return _action_with_ff_tiebreak_q(q, valid, nodes)


def select_action(
    row: dict,
    nodes: list[dict],
    epsilon: float,
    agent: DQNAgent | MADQNAgent | None = None,
) -> tuple[int, str]:
    valid = feasible_indices(row, nodes)
    if random.random() < epsilon:
        weights = [1.0 / (rank + 1) for rank in range(len(valid))]
        return random.choices(valid, weights=weights, k=1)[0], "epsilon_explore"

    if agent is None:
        agent = load_agent()
    if agent is not None:
        if isinstance(agent, MADQNAgent):
            return _madqn_select_action(agent, row, valid, nodes), "madqn_greedy"
        state = state_features(row)
        if state.shape[0] == agent.input_dim:
            return _dqn_action_with_ff_tiebreak(agent, state, valid, nodes), "dqn_greedy"

    return valid[0], "latency_greedy_bootstrap"


def predict_step(episode: int, step: int) -> int:
    row = read_predict_state_row()
    if row is None:
        raise ValueError(f"predict_state introuvable ep={episode} step={step}")

    nodes = parse_nodes(row)
    epsilon = get_epsilon()
    agent = load_agent()
    action_index, _source = select_action(row, nodes, epsilon, agent)
    return action_index
