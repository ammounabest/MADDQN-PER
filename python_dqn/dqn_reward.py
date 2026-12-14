"""References et recompense normalisee — formule unique 0.6 latence + 0.4 energie."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from dqn_config import (
    HYBRID_EPISODE_LAMBDA,
    HYBRID_EPISODE_REWARD,
    REF_PERCENTILE,
    REWARD_ENERGY_WEIGHT,
    REWARD_LATENCY_WEIGHT,
    episode_split,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SESSION_FILE = DATA_DIR / "dqn_session.json"
REWARD_FILE = DATA_DIR / "reward.csv"


def compute_refs(latencies: list[float], energies: list[float]) -> tuple[float, float]:
    if not latencies or not energies:
        return 1.0, 1.0
    lat_arr = np.array(latencies, dtype=float)
    en_arr = np.array(energies, dtype=float)
    lat_ref = float(np.percentile(lat_arr, REF_PERCENTILE))
    en_ref = float(np.percentile(en_arr, REF_PERCENTILE))
    if lat_ref <= 0:
        lat_ref = float(np.mean(lat_arr)) or 1.0
    if en_ref <= 0:
        en_ref = float(np.mean(en_arr)) or 1.0
    return lat_ref, en_ref


def normalized_reward(
    latency_ms: float,
    energy: float,
    lat_ref: float,
    en_ref: float,
    device_name: str = "",
) -> float:
    del device_name  # conserve la signature pour train.py
    lat_term = min(2.0, max(0.0, latency_ms / max(lat_ref, 1e-6)))
    en_term = min(2.0, max(0.0, energy / max(en_ref, 1e-6)))
    return -(REWARD_LATENCY_WEIGHT * lat_term + REWARD_ENERGY_WEIGHT * en_term)


def sync_reward_csv_column(
    max_episode: int | None = None,
    ref_episode_ids: set[int] | None = None,
) -> int:
    """
    Reecrit la colonne reward de reward.csv avec R_episode (meme formule que train).
    Java ecrit d'abord un score lineaire brut ; le train remplace par la forme normalisee.
    Les refs P90 viennent de ref_episode_ids (train) pour eviter la fuite val/test.
    """
    if not REWARD_FILE.exists() or REWARD_FILE.stat().st_size == 0:
        return 0
    rows: list[dict[str, str]] = []
    with REWARD_FILE.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or [
            "episode", "steps", "latency_ms", "energy", "reward",
        ]
        for row in reader:
            rows.append(dict(row))
    if not rows:
        return 0

    lats: list[float] = []
    ens: list[float] = []
    for row in rows:
        try:
            ep = int(row["episode"])
            if max_episode is not None and ep > max_episode:
                continue
            if ref_episode_ids is not None and ep not in ref_episode_ids:
                continue
            lats.append(float(row["latency_ms"]))
            ens.append(float(row["energy"]))
        except (KeyError, ValueError, TypeError):
            continue
    if not lats:
        return 0
    ep_lat_ref, ep_en_ref = compute_refs(lats, ens)
    updated = 0
    for row in rows:
        try:
            ep = int(row["episode"])
            if max_episode is not None and ep > max_episode:
                continue
            lat = float(row["latency_ms"])
            en = float(row["energy"])
        except (KeyError, ValueError, TypeError):
            continue
        row["reward"] = f"{normalized_reward(lat, en, ep_lat_ref, ep_en_ref):.6f}"
        row["split"] = episode_split(ep)
        updated += 1

    if "split" not in fieldnames:
        fieldnames = list(fieldnames) + ["split"]

    with REWARD_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return updated


def load_episode_normalized_rewards(
    max_episode: int | None = None,
) -> list[tuple[int, float]]:
    """Reward par episode (formule unique normalisee) depuis reward.csv."""
    totals = load_episode_totals(max_episode)
    if not totals:
        return []
    lats = [v[0] for v in totals.values()]
    ens = [v[1] for v in totals.values()]
    ep_lat_ref, ep_en_ref = compute_refs(lats, ens)
    pairs = [
        (ep, normalized_reward(lat, en, ep_lat_ref, ep_en_ref))
        for ep, (lat, en) in sorted(totals.items())
    ]
    return pairs


def load_episode_totals(max_episode: int | None = None) -> dict[int, tuple[float, float]]:
    """Lit latency_ms / energy reels iFogSim depuis reward.csv (par episode)."""
    if not REWARD_FILE.exists():
        return {}
    totals: dict[int, tuple[float, float]] = {}
    with REWARD_FILE.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                ep = int(row["episode"])
                if max_episode is not None and ep > max_episode:
                    continue
                lat = float(row["latency_ms"])
                en = float(row["energy"])
            except (KeyError, ValueError, TypeError):
                continue
            totals[ep] = (lat, en)
    return totals


def hybrid_reward(
    step_reward: float,
    episode_reward: float | None,
    lam: float = HYBRID_EPISODE_LAMBDA,
) -> float:
    """R = R_step(proxy) + lambda * R_episode(totaux iFogSim)."""
    if episode_reward is None or not HYBRID_EPISODE_REWARD:
        return step_reward
    return step_reward + lam * episode_reward


def load_refs() -> tuple[float, float]:
    if not SESSION_FILE.exists():
        return 1.0, 1.0
    with SESSION_FILE.open(encoding="utf-8-sig") as f:
        session = json.load(f)
    return float(session.get("latency_ref_ms", 1.0)), float(session.get("energy_ref", 1.0))


def save_refs(lat_ref: float, en_ref: float) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = {}
    if SESSION_FILE.exists():
        with SESSION_FILE.open(encoding="utf-8-sig") as f:
            session = json.load(f)
    session["latency_ref_ms"] = lat_ref
    session["energy_ref"] = en_ref
    with SESSION_FILE.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(session, f, indent=2)
