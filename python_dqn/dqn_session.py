"""Persiste epsilon et compteurs entre les runs Java/Python."""
from __future__ import annotations

import json
from pathlib import Path

from dqn_config import EPSILON_DECAY, EPSILON_MIN, EPSILON_START

SESSION_FILE = Path(__file__).resolve().parent.parent / "data" / "dqn_session.json"


def load_session() -> dict:
    if not SESSION_FILE.exists():
        return {
            "epsilon": EPSILON_START,
            "epsilon_decay": True,
            "train_episodes_done": 0,
            "episodes_simulated": 0,
        }
    with SESSION_FILE.open(encoding="utf-8-sig") as f:
        return json.load(f)


def save_session(session: dict) -> None:
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SESSION_FILE.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(session, f, indent=2)


def get_epsilon() -> float:
    return float(load_session().get("epsilon", EPSILON_START))


def epsilon_for_episode(episode: int) -> float:
    """Epsilon theorique a l'episode N (formule dqn_config, lecture seule)."""
    if episode <= 1:
        return EPSILON_START
    return max(EPSILON_MIN, EPSILON_START * (EPSILON_DECAY ** (episode - 1)))


def decay_epsilon_after_episode() -> float:
    """
    Decay une fois par episode de simulation Java.
    Utilise toujours EPSILON_DECAY / EPSILON_MIN depuis dqn_config.py.
    """
    session = load_session()
    if not session.get("epsilon_decay", True):
        return float(session.get("epsilon", EPSILON_START))

    current = float(session.get("epsilon", EPSILON_START))
    eps = max(EPSILON_MIN, current * EPSILON_DECAY)
    session["epsilon"] = eps
    session["episodes_simulated"] = int(session.get("episodes_simulated", 0)) + 1
    save_session(session)
    return eps
