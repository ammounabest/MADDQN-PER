"""
Serveur predict persistant : charge PyTorch une seule fois.
Protocole:
  PREDICT <ep> <step> -> OK <action>
  END_EPISODE        -> OK <epsilon>  (decay via dqn_config.py)
  RELOAD | QUIT

Modele : variable d'environnement DQN_MODEL_FILE (definie par Java RunDqnCHM / RunDoubleDqnCHM).
"""
from __future__ import annotations

import os
import sys

from dqn_session import decay_epsilon_after_episode
from predict_core import load_agent, predict_step, resolve_predict_model_path


def handle_command(line: str) -> bool:
    if line == "QUIT":
        print("BYE", flush=True)
        return False

    if line == "RELOAD":
        load_agent(force_reload=True)
        print("OK RELOADED", flush=True)
        return True

    if line == "END_EPISODE":
        try:
            epsilon = decay_epsilon_after_episode()
            print(f"OK {epsilon:.6f}", flush=True)
        except Exception as exc:
            print(f"ERR {exc}", flush=True)
        return True

    if line.startswith("PREDICT "):
        parts = line.split()
        if len(parts) != 3:
            print("ERR format PREDICT", flush=True)
            return True
        try:
            episode = int(parts[1])
            step = int(parts[2])
            action_index = predict_step(episode, step)
            print(f"OK {action_index}", flush=True)
        except Exception as exc:
            print(f"ERR {exc}", flush=True)
        return True

    print("ERR commande inconnue", flush=True)
    return True


def main() -> None:
    model_path = resolve_predict_model_path()
    if model_path is not None:
        print(f"predict_server: modele {model_path.name}", file=sys.stderr, flush=True)
    else:
        print("predict_server: aucun modele — bootstrap/greedy", file=sys.stderr, flush=True)
    load_agent(model_path=model_path)
    print("READY", flush=True)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if not handle_command(line):
            break


if __name__ == "__main__":
    main()
