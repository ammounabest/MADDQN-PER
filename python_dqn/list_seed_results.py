"""Affiche les runs deja enregistres et ceux qui manquent."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from dqn_config import NUM_EVAL_SEEDS

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

ALGOS = ("dqn", "ddqn", "madqn_no_per", "madqn")
PREFIX = {
    "dqn": "dqn_results",
    "ddqn": "ddqn_results",
    "madqn_no_per": "madqn_no_per_results",
    "madqn": "madqn_results",
}


def _read(path: Path) -> tuple[float, float] | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    lat_m = re.search(r"LATENCE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
    en_m = re.search(r"ENERGIE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
    if not lat_m or not en_m:
        return None
    return float(lat_m.group(1)), float(en_m.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Etat des runs multi-seeds enregistres")
    parser.add_argument("--seeds", type=int, default=NUM_EVAL_SEEDS)
    args = parser.parse_args()

    done = 0
    total = args.seeds * len(ALGOS)
    print(f"Runs attendus: {total} ({args.seeds} seeds x 4 algos)\n")

    for seed in range(args.seeds):
        for algo in ALGOS:
            path = RESULTS_DIR / f"{PREFIX[algo]}_seed{seed}.txt"
            parsed = _read(path)
            if parsed:
                lat, en = parsed
                print(f"  OK  seed={seed} {algo:6} | lat={lat:,.0f} | en={en:,.0f} | {path.name}")
                done += 1
            else:
                print(f"  --  seed={seed} {algo:6} | MANQUANT")

    print(f"\nProgression: {done}/{total}")
    if done == total:
        print("Complet — lancez: py aggregate_seeds.py")


if __name__ == "__main__":
    main()
