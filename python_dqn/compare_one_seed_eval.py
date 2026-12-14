"""Compare latence/energie des 3 algos apres eval Java (1 seed de test)."""
from __future__ import annotations

import re
from pathlib import Path

from dqn_config import REWARD_ENERGY_WEIGHT, REWARD_LATENCY_WEIGHT

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

ALGOS = (
    ("DQN", "dqn_results.txt"),
    ("Double-DQN", "ddqn_results.txt"),
    ("MADQN+PER", "madqn_results.txt"),
)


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
    rows: list[tuple[str, float, float]] = []
    for label, fname in ALGOS:
        parsed = _read(RESULTS / fname)
        if parsed is None:
            print(f"  MANQUANT: results/{fname} — lancez l'eval Java correspondante")
            continue
        lat, en = parsed
        rows.append((label, lat, en))
        print(f"  {label:12} | latence={lat:,.0f} ms | energie={en:,.0f}")

    if len(rows) < 2:
        print("\nIl faut au moins 2 fichiers results/*_results.txt")
        return

    lats = [r[1] for r in rows]
    ens = [r[2] for r in rows]
    lat_min, lat_max = min(lats), max(lats)
    en_min, en_max = min(ens), max(ens)

    print(f"\nReward train: {REWARD_LATENCY_WEIGHT} lat / {REWARD_ENERGY_WEIGHT} en")
    print("\nClassement (plus bas = mieux) :")

    best_lat = min(rows, key=lambda r: r[1])
    best_en = min(rows, key=lambda r: r[2])
    print(f"  Latence  -> {best_lat[0]} ({best_lat[1]:,.0f} ms)")
    print(f"  Energie  -> {best_en[0]} ({best_en[2]:,.0f})")

    scored: list[tuple[str, float, float, float]] = []
    for label, lat, en in rows:
        lat_n = 0.0 if lat_max <= lat_min else (lat - lat_min) / (lat_max - lat_min)
        en_n = 0.0 if en_max <= en_min else (en - en_min) / (en_max - en_min)
        score = REWARD_LATENCY_WEIGHT * lat_n + REWARD_ENERGY_WEIGHT * en_n
        scored.append((label, score, lat, en))
    scored.sort(key=lambda x: x[1])
    print(f"  Score    -> {scored[0][0]} ({scored[0][1]:.4f})")

    madqn = next((r for r in rows if r[0] == "MADQN+PER"), None)
    if madqn:
        wins_lat = madqn[1] == best_lat[1]
        wins_en = madqn[2] == best_en[2]
        if wins_lat and wins_en:
            print("\n=> MADQN+PER gagne latence ET energie sur cette seed.")
            print("   Fixez cette config et lancez 5 seeds finales (aggregate_seeds.py).")
        else:
            parts = []
            if not wins_lat:
                parts.append(f"latence ({best_lat[0]} devant)")
            if not wins_en:
                parts.append(f"energie ({best_en[0]} devant)")
            print(f"\n=> MADQN+PER pas encore 1er en : {', '.join(parts)}.")
            print("   Ajustez dqn_config.py puis re-train (--fresh) avant multi-seeds.")


if __name__ == "__main__":
    print("compare_one_seed_eval.py — resultats eval Java courants\n")
    main()
