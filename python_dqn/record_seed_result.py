"""Enregistre le resultat Java apres un run manuel (algo + seed)."""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
LOG_FILE = RESULTS_DIR / "seeds_log.csv"

ALGO_MAP = {
    "dqn": ("dqn_results.txt", "dqn_results"),
    "ddqn": ("ddqn_results.txt", "ddqn_results"),
    "madqn": ("madqn_results.txt", "madqn_results"),
    "madqn_no_per": ("madqn_no_per_results.txt", "madqn_no_per_results"),
}


def _parse_result(path: Path) -> tuple[str, float, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    pol_m = re.search(r"POLICY\s*=\s*(.+)", text)
    lat_m = re.search(r"LATENCE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
    en_m = re.search(r"ENERGIE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
    if not lat_m or not en_m:
        raise ValueError(f"Format invalide dans {path}")
    policy = pol_m.group(1).strip() if pol_m else ""
    return policy, float(lat_m.group(1)), float(en_m.group(1))


def _append_log(algo: str, seed: int, policy: str, latency: float, energy: float, dest: Path) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "algo": algo,
        "seed": seed,
        "policy": policy,
        "latency_ms": f"{latency:.4f}",
        "energy": f"{energy:.4f}",
        "file": dest.name,
    }
    write_header = not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def record_result(algo: str, seed: int) -> Path:
    if algo not in ALGO_MAP:
        raise ValueError(f"algo inconnu: {algo} — utiliser dqn, ddqn, madqn, madqn_no_per")
    src_name, prefix = ALGO_MAP[algo]
    src = RESULTS_DIR / src_name
    if not src.exists():
        raise FileNotFoundError(
            f"{src} introuvable — lancez d'abord l'eval Java "
            f"(RunDqnCHM / RunDoubleDqnCHM / RunMadqnCHM / RunMadqnNoPerCHM)"
        )
    dest = RESULTS_DIR / f"{prefix}_seed{seed}.txt"
    shutil.copy2(src, dest)
    policy, latency, energy = _parse_result(dest)
    _append_log(algo, seed, policy, latency, energy, dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copie results/*_results.txt vers *_seedN.txt + journal seeds_log.csv"
    )
    parser.add_argument("--algo", choices=["dqn", "ddqn", "madqn", "madqn_no_per"], required=True)
    parser.add_argument("--seed", type=int, required=True, help="ex. 0, 1, 2")
    args = parser.parse_args()

    dest = record_result(args.algo, args.seed)
    policy, lat, en = _parse_result(dest)
    print(f"Enregistre: {dest.name}")
    print(f"  {policy} | latence={lat:,.2f} ms | energie={en:,.2f}")
    print(f"  journal: {LOG_FILE.name}")


if __name__ == "__main__":
    main()
