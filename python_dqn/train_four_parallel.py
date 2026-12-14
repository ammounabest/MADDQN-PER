"""
Entrainement des 4 modeles en parallele (DQN, DDQN, MADQN, MADQN+PER).

Depuis cmd, dans python_dqn :

  python train_four_parallel.py --seeds 7
  python train_four_parallel.py --seeds 1 --start-seed 0
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from pathlib import Path

from dqn_features import TRANSITIONS_FILE

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable

MODELS = (
    ("dqn", "train_dqn.py"),
    ("ddqn", "train_ddqn.py"),
    ("madqn_no_per", "train_madqn_no_per.py"),
    ("madqn", "train_madqn.py"),
)


def _pump_output(prefix: str, proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if line:
            print(f"[{prefix}] {line}", flush=True)


def train_one_seed(seed: int, fresh: bool) -> None:
    print(f"\n======== SEED {seed} : 4 modeles en parallele ========", flush=True)
    procs: list[tuple[str, subprocess.Popen, threading.Thread]] = []
    for name, script in MODELS:
        cmd = [PYTHON, "-u", str(HERE / script), "--seed", str(seed)]
        if fresh:
            cmd.append("--fresh")
        print(f"  start {name}: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd,
            cwd=str(HERE),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        thread = threading.Thread(target=_pump_output, args=(f"{name} s{seed}", proc), daemon=True)
        thread.start()
        procs.append((name, proc, thread))

    failed: list[str] = []
    for name, proc, thread in procs:
        code = proc.wait()
        thread.join(timeout=2)
        if code != 0:
            failed.append(f"{name}(code={code})")
    if failed:
        raise SystemExit(f"Echec seed {seed}: {', '.join(failed)}")
    print(f"======== SEED {seed} OK ========", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4 modeles DQN en parallele")
    parser.add_argument("--seeds", type=int, default=7, help="nombre de seeds (defaut 7 : 0..6)")
    parser.add_argument("--start-seed", type=int, default=0, help="premiere seed (defaut 0)")
    parser.add_argument("--resume", action="store_true", help="ne pas passer --fresh")
    args = parser.parse_args()

    if not TRANSITIONS_FILE.exists() or TRANSITIONS_FILE.stat().st_size < 100:
        raise SystemExit(
            f"STOP: {TRANSITIONS_FILE} vide ou absent.\n"
            "Collectez d'abord 120 episodes : RunDqnMultiEpisode (120 notrain)"
        )

    first = args.start_seed
    last = args.start_seed + args.seeds - 1
    print(
        f"train_four_parallel.py — seeds {first}..{last} | "
        f"4 modeles en parallele par seed",
        flush=True,
    )
    for seed in range(first, last + 1):
        train_one_seed(seed, fresh=not args.resume)
    print("Termine.", flush=True)


if __name__ == "__main__":
    main()
