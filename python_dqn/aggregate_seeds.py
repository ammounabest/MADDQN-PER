"""Agrege les resultats multi-seeds : moyenne, ecart-type, mediane, tests statistiques."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from dqn_config import NUM_EVAL_SEEDS, REWARD_ENERGY_WEIGHT, REWARD_LATENCY_WEIGHT

try:
    from scipy import stats as scipy_stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

ALGOS = (
    ("dqn", "DQN", "dqn_results"),
    ("ddqn", "Double-DQN", "ddqn_results"),
    ("madqn_no_per", "MADQN", "madqn_no_per_results"),
    ("madqn", "MADQN+PER", "madqn_results"),
)


def _read_result(path: Path) -> tuple[float, float] | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    lat_m = re.search(r"LATENCE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
    en_m = re.search(r"ENERGIE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
    if not lat_m or not en_m:
        return None
    return float(lat_m.group(1)), float(en_m.group(1))


def _composite(
    lat: float, en: float,
    lat_min: float, lat_max: float, en_min: float, en_max: float,
) -> float:
    lat_n = 0.0 if lat_max <= lat_min else (lat - lat_min) / (lat_max - lat_min)
    en_n = 0.0 if en_max <= en_min else (en - en_min) / (en_max - en_min)
    return REWARD_LATENCY_WEIGHT * lat_n + REWARD_ENERGY_WEIGHT * en_n


def _stats(arr: np.ndarray) -> dict[str, float]:
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0}
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
    }



def _format_ranking(
    summary: list[tuple[str, dict, dict, dict]],
    stat_idx: int,
    value_fmt: str,
    unit: str = "",
) -> list[str]:
    """Classement par moyenne (stat_idx: 1=latence, 2=energie, 3=score)."""
    ranked = sorted(summary, key=lambda x: x[stat_idx]["mean"])
    lines: list[str] = []
    for i, entry in enumerate(ranked, 1):
        label = entry[0]
        stats = entry[stat_idx]
        value = value_fmt.format(stats["mean"])
        suffix = f" {unit}".rstrip()
        lines.append(
            f"  {i}. {label:12} | moy={value}{suffix} | n={int(stats['n'])}"
        )
    return lines


def _print_rankings(summary: list[tuple[str, dict, dict, dict]]) -> None:
    """Affiche les classements latence / energie dans le terminal."""
    if not summary:
        return
    print("Classement LATENCE moyenne (plus bas = mieux) :")
    for line in _format_ranking(summary, 1, "{:,.0f}", "ms"):
        print(line)
    print()
    print("Classement ENERGIE moyenne (plus bas = mieux) :")
    for line in _format_ranking(summary, 2, "{:,.0f}"):
        print(line)
    print()


def _pairwise_metric_tests(
    by_algo: dict[str, list[dict]], metric: str, pairs: list[tuple[str, str]],
) -> list[str]:
    lines: list[str] = []
    for label_a, label_b in pairs:
        subset_a = [r[metric] for r in by_algo.get(label_a, [])]
        subset_b = [r[metric] for r in by_algo.get(label_b, [])]
        a = np.array(subset_a, dtype=float)
        b = np.array(subset_b, dtype=float)
        if len(a) < 2 or len(b) < 2:
            lines.append(f"  {label_a} vs {label_b}: n insuffisant (min 2 seeds/algo)")
            continue
        if not HAS_SCIPY:
            lines.append(
                f"  {label_a} vs {label_b}: pip install scipy pour les p-values"
            )
            continue
        _, p_welch = scipy_stats.ttest_ind(a, b, equal_var=False)
        _, p_mw = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
        sig = "*" if p_welch < 0.05 else "ns"
        lines.append(
            f"  {label_a} vs {label_b} ({metric}): "
            f"Welch p={p_welch:.4f} ({sig}) | Mann-Whitney p={p_mw:.4f}"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agregation multi-seeds DQN/DDQN/MADQN (moyenne, std, tests)"
    )
    parser.add_argument("--seeds", type=int, default=NUM_EVAL_SEEDS, help="seeds 0..N-1")
    args = parser.parse_args()

    rows: list[dict] = []
    for seed in range(args.seeds):
        for _key, label, prefix in ALGOS:
            path = RESULTS_DIR / f"{prefix}_seed{seed}.txt"
            parsed = _read_result(path)
            if parsed is None:
                print(f"  (manquant) {path.name}")
                continue
            lat, en = parsed
            rows.append({"seed": seed, "algo": label, "latency": lat, "energy": en})

    if not rows:
        print("Aucun fichier results/*_seed*.txt")
        print("Lancez: .\\scripts\\run_multi_seed.ps1 -Seeds 5")
        return

    lats = [r["latency"] for r in rows]
    ens = [r["energy"] for r in rows]
    lat_min, lat_max = min(lats), max(lats)
    en_min, en_max = min(ens), max(ens)
    for r in rows:
        r["score"] = _composite(r["latency"], r["energy"], lat_min, lat_max, en_min, en_max)

    print(f"\nDetail ({len(rows)} runs enregistres, seeds 0..{args.seeds - 1}):")
    for r in sorted(rows, key=lambda x: (x["seed"], x["algo"])):
        print(
            f"  seed={r['seed']} {r['algo']:12} | "
            f"lat={r['latency']:,.0f} | en={r['energy']:,.0f}"
        )
    print()

    by_algo: dict[str, list[dict]] = {}
    for r in rows:
        by_algo.setdefault(r["algo"], []).append(r)

    out_txt = RESULTS_DIR / "comparison_seeds_summary.txt"
    out_csv = RESULTS_DIR / "comparison_seeds_summary.csv"

    lines = [
        "SYNTHESE MULTI-SEEDS (memes hyperparametres, seeds 0..%d)" % (args.seeds - 1),
        "",
        "IMPORTANT: rapportez moyenne ± ecart-type (ou mediane), PAS le meilleur run seul.",
        "",
        "Politique    | n  | Latence moy±std (ms) | Latence mediane | "
        "Energie moy±std      | Score moy±std",
        "-------------+----+----------------------+-----------------"
        "+----------------------+--------------",
    ]
    csv_lines = [
        "Politique,Seeds,Latence_moy,Latence_std,Latence_mediane,"
        "Energie_moy,Energie_std,Energie_mediane,Score_moy,Score_std,Score_mediane",
    ]

    summary: list[tuple[str, dict, dict, dict]] = []
    for _key, label, _prefix in ALGOS:
        subset = by_algo.get(label, [])
        if not subset:
            continue
        lat_arr = np.array([r["latency"] for r in subset], dtype=float)
        en_arr = np.array([r["energy"] for r in subset], dtype=float)
        sc_arr = np.array([r["score"] for r in subset], dtype=float)
        lat_s = _stats(lat_arr)
        en_s = _stats(en_arr)
        sc_s = _stats(sc_arr)
        summary.append((label, lat_s, en_s, sc_s))

    summary.sort(key=lambda x: x[3]["mean"])
    for label, lat_s, en_s, sc_s in summary:
        n = int(lat_s["n"])
        lines.append(
            f"{label:12} | {n:2} | "
            f"{lat_s['mean']:,.0f} ± {lat_s['std']:,.0f}     | {lat_s['median']:,.0f}     | "
            f"{en_s['mean']:,.0f} ± {en_s['std']:,.0f}   | "
            f"{sc_s['mean']:.4f} ± {sc_s['std']:.4f}"
        )
        csv_lines.append(
            f"{label},{n},{lat_s['mean']:.4f},{lat_s['std']:.4f},{lat_s['median']:.4f},"
            f"{en_s['mean']:.4f},{en_s['std']:.4f},{en_s['median']:.4f},"
            f"{sc_s['mean']:.6f},{sc_s['std']:.6f},{sc_s['median']:.6f}"
        )

    lines.extend(["", "Classement LATENCE moyenne (plus bas = mieux) :"])
    lines.extend(_format_ranking(summary, 1, "{:,.0f}", "ms"))
    lines.extend(["", "Classement ENERGIE moyenne (plus bas = mieux) :"])
    lines.extend(_format_ranking(summary, 2, "{:,.0f}"))
    lines.extend(["", "Classement SCORE composite moyen (plus bas = mieux) :"])
    lines.extend(_format_ranking(summary, 3, "{:.4f}"))

    labels_present = [s[0] for s in summary]
    pairs: list[tuple[str, str]] = []
    for i, la in enumerate(labels_present):
        for lb in labels_present[i + 1:]:
            pairs.append((la, lb))

    if pairs:
        lines.extend(["", "Tests statistiques par paires (latence, * = p<0.05) :"])
        lines.extend(_pairwise_metric_tests(by_algo, "latency", pairs))
        lines.extend(["", "Tests statistiques par paires (energie) :"])
        lines.extend(_pairwise_metric_tests(by_algo, "energy", pairs))
        if not HAS_SCIPY:
            lines.append("")
            lines.append("  (pip install scipy pour activer Welch + Mann-Whitney)")

    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    _print_rankings(summary)
    print(f"  -> {out_txt}")
    print(f"  -> {out_csv}")
    if len(rows) < args.seeds * len(ALGOS):
        missing = args.seeds * len(ALGOS) - len(rows)
        print(f"\n  Attention: {missing} run(s) manquant(s) — viser {args.seeds} seeds x 4 algos.")


if __name__ == "__main__":
    main()
