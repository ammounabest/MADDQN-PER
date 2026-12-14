"""Barres moyenne ± ecart-type multi-seeds (latence, energie, score)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SUMMARY_CSV = RESULTS_DIR / "comparison_seeds_summary.csv"
OUT_LAT = RESULTS_DIR / "fig_seeds_latency_mean_std.png"
OUT_EN = RESULTS_DIR / "fig_seeds_energy_mean_std.png"
OUT_SCORE = RESULTS_DIR / "fig_seeds_score_mean_std.png"

COLORS = {
    "DQN": "#c62828",
    "Double-DQN": "#6a1b9a",
    "MADQN": "#00838f",
    "MADQN+PER": "#1565c0",
}


def _load_summary() -> list[dict]:
    if not SUMMARY_CSV.exists():
        return []
    rows: list[dict] = []
    with SUMMARY_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "label": row["Politique"],
                "n": int(row["Seeds"]),
                "lat_mean": float(row["Latence_moy"]),
                "lat_std": float(row["Latence_std"]),
                "en_mean": float(row["Energie_moy"]),
                "en_std": float(row["Energie_std"]),
                "score_mean": float(row["Score_moy"]),
                "score_std": float(row["Score_std"]),
            })
    return rows


def _bar_plot(
    rows: list[dict], metric_mean: str, metric_std: str,
    ylabel: str, title: str, out: Path, show: bool,
) -> None:
    if not rows:
        print(f"  (skip) {SUMMARY_CSV} absent — lancez aggregate_seeds.py")
        return
    labels = [r["label"] for r in rows]
    means = [r[metric_mean] for r in rows]
    stds = [r[metric_std] for r in rows]
    colors = [COLORS.get(l, "#333333") for l in labels]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.2), 5))
    bars = ax.bar(
        x, means, yerr=stds, capsize=4, color=colors,
        width=0.55, edgecolor="black", linewidth=0.4,
        error_kw={"elinewidth": 1.2, "capthick": 1.2},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ns = [r["n"] for r in rows]
    ax.set_title(f"{title} (mean $\\pm$ std, $n$={min(ns)}–{max(ns)} seeds)")
    ax.grid(True, axis="y", alpha=0.25)
    for b, m, s in zip(bars, means, stds):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + s,
            f"{m:,.0f}", ha="center", va="bottom", fontsize=8,
        )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  -> {out}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Graphiques multi-seeds moy±std")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    print("plot_seeds_summary.py")
    rows = _load_summary()
    if rows and rows[0]["n"] < 2:
        print("  Attention: 1 seule seed — lancez run_multi_seed.ps1 -Seeds 5 pour des barres d'erreur fiables.")
    rows.sort(key=lambda r: r["score_mean"])
    _bar_plot(rows, "lat_mean", "lat_std", "Total application latency (ms)",
              "Total Application Latency", OUT_LAT, args.show)
    _bar_plot(rows, "en_mean", "en_std", "Total energy consumption",
              "Total Energy Consumption", OUT_EN, args.show)
    _bar_plot(rows, "score_mean", "score_std", "Composite score (lower is better)",
              "Composite Placement Score", OUT_SCORE, args.show)


if __name__ == "__main__":
    main()
