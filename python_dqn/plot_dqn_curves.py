"""

Figures conservees :

  - fig_loss_all_policies_overlay.png      (loss brute, echelle lineaire)

  - fig_loss_all_policies_overlay_log.png  (loss brute, echelle log)

  - fig_loss_dqn_ddqn_madqn_overlay_norm.png (loss normalisee [0,1] par modele)

  - fig_reward_all_policies.png            (reward + moyenne mobile, tous algos)

  - fig_max_q_vs_episode.png               (max Q moyen par episode)

  - fig_epsilon_vs_episode.png

  - fig_comparison_latency.png

  - fig_comparison_energy.png



MADQN+PER dedie : generate_madqn_figures.py

  - fig_loss_madqn_per.png

  - fig_reward_madqn_per.png

  - fig_madqn_td_error_vs_loss.png

"""

from __future__ import annotations



import argparse

import csv

import re

from pathlib import Path



import matplotlib.pyplot as plt

import numpy as np

from dqn_config import (
    NUM_EVAL_SEEDS,
    TARGET_EPISODES,
    TRAIN_EPISODE_END,
    VAL_EPISODE_END,
    episode_split,
)



ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"

RESULTS_DIR = ROOT / "results"

SUMMARY_CSV = RESULTS_DIR / "comparison_seeds_summary.csv"



LOSS_DQN_FILE = DATA_DIR / "training_loss_dqn.csv"

LOSS_DDQN_FILE = DATA_DIR / "training_loss_ddqn.csv"

LOSS_MADQN_FILE = DATA_DIR / "training_loss_madqn.csv"

LOSS_MADQN_NO_PER_FILE = DATA_DIR / "training_loss_madqn_no_per.csv"



ALGO_LOSS_SPECS: tuple[tuple[str, str, Path], ...] = (

    ("dqn", "DQN", LOSS_DQN_FILE),

    ("ddqn", "Double-DQN", LOSS_DDQN_FILE),

    ("madqn_no_per", "MADQN", LOSS_MADQN_NO_PER_FILE),

    ("madqn", "MADQN+PER", LOSS_MADQN_FILE),

)



OUT_LOSS_ALL = DATA_DIR / "fig_loss_all_policies_overlay.png"

OUT_LOSS_LOG = DATA_DIR / "fig_loss_all_policies_overlay_log.png"

OUT_LOSS_NORM = DATA_DIR / "fig_loss_dqn_ddqn_madqn_overlay_norm.png"

OUT_REWARD_ALL = DATA_DIR / "fig_reward_all_policies.png"

OUT_MAX_Q = DATA_DIR / "fig_max_q_vs_episode.png"

OUT_EPSILON = DATA_DIR / "fig_epsilon_vs_episode.png"

OUT_LAT_CMP = DATA_DIR / "fig_comparison_latency.png"

OUT_EN_CMP = DATA_DIR / "fig_comparison_energy.png"



REWARD_MA_WINDOW = 5



KEEP_FIGS = {

    OUT_LOSS_ALL, OUT_LOSS_LOG, OUT_LOSS_NORM, OUT_REWARD_ALL, OUT_MAX_Q, OUT_EPSILON,

    OUT_LAT_CMP, OUT_EN_CMP,

    DATA_DIR / "fig_loss_madqn_per.png",

    DATA_DIR / "fig_reward_madqn_per.png",

    DATA_DIR / "fig_madqn_td_error_vs_loss.png",

}



REMOVED_FIGS = [

    DATA_DIR / "fig_loss_dqn.png",

    DATA_DIR / "fig_loss_ddqn.png",

    DATA_DIR / "fig_loss_madqn.png",

    DATA_DIR / "fig_loss_dqn_vs_ddqn.png",

    DATA_DIR / "fig_loss_dqn_vs_ddqn_overlay.png",

    DATA_DIR / "fig_loss_dqn_ddqn_madqn.png",

    DATA_DIR / "fig_loss_all_policies.png",

    DATA_DIR / "fig_loss_dqn_ddqn_madqn_overlay.png",

    DATA_DIR / "fig_loss_all_policies_overlay_norm.png",

    DATA_DIR / "fig_loss_dqn_vs_ddqn_overlay_norm.png",

    DATA_DIR / "fig_reward_collecte_vs_episode.png",

    DATA_DIR / "fig_cumulative_reward_collecte.png",

    DATA_DIR / "fig_reward_dqn_vs_ddqn.png",

    DATA_DIR / "fig_cumulative_reward_dqn_vs_ddqn.png",

    DATA_DIR / "fig_reward_dqn_ddqn_madqn.png",

    DATA_DIR / "fig_cumulative_reward_dqn_ddqn_madqn.png",

    DATA_DIR / "fig_reward_all_policies.png",

    DATA_DIR / "fig_cumulative_reward_all_policies.png",

    DATA_DIR / "fig_algorithm_madqn.png",

    DATA_DIR / "fig_reward_madqn_by_epoch.png",

    DATA_DIR / "fig_loss_vs_episode.png",

    DATA_DIR / "fig_loss_vs_episode_raw.png",

    DATA_DIR / "fig_reward_vs_episode.png",

    DATA_DIR / "fig_collection_latency_energy.png",

    DATA_DIR / "fig_dqn_article_panel.png",

    DATA_DIR / "loss_vs_episode.png",

]



COLORS = {

    "epsilon": "#2e7d32",

    "Random": "#6c757d",

    "First-Fit": "#0d6efd",

    "DQN": "#c62828",

    "Double-DQN": "#6a1b9a",

    "MADQN+PER": "#1565c0",

    "MADQN": "#00838f",

}



POLICY_BAR_ORDER = (

    "Random", "First-Fit", "DQN", "Double-DQN", "MADQN", "MADQN+PER",

)





def safe_savefig(fig: plt.Figure, path: Path, **kwargs) -> None:
    """Ecrit en memoire puis remplace le PNG (evite OSError Windows si le fichier est ouvert)."""
    from io import BytesIO

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".png"
    fmt = suffix.lstrip(".").lower()
    if fmt == "jpg":
        fmt = "jpeg"
    save_kw = {"dpi": 150, "bbox_inches": "tight", "facecolor": "white", "format": fmt}
    save_kw.update(kwargs)
    buf = BytesIO()
    fig.savefig(buf, **save_kw)
    data = buf.getvalue()
    tmp = path.with_name(path.stem + ".__tmp__" + suffix)
    try:
        tmp.write_bytes(data)
        try:
            tmp.replace(path)
        except OSError:
            try:
                path.unlink()
                tmp.replace(path)
            except OSError:
                alt = path.with_name(path.stem + "_new" + suffix)
                alt.write_bytes(data)
                print(f"  (fichier verrouille, ecrit {alt.name})")
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _savefig(fig: plt.Figure, path: Path, show: bool) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    safe_savefig(fig, path)

    print(f"  -> {path}")

    if show:

        plt.show()

    plt.close(fig)





def load_loss_rows(path: Path) -> list[dict]:

    if not path.exists() or path.stat().st_size == 0:

        return []

    rows: list[dict] = []

    with path.open(newline="", encoding="utf-8") as f:

        for row in csv.DictReader(f):

            entry: dict = {

                "episode": int(row["episode"]),

                "loss": float(row["loss"]),

                "epsilon": float(row.get("epsilon", 0.0)),

                "reward": float(row.get("reward", 0.0)),

                "n_gradient_steps": int(row.get("n_gradient_steps", 0) or 0),

            }

            for opt in ("loss_raw", "td_error", "max_q", "mean_q", "loss_ema"):

                if row.get(opt):

                    entry[opt] = float(row[opt])

            rows.append(entry)

    return rows





def _seed_loss_path(algo_key: str, seed: int) -> Path:

    return DATA_DIR / f"training_loss_{algo_key}_seed{seed}.csv"





def _merge_episode_rows(groups: dict[int, list[dict]]) -> list[dict]:

    merged: list[dict] = []

    numeric_keys = (

        "loss", "loss_raw", "td_error", "max_q", "mean_q",

        "epsilon", "reward", "latency_ms", "energy",

    )

    for episode in sorted(groups):

        bucket = groups[episode]

        row: dict = {"episode": episode, "split": episode_split(episode)}

        for key in numeric_keys:

            vals = [float(r[key]) for r in bucket if key in r]

            if vals:

                row[key] = float(np.mean(vals))

        steps = [int(r.get("n_gradient_steps", 0) or 0) for r in bucket]

        if steps:

            row["n_gradient_steps"] = int(round(np.mean(steps)))

        merged.append(row)

    return merged





def load_loss_rows_for_algo(

    algo_key: str,

    canonical: Path,

    *,

    seed: int | None = None,

    max_episode: int = TARGET_EPISODES,

) -> list[dict]:

    """Charge loss depuis training_loss_{algo}_seed{N}.csv (moyenne si seed=None)."""

    if seed is not None:

        path = _seed_loss_path(algo_key, seed)

        rows = load_loss_rows(path)

        if not rows and canonical.exists():

            rows = load_loss_rows(canonical)

        return [r for r in rows if int(r["episode"]) <= max_episode]



    groups: dict[int, list[dict]] = {}

    found_seed = False

    for s in range(NUM_EVAL_SEEDS):

        path = _seed_loss_path(algo_key, s)

        if not path.exists():

            continue

        found_seed = True

        for row in load_loss_rows(path):

            ep = int(row["episode"])

            if ep > max_episode:

                continue

            groups.setdefault(ep, []).append(row)

    if found_seed:

        return _merge_episode_rows(groups)



    rows = load_loss_rows(canonical)

    return [r for r in rows if int(r["episode"]) <= max_episode]





def sync_canonical_loss_files(max_episode: int = TARGET_EPISODES) -> None:

    """Reecrit training_loss_*.csv (moyenne multi-seeds, <= max_episode)."""

    fieldnames = [

        "episode", "split", "loss", "loss_raw", "td_error", "max_q", "mean_q",

        "epsilon", "latency_ms", "energy", "reward",

        "transitions", "n_gradient_steps", "algo",

    ]

    for algo_key, _label, canonical in ALGO_LOSS_SPECS:

        rows = load_loss_rows_for_algo(algo_key, canonical, max_episode=max_episode)

        if not rows:

            continue

        canonical.parent.mkdir(parents=True, exist_ok=True)

        with canonical.open("w", newline="", encoding="utf-8") as f:

            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")

            writer.writeheader()

            writer.writerows(rows)

        print(f"  sync {canonical.name} ({len(rows)} ep., <= {max_episode})")





def _available_train_series(

    dqn_rows: list[dict],

    ddqn_rows: list[dict],

    madqn_no_per_rows: list[dict],

    madqn_rows: list[dict],

) -> list[tuple[str, list[dict], str]]:

    series: list[tuple[str, list[dict], str]] = []

    if dqn_rows:

        series.append(("DQN", dqn_rows, COLORS["DQN"]))

    if ddqn_rows:

        series.append(("Double-DQN", ddqn_rows, COLORS["Double-DQN"]))

    if madqn_no_per_rows:

        series.append(("MADQN", madqn_no_per_rows, COLORS["MADQN"]))

    if madqn_rows:

        series.append(("MADQN+PER", madqn_rows, COLORS["MADQN+PER"]))

    return series


def _mark_split_boundaries(ax) -> None:
    ax.axvline(TRAIN_EPISODE_END + 0.5, color="0.45", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(VAL_EPISODE_END + 0.5, color="0.45", linestyle=":", linewidth=1.0, alpha=0.7)


def _loss_episodes_after_train_start(

    rows: list[dict],

    use_raw: bool = False,

) -> tuple[list[int], list[float]]:

    episodes: list[int] = []

    losses: list[float] = []

    for r in rows:

        steps = int(r.get("n_gradient_steps", 0))

        key = "loss_raw" if use_raw and "loss_raw" in r else "loss"

        loss = float(r[key])

        if loss <= 0.0 and steps == 0:

            continue

        episodes.append(int(r["episode"]))

        losses.append(loss)

    if not episodes:

        episodes = [int(r["episode"]) for r in rows]

        key = "loss_raw" if use_raw and rows and "loss_raw" in rows[0] else "loss"

        losses = [float(r[key]) for r in rows]

    return episodes, losses





def _metric_series(

    rows: list[dict], key: str,

) -> tuple[list[int], list[float]]:

    episodes: list[int] = []

    values: list[float] = []

    for r in rows:

        if key not in r:

            continue

        steps = int(r.get("n_gradient_steps", 0))

        val = float(r[key])

        if val <= 0.0 and steps == 0:

            continue

        episodes.append(int(r["episode"]))

        values.append(val)

    return episodes, values





def _moving_average(values: list[float], window: int) -> list[float]:

    if len(values) < window:

        return []

    arr = np.array(values, dtype=float)

    kernel = np.ones(window) / window

    return list(np.convolve(arr, kernel, mode="valid"))





def plot_loss_all_models(

    series: list[tuple[str, list[dict], str]],

    show: bool,

    log_scale: bool = False,

) -> None:

    if len(series) < 2:

        print("  (skip loss overlay) il faut au moins 2 training_loss_*.csv")

        return

    fig, ax = plt.subplots(figsize=(9, 5))

    for label, rows, color in series:

        ep, loss = _loss_episodes_after_train_start(rows, use_raw=True)

        if not ep:

            continue

        ax.plot(ep, loss, color=color, linewidth=1.5, label=label, alpha=0.9)

    ax.set_xlabel("Episode")

    ylabel = "Average training loss (Smooth L1)"

    if log_scale:

        ax.set_yscale("log")

        ylabel = "Average training loss (log scale)"

    ax.set_ylabel(ylabel)

    title = "Training Loss versus Episode"

    if log_scale:

        title = "Training Loss versus Episode (Logarithmic Scale)"

    ax.set_title(title)

    _mark_split_boundaries(ax)

    ax.grid(True, alpha=0.25, which="both")

    ax.set_axisbelow(True)

    ax.legend(loc="best", fontsize=8)

    out = OUT_LOSS_LOG if log_scale else OUT_LOSS_ALL

    _savefig(fig, out, show)





def _normalize_minmax(values: list[float]) -> list[float]:
    """Min-max par serie : 0 = min, 1 = max (courbes comparables entre algos)."""
    if not values:
        return []
    arr = np.array(values, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return [0.0] * len(values)
    return list((arr - lo) / (hi - lo))


def plot_loss_all_models_norm(
    series: list[tuple[str, list[dict], str]],
    show: bool,
) -> None:
    if len(series) < 2:
        print("  (skip loss overlay norm) il faut au moins 2 training_loss_*.csv")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, rows, color in series:
        ep, loss = _loss_episodes_after_train_start(rows, use_raw=True)
        if not ep:
            continue
        loss_norm = _normalize_minmax(loss)
        ax.plot(ep, loss_norm, color=color, linewidth=1.5, label=label, alpha=0.9)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Min–max normalized loss")
    ax.set_title("Normalized Training Loss versus Episode")
    ax.set_ylim(-0.02, 1.05)
    _mark_split_boundaries(ax)
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="best", fontsize=8)
    _savefig(fig, OUT_LOSS_NORM, show)


def plot_reward_all_models(

    series: list[tuple[str, list[dict], str]],

    show: bool,

    window: int = REWARD_MA_WINDOW,

) -> None:

    if not series:

        print("  (skip reward) aucun training_loss_*.csv")

        return

    fig, ax = plt.subplots(figsize=(9, 5))

    for label, rows, color in series:

        episodes = [r["episode"] for r in rows]

        rewards = [r["reward"] for r in rows]

        ax.plot(episodes, rewards, color=color, linewidth=1.0, alpha=0.35)

        ma = _moving_average(rewards, window)

        if ma:

            ma_ep = episodes[window - 1:]

            ax.plot(

                ma_ep, ma, color=color, linewidth=2.0,

                label=f"{label} ({window}-episode MA)",

            )

    ax.set_xlabel("Episode")

    ax.set_ylabel("Episode reward")

    ax.set_title("Episode Reward versus Training Progress")

    _mark_split_boundaries(ax)

    ax.grid(True, alpha=0.25)

    ax.set_axisbelow(True)

    ax.legend(loc="best", fontsize=8)

    _savefig(fig, OUT_REWARD_ALL, show)





def plot_max_q_all_models(

    series: list[tuple[str, list[dict], str]],

    show: bool,

) -> None:

    has_data = any("max_q" in r for _, rows, _ in series for r in rows)

    if not has_data:

        print("  (skip max Q) colonne max_q absente — relancez l'entrainement")

        return

    fig, ax = plt.subplots(figsize=(9, 5))

    plotted = False

    for label, rows, color in series:

        ep, max_q = _metric_series(rows, "max_q")

        if not ep:

            continue

        ax.plot(ep, max_q, color=color, linewidth=1.5, label=label, alpha=0.9)

        plotted = True

    if not plotted:

        print("  (skip max Q) aucune valeur max_q valide")

        plt.close(fig)

        return

    ax.set_xlabel("Episode")

    ax.set_ylabel("Mean maximum Q-value")

    ax.set_title("Maximum Q-Value versus Episode")

    _mark_split_boundaries(ax)

    ax.grid(True, alpha=0.25)

    ax.set_axisbelow(True)

    ax.legend(loc="best", fontsize=8)

    _savefig(fig, OUT_MAX_Q, show)





def plot_epsilon_vs_episode(rows: list[dict], show: bool) -> None:

    episodes = [r["episode"] for r in rows]

    epsilons = [r["epsilon"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(episodes, epsilons, color=COLORS["epsilon"], linewidth=1.6, label=r"Exploration rate $\varepsilon$")

    ax.set_xlabel("Episode")

    ax.set_ylabel(r"Exploration rate $\varepsilon$")

    ax.set_title("Exploration Rate versus Episode")

    _mark_split_boundaries(ax)

    ax.set_ylim(0, 1.05)

    ax.grid(True, alpha=0.25)

    ax.set_axisbelow(True)

    ax.legend(loc="best")

    _savefig(fig, OUT_EPSILON, show)





def load_policy_results(*, use_summary: bool = False) -> tuple[dict[str, dict[str, float]], str]:
    mapping = {
        "random_results.txt": "Random",
        "firstfit_results.txt": "First-Fit",
        "dqn_results.txt": "DQN",
        "ddqn_results.txt": "Double-DQN",
        "madqn_no_per_results.txt": "MADQN",
        "madqn_results.txt": "MADQN+PER",
    }

    def from_txt() -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for filename, label in mapping.items():
            path = RESULTS_DIR / filename
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            lat_m = re.search(r"LATENCE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
            en_m = re.search(r"ENERGIE_TOTALE\s*=\s*([0-9.eE+-]+)", text)
            if lat_m and en_m:
                out[label] = {
                    "latency_ms": float(lat_m.group(1)),
                    "energy": float(en_m.group(1)),
                }
        return out

    def from_summary() -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        if not SUMMARY_CSV.exists():
            return out
        with SUMMARY_CSV.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["Politique"]] = {
                    "latency_ms": float(row["Latence_moy"]),
                    "energy": float(row["Energie_moy"]),
                }
        return out

    if use_summary:
        summary = from_summary()
        if summary:
            return summary, "multi-seed mean"
    txt = from_txt()
    if txt:
        return txt, "single-run evaluation"
    summary = from_summary()
    if summary:
        return summary, "multi-seed mean"
    return {}, ""





def plot_comparison_bars(
    policies: dict[str, dict[str, float]], show: bool, source_label: str = "",
) -> None:

    order = [p for p in POLICY_BAR_ORDER if p in policies]

    if len(order) < 2:

        print("  (skip comparaison) pas assez de results/*.txt")

        return



    lats = [policies[p]["latency_ms"] for p in order]

    ens = [policies[p]["energy"] for p in order]

    colors = [COLORS.get(p, "#333333") for p in order]

    x = np.arange(len(order))



    fig, ax = plt.subplots(figsize=(max(7, len(order) * 1.1), 5))

    bars = ax.bar(x, lats, color=colors, width=0.55, edgecolor="black", linewidth=0.4)

    ax.set_xticks(x)

    ax.set_xticklabels(order)

    ax.set_ylabel("Total application latency (ms)")

    ax.set_title("Total Application Latency by Placement Policy")

    ax.grid(True, axis="y", alpha=0.25)

    for b, v in zip(bars, lats):

        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:,.0f}",

                ha="center", va="bottom", fontsize=8)

    _savefig(fig, OUT_LAT_CMP, show)



    fig, ax = plt.subplots(figsize=(max(7, len(order) * 1.1), 5))

    bars = ax.bar(x, ens, color=colors, width=0.55, edgecolor="black", linewidth=0.4)

    ax.set_xticks(x)

    ax.set_xticklabels(order)

    ax.set_ylabel("Total energy consumption")

    ax.set_title("Total Energy Consumption by Placement Policy")

    ax.grid(True, axis="y", alpha=0.25)

    for b, v in zip(bars, ens):

        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:,.0f}",

                ha="center", va="bottom", fontsize=8)

    _savefig(fig, OUT_EN_CMP, show)





def _remove_extra_figs() -> None:

    for path in REMOVED_FIGS:

        if path.exists() and path not in KEEP_FIGS:

            path.unlink()

            print(f"  (supprime) {path.name}")





def main() -> None:

    parser = argparse.ArgumentParser(description="Figures DQN : loss, reward, max Q, epsilon")

    parser.add_argument("--show", action="store_true", help="Afficher les fenetres matplotlib")

    parser.add_argument(

        "--seed", type=int, default=None,

        help="Seed unique pour les courbes (defaut: moyenne seeds 0..N-1)",

    )

    parser.add_argument(

        "--max-episode", type=int, default=TARGET_EPISODES,

        help=f"Tronquer les courbes a N episodes (defaut: {TARGET_EPISODES})",

    )

    parser.add_argument(

        "--multi-seed-summary", action="store_true",

        help="Barres depuis comparison_seeds_summary.csv (moyenne multi-seeds)",

    )

    args = parser.parse_args()



    print(

        f"plot_dqn_curves.py — generation des figures "

        f"(max_ep={args.max_episode}, seed={args.seed if args.seed is not None else 'moyenne'})..."

    )

    _remove_extra_figs()



    print("Synchronisation training_loss_*.csv depuis les fichiers seed...")

    sync_canonical_loss_files(max_episode=args.max_episode)



    dqn_rows = load_loss_rows_for_algo("dqn", LOSS_DQN_FILE, seed=args.seed, max_episode=args.max_episode)

    ddqn_rows = load_loss_rows_for_algo("ddqn", LOSS_DDQN_FILE, seed=args.seed, max_episode=args.max_episode)

    madqn_no_per_rows = load_loss_rows_for_algo(

        "madqn_no_per", LOSS_MADQN_NO_PER_FILE, seed=args.seed, max_episode=args.max_episode,

    )

    madqn_rows = load_loss_rows_for_algo("madqn", LOSS_MADQN_FILE, seed=args.seed, max_episode=args.max_episode)

    all_series = _available_train_series(dqn_rows, ddqn_rows, madqn_no_per_rows, madqn_rows)

    policies, policy_src = load_policy_results(use_summary=args.multi_seed_summary)



    plot_loss_all_models(all_series, args.show, log_scale=False)

    plot_loss_all_models(all_series, args.show, log_scale=True)

    plot_loss_all_models_norm(all_series, args.show)

    plot_reward_all_models(all_series, args.show)

    plot_max_q_all_models(all_series, args.show)



    eps_rows = dqn_rows or ddqn_rows or madqn_rows

    if eps_rows:

        plot_epsilon_vs_episode(eps_rows, args.show)

    else:

        print("Pas de training_loss_*.csv pour epsilon")



    if policies:

        print(f"policies ({policy_src}): {', '.join(policies)}")

        plot_comparison_bars(policies, args.show, policy_src)



    print("Termine. Figures dans data/ (copie dans results/) :")

    fig_paths = (

        OUT_LOSS_ALL, OUT_LOSS_LOG, OUT_LOSS_NORM, OUT_REWARD_ALL, OUT_MAX_Q,

        OUT_EPSILON, OUT_LAT_CMP, OUT_EN_CMP,

    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for path in fig_paths:

        if path.exists():

            print(f"  {path.name}")

            dest = RESULTS_DIR / path.name

            dest.write_bytes(path.read_bytes())

    print("  fig_loss_madqn_per.png, fig_reward_madqn_per.png,")

    print("  fig_madqn_td_error_vs_loss.png  (via generate_madqn_figures.py)")





if __name__ == "__main__":

    main()


