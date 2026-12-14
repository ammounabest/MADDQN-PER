"""Genere les courbes dediees MADQN+PER : loss, reward, TD-error vs loss PER."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dqn_config import TARGET_EPISODES, TRAIN_EPISODE_END, VAL_EPISODE_END
from plot_dqn_curves import LOSS_MADQN_FILE, load_loss_rows_for_algo, safe_savefig

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_LOSS = DATA_DIR / "fig_loss_madqn_per.png"
OUT_REWARD = DATA_DIR / "fig_reward_madqn_per.png"
OUT_TD = DATA_DIR / "fig_madqn_td_error_vs_loss.png"
COLOR = "#1565c0"
COLOR_EMA = "#e65100"
COLOR_RAW = "#2e7d32"
LOSS_EMA_ALPHA = 0.92
REWARD_MA_WINDOW = 5


def _load_madqn_rows(seed: int | None = None, max_episode: int = TARGET_EPISODES) -> list[dict]:
    rows = load_loss_rows_for_algo(
        "madqn", LOSS_MADQN_FILE, seed=seed, max_episode=max_episode,
    )
    rows.sort(key=lambda r: r["episode"])
    return rows


def _active_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for r in rows:
        if r["loss"] <= 0.0 and r["n_gradient_steps"] == 0:
            continue
        out.append(r)
    return out or rows


def _ema(values: list[float], alpha: float) -> list[float]:
    ema: list[float] = []
    val: float | None = None
    for v in values:
        if val is None:
            val = v
        else:
            val = alpha * val + (1.0 - alpha) * v
        ema.append(val)
    return ema


def generate_loss_figure(rows: list[dict]) -> None:
    active = _active_rows(rows)
    if not active:
        print(f"  (skip loss) {LOSS_MADQN_FILE} absent — lancez train_madqn.py")
        return

    ep = [r["episode"] for r in active]
    loss = [r["loss"] for r in active]
    ema = _ema(loss, LOSS_EMA_ALPHA)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ep, loss, color=COLOR, linewidth=1.2, alpha=0.55, label="PER-weighted loss")
    if active[0].get("loss_raw") is not None:
        raw = [r.get("loss_raw", r["loss"]) for r in active]
        ax.plot(ep, raw, color=COLOR_RAW, linewidth=1.2, alpha=0.55, label="Unweighted loss")
    ax.plot(ep, ema, color=COLOR_EMA, linewidth=2.0, label=f"EMA ($\\alpha$={LOSS_EMA_ALPHA})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average training loss (Smooth L1)")
    ax.set_title("Training Loss versus Episode (MADQN+PER)")
    ax.axvline(TRAIN_EPISODE_END + 0.5, color="0.45", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(VAL_EPISODE_END + 0.5, color="0.45", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="best")
    fig.tight_layout()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_savefig(fig, OUT_LOSS)
    plt.close(fig)
    print(f"  -> {OUT_LOSS}")


def generate_reward_figure(rows: list[dict], window: int = REWARD_MA_WINDOW) -> None:
    if not rows:
        print(f"  (skip reward) {LOSS_MADQN_FILE} absent — lancez train_madqn.py")
        return

    episodes = [r["episode"] for r in rows]
    rewards = np.array([r["reward"] for r in rows], dtype=float)
    best_i = int(np.argmax(rewards))
    best_ep = episodes[best_i]

    ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
    ma_ep = episodes[window - 1:]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(episodes, rewards, color=COLOR, linewidth=1.5, label="Episode reward")
    ax.plot(ma_ep, ma, color=COLOR_EMA, linestyle="--", linewidth=1.5,
            label=f"Moving average ({window} episodes)")
    ax.axvline(best_ep, color="red", linestyle=":", linewidth=1.5,
               label=f"Best episode ({best_ep})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode reward")
    ax.set_title("Episode Reward versus Training Progress (MADQN+PER)")
    ax.axvline(TRAIN_EPISODE_END + 0.5, color="0.45", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(VAL_EPISODE_END + 0.5, color="0.45", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="best")
    fig.tight_layout()
    safe_savefig(fig, OUT_REWARD)
    plt.close(fig)
    print(f"  -> {OUT_REWARD}")


def generate_td_error_figure(rows: list[dict]) -> None:
    active = _active_rows(rows)
    if not active or "td_error" not in active[0]:
        print("  (skip TD-error) colonne td_error absente — relancez train_madqn.py")
        return

    ep = [r["episode"] for r in active]
    td = [r["td_error"] for r in active]
    loss_per = [r["loss"] for r in active]
    loss_raw = [r.get("loss_raw", r["loss"]) for r in active]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    ax1.plot(ep, td, color=COLOR_RAW, linewidth=1.5, label=r"Mean TD error $|Q-y|$")
    ax1.set_ylabel("Mean TD error")
    ax1.set_title("Temporal-Difference Error and PER Loss (MADQN+PER)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best")

    ax2.plot(ep, loss_per, color=COLOR, linewidth=1.5, label="PER-weighted loss")
    ax2.plot(ep, loss_raw, color=COLOR_EMA, linewidth=1.5, linestyle="--", label="Unweighted loss")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Training loss")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="best")

    fig.tight_layout()
    safe_savefig(fig, OUT_TD)
    plt.close(fig)
    print(f"  -> {OUT_TD}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Figures dediees MADQN+PER")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-episode", type=int, default=TARGET_EPISODES)
    args = parser.parse_args()

    print(f"generate_madqn_figures.py — MADQN+PER (max_ep={args.max_episode})")
    rows = _load_madqn_rows(seed=args.seed, max_episode=args.max_episode)
    generate_loss_figure(rows)
    generate_reward_figure(rows)
    generate_td_error_figure(rows)


if __name__ == "__main__":
    main()
