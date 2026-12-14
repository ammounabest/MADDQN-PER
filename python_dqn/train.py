"""
Entrainement DQN — lit data/transitions.csv (+ reward.csv pour hybride).

Usage :
  python train_dqn.py          → dqn_model_classic.pth
  python train_ddqn.py         → dqn_model_ddqn.pth
  python train_madqn.py        → dqn_model_madqn.pth
  python train.py --algo dqn
  python train.py --algo ddqn
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from dqn_algo import AlgoProfile, clear_profile_checkpoints, deploy_model_path, profile_with_seed, resolve_algo
from dqn_config import (
    BATCH_SIZE,
    DOUBLE_DQN,
    EVAL_ENERGY_BIAS,
    EVAL_ENERGY_REF,
    EVAL_UPLINK_BIAS,
    EVAL_UPLINK_REF_MS,
    GAMMA,
    HYBRID_EPISODE_LAMBDA,
    HYBRID_EPISODE_REWARD,
    LEARNING_RATE,
    MADQN_REFINE_LR_FRAC,
    MADQN_REFINE_PASSES,
    MADQN_REFINE_STEPS,
    MADQN_STEPS_PER_EPISODE,
    MADQN_USE_DOUBLE_DQN,
    MIN_REPLAY_BEFORE_TRAIN,
    PER_ALPHA,
    PER_BETA_END,
    PER_BETA_START,
    PER_EPSILON,
    Q_TIE_MARGIN,
    REF_PERCENTILE,
    REFINE_LR_FRAC,
    REFINE_PASSES,
    REFINE_STEPS,
    REPLAY_BUFFER_SIZE,
    REWARD_ENERGY_WEIGHT,
    REWARD_LATENCY_WEIGHT,
    STEPS_PER_EPISODE,
    TARGET_EPISODES,
    TEST_EPISODES,
    TRAIN_EPISODES,
    VAL_EPISODES,
    episode_split,
    filter_episode_ids,
    split_ranges,
)
from dqn_features import TRANSITIONS_FILE, feasible_node_indices, local_state_features, parse_nodes, row_is_valid, state_features
from dqn_model import DQNAgent
from madqn_model import (
    BEST_MAX_LOSS,
    MADQNAgent,
    NON_CHOSEN_REWARD_DELTA,
)
from madqn_norm import LocalNormStats, compute_local_norm_from_rows, save_norm_stats
from dqn_reward import (
    compute_refs,
    hybrid_reward,
    load_episode_totals,
    normalized_reward,
    save_refs,
    sync_reward_csv_column,
)
from dqn_session import epsilon_for_episode, load_session, save_session
from replay_buffer import MadqnReplayBuffer, PrioritizedMadqnReplayBuffer, ReplayBuffer
from seed_utils import set_global_seed

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOSS_PER_EPISODE_FILE = DATA_DIR / "training_loss_per_episode.csv"


def load_transitions(max_episode: int | None = None) -> list[dict]:
    if not TRANSITIONS_FILE.exists():
        return []
    rows: list[dict] = []
    with TRANSITIONS_FILE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row_is_valid(row) or int(row["action_index"]) < 0:
                continue
            source = str(row.get("source", ""))
            if source.endswith("_failed"):
                continue
            if max_episode is not None and int(row["episode"]) > max_episode:
                continue
            rows.append(row)
    return rows


def build_episode_transitions(
    rows: list[dict],
    lat_ref: float,
    en_ref: float,
    episode_totals: dict[int, tuple[float, float]] | None = None,
    ep_lat_ref: float = 1.0,
    ep_en_ref: float = 1.0,
) -> dict[int, list[tuple]]:
    episodes: dict[int, list[dict]] = {}
    for row in rows:
        ep = int(row["episode"])
        episodes.setdefault(ep, []).append(row)

    episode_data: dict[int, list[tuple]] = {}
    episode_totals = episode_totals or {}

    for ep, ep_rows in sorted(episodes.items()):
        ep_rows.sort(key=lambda r: int(r["step"]))
        ep_reward = None
        if HYBRID_EPISODE_REWARD and ep in episode_totals:
            tot_lat, tot_en = episode_totals[ep]
            ep_reward = normalized_reward(tot_lat, tot_en, ep_lat_ref, ep_en_ref)

        transitions: list[tuple] = []
        for i, row in enumerate(ep_rows):
            state = state_features(row)
            action = int(row["action_index"])
            latency = float(row["step_latency_ms"])
            energy = float(row["step_energy"])
            step_reward = normalized_reward(
                latency, energy, lat_ref, en_ref, str(row.get("device_name", ""))
            )
            reward = hybrid_reward(step_reward, ep_reward, HYBRID_EPISODE_LAMBDA)
            done = int(row.get("done", 0)) == 1 or i == len(ep_rows) - 1
            if i + 1 < len(ep_rows):
                next_state = state_features(ep_rows[i + 1])
            else:
                next_state = None
            transitions.append((state, action, reward, next_state, done))
        if transitions:
            transitions[-1] = (
                transitions[-1][0],
                transitions[-1][1],
                transitions[-1][2],
                transitions[-1][3],
                True,
            )
            episode_data[ep] = transitions
    return episode_data


def _madqn_proxy_reward(
    node: dict,
    lat_ref: float,
    en_ref: float,
    ep_reward: float | None,
) -> float:
    """Reward counterfactual par noeud (uplink + energie du noeud)."""
    lat_proxy = float(node.get("uplink_latency", 0.0) or 0.0)
    en_proxy = float(node.get("energy", 0.0) or 0.0)
    step_proxy = normalized_reward(lat_proxy, en_proxy, lat_ref, en_ref)
    return hybrid_reward(step_proxy, ep_reward, HYBRID_EPISODE_LAMBDA)


def build_madqn_episode_transitions(
    rows: list[dict],
    lat_ref: float,
    en_ref: float,
    episode_totals: dict[int, tuple[float, float]] | None = None,
    ep_lat_ref: float = 1.0,
    ep_en_ref: float = 1.0,
    norm_stats: LocalNormStats | None = None,
) -> dict[int, list[tuple]]:
    """Transitions MADQN : (local_obs, action, reward, next_row|None, done)."""
    episodes: dict[int, list[dict]] = {}
    for row in rows:
        ep = int(row["episode"])
        episodes.setdefault(ep, []).append(row)

    episode_data: dict[int, list[tuple]] = {}
    episode_totals = episode_totals or {}

    for ep, ep_rows in sorted(episodes.items()):
        ep_rows.sort(key=lambda r: int(r["step"]))
        ep_reward = None
        if HYBRID_EPISODE_REWARD and ep in episode_totals:
            tot_lat, tot_en = episode_totals[ep]
            ep_reward = normalized_reward(tot_lat, tot_en, ep_lat_ref, ep_en_ref)

        transitions: list[tuple] = []
        for i, row in enumerate(ep_rows):
            action = int(row["action_index"])
            nodes = parse_nodes(row)
            valid = feasible_node_indices(row, nodes)
            latency = float(row["step_latency_ms"])
            energy = float(row["step_energy"])
            step_reward = normalized_reward(
                latency, energy, lat_ref, en_ref, str(row.get("device_name", ""))
            )
            reward = hybrid_reward(step_reward, ep_reward, HYBRID_EPISODE_LAMBDA)
            done = int(row.get("done", 0)) == 1 or i == len(ep_rows) - 1
            next_row = ep_rows[i + 1] if i + 1 < len(ep_rows) else None
            node_by_idx = {n["index"]: n for n in nodes}
            for node_i in valid:
                local_s = local_state_features(row, node_i, norm_stats)
                if node_i == action:
                    r_i = reward
                else:
                    proxy = _madqn_proxy_reward(
                        node_by_idx[node_i], lat_ref, en_ref, ep_reward
                    )
                    r_i = min(proxy, reward - NON_CHOSEN_REWARD_DELTA)
                transitions.append((local_s, node_i, r_i, next_row, done))
        if transitions:
            ls, a, r, nr, _ = transitions[-1]
            transitions[-1] = (ls, a, r, nr, True)
            episode_data[ep] = transitions
    return episode_data


def _madqn_inference_score(
    agent: MADQNAgent,
    ep_rows: list[dict],
    lat_ref: float,
    en_ref: float,
    sample_stride: int = 1,
) -> float:
    """Score normalise de la politique MADQN sur les etats de l'episode (plus bas = mieux)."""
    from predict_core import feasible_indices, madqn_sort_key

    rows_eval = ep_rows[::sample_stride] if sample_stride > 1 else ep_rows
    if not rows_eval:
        return float("inf")
    total_lat = 0.0
    total_en = 0.0
    for row in rows_eval:
        nodes = parse_nodes(row)
        valid = feasible_indices(row, nodes)
        node_by_idx = {n["index"]: n for n in nodes}
        q_arr = agent.q_values_valid(row, valid)
        scored: list[tuple[int, float]] = []
        for j, i in enumerate(valid):
            uplink = float(node_by_idx[i].get("uplink_latency", 0.0) or 0.0)
            energy = float(node_by_idx[i].get("energy", 0.0) or 0.0)
            score = (
                float(q_arr[j])
                - EVAL_UPLINK_BIAS * (uplink / max(EVAL_UPLINK_REF_MS, 1e-6))
                - EVAL_ENERGY_BIAS * (energy / max(EVAL_ENERGY_REF, 1e-6))
            )
            scored.append((i, score))
        best_score = max(s for _, s in scored)
        margin = Q_TIE_MARGIN * (abs(best_score) + 1.0)
        candidates = [i for i, s in scored if s >= best_score - margin]
        if len(candidates) == 1:
            idx = candidates[0]
        else:
            candidates.sort(key=lambda i: madqn_sort_key(node_by_idx[i]))
            idx = candidates[0]
        total_lat += float(node_by_idx[idx]["uplink_latency"])
        total_en += float(node_by_idx[idx]["energy"])
    lat_n = total_lat / max(lat_ref * len(rows_eval), 1e-6)
    en_n = total_en / max(en_ref * len(rows_eval), 1e-6)
    return REWARD_LATENCY_WEIGHT * lat_n + REWARD_ENERGY_WEIGHT * en_n


def _dqn_inference_score(
    agent: DQNAgent,
    ep_rows: list[dict],
    lat_ref: float,
    en_ref: float,
    sample_stride: int = 1,
) -> float:
    """Score proxy 0.6/0.4 de la politique DQN sur les etats de l'episode."""
    from predict_core import _dqn_action_with_ff_tiebreak

    rows_eval = ep_rows[::sample_stride] if sample_stride > 1 else ep_rows
    if not rows_eval:
        return float("inf")
    total_lat = 0.0
    total_en = 0.0
    for row in rows_eval:
        nodes = parse_nodes(row)
        valid = feasible_node_indices(row, nodes)
        if not valid:
            continue
        node_by_idx = {n["index"]: n for n in nodes}
        state = state_features(row)
        action = _dqn_action_with_ff_tiebreak(agent, state, valid, nodes)
        node = node_by_idx[action]
        total_lat += float(node.get("uplink_latency", 0.0) or 0.0)
        total_en += float(node.get("energy", 0.0) or 0.0)
    lat_n = total_lat / max(lat_ref * len(rows_eval), 1e-6)
    en_n = total_en / max(en_ref * len(rows_eval), 1e-6)
    return REWARD_LATENCY_WEIGHT * lat_n + REWARD_ENERGY_WEIGHT * en_n


def _dqn_dataset_infer_score(
    agent: DQNAgent,
    rows: list[dict],
    episode_data: dict[int, list[tuple]],
    lat_ref: float,
    en_ref: float,
) -> float:
    if not episode_data:
        return float("inf")
    scores: list[float] = []
    for ep in sorted(episode_data):
        ep_rows = sorted(
            [r for r in rows if int(r["episode"]) == ep],
            key=lambda r: int(r["step"]),
        )
        scores.append(_dqn_inference_score(agent, ep_rows, lat_ref, en_ref))
    return float(np.mean(scores))


def _madqn_dataset_infer_score(
    agent: MADQNAgent,
    rows: list[dict],
    episode_data: dict[int, list[tuple]],
    lat_ref: float,
    en_ref: float,
) -> float:
    """Score infer moyen sur tous les episodes (selection best apres raffinement)."""
    if not episode_data:
        return float("inf")
    scores: list[float] = []
    for ep in sorted(episode_data):
        ep_rows = sorted(
            [r for r in rows if int(r["episode"]) == ep],
            key=lambda r: int(r["step"]),
        )
        scores.append(_madqn_inference_score(agent, ep_rows, lat_ref, en_ref))
    return float(np.mean(scores))


def _filter_by_split(episode_data: dict[int, list], split_name: str) -> dict[int, list]:
    return {ep: tr for ep, tr in episode_data.items() if episode_split(ep) == split_name}


def _rows_for_episodes(rows: list[dict], episode_ids: set[int]) -> list[dict]:
    return [r for r in rows if int(r["episode"]) in episode_ids]


def _policy_infer_score(
    agent,
    is_madqn: bool,
    rows: list[dict],
    episode_data: dict[int, list],
    lat_ref: float,
    en_ref: float,
) -> float:
    if not episode_data:
        return float("inf")
    if is_madqn:
        return _madqn_dataset_infer_score(agent, rows, episode_data, lat_ref, en_ref)
    return _dqn_dataset_infer_score(agent, rows, episode_data, lat_ref, en_ref)


def _append_holdout_loss_rows(
    loss_rows: list[dict],
    split_name: str,
    holdout_data: dict[int, list],
    rows: list[dict],
    episode_totals: dict[int, tuple[float, float]],
    lat_ref: float,
    en_ref: float,
    ep_lat_ref: float,
    ep_en_ref: float,
    profile: AlgoProfile,
    is_madqn: bool,
) -> None:
    for ep in sorted(holdout_data):
        if ep in episode_totals:
            mean_latency = float(episode_totals[ep][0])
            mean_energy = float(episode_totals[ep][1])
        else:
            ep_lat = [float(r["step_latency_ms"]) for r in rows if int(r["episode"]) == ep]
            ep_en = [float(r["step_energy"]) for r in rows if int(r["episode"]) == ep]
            mean_latency = float(np.mean(ep_lat)) if ep_lat else 0.0
            mean_energy = float(np.mean(ep_en)) if ep_en else 0.0
        ep_reward = None
        if HYBRID_EPISODE_REWARD and ep in episode_totals:
            tot_lat, tot_en = episode_totals[ep]
            ep_reward = normalized_reward(tot_lat, tot_en, ep_lat_ref, ep_en_ref)
        ep_rewards: list[float] = []
        if is_madqn:
            for row in rows:
                if int(row["episode"]) != ep:
                    continue
                step_reward = normalized_reward(
                    float(row["step_latency_ms"]),
                    float(row["step_energy"]),
                    lat_ref,
                    en_ref,
                    str(row.get("device_name", "")),
                )
                ep_rewards.append(hybrid_reward(step_reward, ep_reward, HYBRID_EPISODE_LAMBDA))
        else:
            ep_rewards = [t[2] for t in holdout_data[ep]]
        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
        loss_rows.append({
            "episode": ep,
            "split": split_name,
            "loss": "0.000000",
            "loss_raw": "0.000000",
            "td_error": "0.000000",
            "max_q": "0.000000",
            "mean_q": "0.000000",
            "epsilon": f"{epsilon_for_episode(ep):.6f}",
            "latency_ms": f"{mean_latency:.4f}",
            "energy": f"{mean_energy:.4f}",
            "reward": f"{mean_reward:.6f}",
            "transitions": len(holdout_data[ep]),
            "n_gradient_steps": 0,
            "algo": profile.key,
        })
        print(f"{split_name} {ep} reward={mean_reward:.4f} (pas de gradient)")


def write_loss_rows(profile: AlgoProfile, rows: list[dict]) -> None:
    if not rows:
        return
    base = [
        "episode", "split", "loss", "loss_raw", "td_error", "max_q", "mean_q",
        "epsilon", "latency_ms", "energy", "reward",
        "transitions", "n_gradient_steps", "algo",
    ]
    optional = ["loss_ema"]
    fieldnames = [c for c in base if c == "episode" or c in rows[0] or any(c in r for r in rows)]
    for key in optional:
        if any(key in r for r in rows) and key not in fieldnames:
            idx = fieldnames.index("loss_raw") + 1 if "loss_raw" in fieldnames else 2
            fieldnames.insert(idx, key)
    for path in (profile.loss_file, LOSS_PER_EPISODE_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def _run_gradient_steps(agent, buffer, gamma, batch_size, steps) -> tuple[float, int, dict[str, float]]:
    losses: list[float] = []
    td_errors: list[float] = []
    max_qs: list[float] = []
    mean_qs: list[float] = []
    executed = 0
    for _ in range(steps):
        if len(buffer) < MIN_REPLAY_BEFORE_TRAIN:
            continue
        if len(buffer) < batch_size:
            batch_data = [
                (np.array(s), a, r, np.array(ns) if ns else None, d)
                for s, a, r, ns, d in list(buffer.buffer)
            ]
        else:
            batch = buffer.sample(batch_size)
            batch_data = [
                (np.array(s), a, r, np.array(ns) if len(ns) > 0 else None, d)
                for s, a, r, ns, d in batch
            ]
        loss, td_err, max_q, mean_q = agent.train_batch(batch_data, gamma)
        losses.append(loss)
        td_errors.append(td_err)
        max_qs.append(max_q)
        mean_qs.append(mean_q)
        executed += 1
    metrics = {
        "loss_raw": float(np.mean(losses)) if losses else 0.0,
        "td_error": float(np.mean(td_errors)) if td_errors else 0.0,
        "max_q": float(np.mean(max_qs)) if max_qs else 0.0,
        "mean_q": float(np.mean(mean_qs)) if mean_qs else 0.0,
    }
    return float(np.mean(losses)) if losses else 0.0, executed, metrics


def _per_beta(episode: int, max_episode: int) -> float:
    if max_episode <= 1:
        return PER_BETA_END
    frac = (episode - 1) / max(max_episode - 1, 1)
    return PER_BETA_START + frac * (PER_BETA_END - PER_BETA_START)


def _run_gradient_steps_madqn(
    agent: MADQNAgent,
    buffer: MadqnReplayBuffer | PrioritizedMadqnReplayBuffer,
    gamma: float,
    batch_size: int,
    steps: int,
    per_beta: float = PER_BETA_START,
) -> tuple[float, int, dict[str, float]]:
    losses: list[float] = []
    losses_raw: list[float] = []
    td_errors: list[float] = []
    max_qs: list[float] = []
    mean_qs: list[float] = []
    executed = 0
    use_per = isinstance(buffer, PrioritizedMadqnReplayBuffer)
    for _ in range(steps):
        if len(buffer) < MIN_REPLAY_BEFORE_TRAIN:
            continue
        if use_per:
            batch, indices, weights = buffer.sample(batch_size, beta=per_beta)
        elif len(buffer) < batch_size:
            batch = list(buffer.buffer)  # type: ignore[union-attr]
            weights = None
            indices = None
        else:
            batch = buffer.sample(batch_size)
            weights = None
            indices = None
        if not batch:
            continue
        batch_data = [
            (np.array(s), a, r, nr, d) for s, a, r, nr, d in batch
        ]
        loss_val, td_err_arr, loss_raw, max_q, mean_q = agent.train_batch(
            batch_data, gamma, is_weights=weights
        )
        losses.append(loss_val)
        losses_raw.append(loss_raw)
        if len(td_err_arr) > 0:
            td_errors.append(float(np.mean(td_err_arr)))
        max_qs.append(max_q)
        mean_qs.append(mean_q)
        if use_per and indices is not None and len(td_err_arr) > 0:
            buffer.update_priorities(indices, td_err_arr)
        executed += 1
    metrics = {
        "loss_raw": float(np.mean(losses_raw)) if losses_raw else 0.0,
        "td_error": float(np.mean(td_errors)) if td_errors else 0.0,
        "max_q": float(np.mean(max_qs)) if max_qs else 0.0,
        "mean_q": float(np.mean(mean_qs)) if mean_qs else 0.0,
    }
    return float(np.mean(losses)) if losses else 0.0, executed, metrics


def train_per_episode(
    profile: AlgoProfile,
    steps_per_episode: int = STEPS_PER_EPISODE,
    gamma: float = GAMMA,
    batch_size: int = BATCH_SIZE,
    fresh: bool = False,
    seed: int | None = None,
) -> None:
    tag = f"train.py [{profile.key}]"
    if seed is not None:
        set_global_seed(seed)
        tag = f"{tag} seed={seed}"
    is_madqn = profile.key in ("madqn", "madqn_no_per")
    use_per = profile.key == "madqn"
    effective_steps = MADQN_STEPS_PER_EPISODE if is_madqn else steps_per_episode
    rows = load_transitions(max_episode=TARGET_EPISODES)
    if not rows:
        print(f"{tag}: {TRANSITIONS_FILE} vide — lancez RunDqnMultiEpisode d'abord")
        return
    ranges = split_ranges()
    all_eps = sorted({int(r["episode"]) for r in rows})
    train_ids = set(filter_episode_ids(all_eps, "train"))
    val_ids = set(filter_episode_ids(all_eps, "val"))
    test_ids = set(filter_episode_ids(all_eps, "test"))
    train_rows = _rows_for_episodes(rows, train_ids)
    print(
        f"{tag}: {TARGET_EPISODES} ep. — "
        f"train {ranges['train'][0]}-{ranges['train'][1]} ({TRAIN_EPISODES}) / "
        f"val {ranges['val'][0]}-{ranges['val'][1]} ({VAL_EPISODES}) / "
        f"test {ranges['test'][0]}-{ranges['test'][1]} ({TEST_EPISODES})"
    )
    print(
        f"{tag}: disponible train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} "
        f"(ignore eval RunDqnCHM > {TARGET_EPISODES})"
    )
    if not train_ids:
        print(f"{tag}: aucun episode train (1-{ranges['train'][1]})")
        return
    if len(val_ids) < VAL_EPISODES or len(test_ids) < TEST_EPISODES:
        print(
            f"{tag}: split incomplet — collectez {TARGET_EPISODES} episodes "
            f"(val {VAL_EPISODES}, test {TEST_EPISODES})"
        )

    latencies = [float(r["step_latency_ms"]) for r in train_rows]
    energies = [float(r["step_energy"]) for r in train_rows]
    lat_ref, en_ref = compute_refs(latencies, energies)
    save_refs(lat_ref, en_ref)
    print(
        f"{tag}: refs step P{REF_PERCENTILE} (train only) -> "
        f"latency_ref={lat_ref:.4f} energy_ref={en_ref:.4f}"
    )

    n_sync = sync_reward_csv_column(
        max_episode=TARGET_EPISODES, ref_episode_ids=train_ids
    )
    if n_sync:
        print(f"{tag}: reward.csv synchronise ({n_sync} ep.) — formule {REWARD_LATENCY_WEIGHT}/{REWARD_ENERGY_WEIGHT} normalisee")

    episode_totals = load_episode_totals(max_episode=TARGET_EPISODES)
    ep_lat_ref, ep_en_ref = 1.0, 1.0
    if episode_totals:
        train_totals = {ep: v for ep, v in episode_totals.items() if ep in train_ids}
        ref_totals = train_totals or episode_totals
        ep_lats = [v[0] for v in ref_totals.values()]
        ep_ens = [v[1] for v in ref_totals.values()]
        ep_lat_ref, ep_en_ref = compute_refs(ep_lats, ep_ens)
        if HYBRID_EPISODE_REWARD:
            print(
                f"{tag}: hybride ON lambda={HYBRID_EPISODE_LAMBDA} "
                f"| refs train={len(ref_totals)} / total={len(episode_totals)} reward.csv "
                f"| ep_refs lat={ep_lat_ref:.2f} en={ep_en_ref:.2f}"
            )
        else:
            print(
                f"{tag}: hybride OFF — reward step seul "
                f"| {len(episode_totals)} episodes reward.csv (totaux ignores)"
            )
    elif HYBRID_EPISODE_REWARD:
        print(f"{tag}: hybride active mais reward.csv vide/absent — reward step seul")

    madqn_norm: LocalNormStats | None = None
    if is_madqn:
        madqn_norm = compute_local_norm_from_rows(train_rows)
        save_norm_stats(madqn_norm)
        print(
            f"{tag}: norm MADQN (train only) scales={madqn_norm.scales.round(2).tolist()} | "
            f"hybride={HYBRID_EPISODE_REWARD} lambda={HYBRID_EPISODE_LAMBDA}"
        )

    episode_data = (
        build_madqn_episode_transitions(
            rows, lat_ref, en_ref, episode_totals, ep_lat_ref, ep_en_ref, madqn_norm
        )
        if is_madqn
        else build_episode_transitions(
            rows, lat_ref, en_ref, episode_totals, ep_lat_ref, ep_en_ref
        )
    )
    if not episode_data:
        print(f"{tag}: aucune transition valide")
        return

    train_data = _filter_by_split(episode_data, "train")
    val_data = _filter_by_split(episode_data, "val")
    test_data = _filter_by_split(episode_data, "test")
    if not train_data:
        print(f"{tag}: aucune transition train valide")
        return
    select_data = val_data or train_data

    if fresh:
        removed = clear_profile_checkpoints(profile)
        if removed:
            names = ", ".join(p.name for p in removed)
            print(f"{tag}: fresh — checkpoints supprimes ({names})")

    if is_madqn:
        agent = None if fresh else MADQNAgent.load(profile.model_file)
        if agent is None:
            if profile.model_file.exists():
                print(f"{tag}: nouveau modele MADQN (checkpoint absent ou incompatible)")
            agent = MADQNAgent(learning_rate=LEARNING_RATE, norm_stats=madqn_norm)
        else:
            agent.set_norm_stats(madqn_norm)
        agent.set_double_dqn(MADQN_USE_DOUBLE_DQN)
        if use_per:
            buffer = PrioritizedMadqnReplayBuffer(
                REPLAY_BUFFER_SIZE, alpha=PER_ALPHA, epsilon=PER_EPSILON
            )
        else:
            buffer = MadqnReplayBuffer(REPLAY_BUFFER_SIZE)
    else:
        sample_state = train_data[sorted(train_data)[0]][0][0]
        input_dim = sample_state.shape[0]
        output_dim = int(rows[0]["action_space_size"])

        agent = None if fresh else DQNAgent.load(profile.model_file)
        if agent is None or agent.input_dim != input_dim or agent.output_dim != output_dim:
            if agent is not None:
                print(f"{tag}: nouveau modele ({agent.input_dim}->{input_dim})")
            elif profile.model_file.exists():
                print(f"{tag}: nouveau modele (checkpoint absent ou incompatible)")
            agent = DQNAgent(input_dim, output_dim, LEARNING_RATE)
        agent.set_double_dqn(profile.double_dqn)
        buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
    print(
        f"{tag}: {profile.label} | lr={LEARNING_RATE} batch={BATCH_SIZE} "
        f"steps={effective_steps} gamma={gamma} "
        f"reward={REWARD_LATENCY_WEIGHT}/{REWARD_ENERGY_WEIGHT} | double_dqn={profile.double_dqn} "
        f"refine={REFINE_PASSES}x{REFINE_STEPS}",
        end="",
    )
    if is_madqn:
        print(
            f" | PER={use_per} alpha={PER_ALPHA} double_dqn={MADQN_USE_DOUBLE_DQN}"
        )
    else:
        print()
    loss_rows: list[dict] = []
    best_reward = -float("inf")
    best_episode = -1
    best_loss = float("inf")
    best_latency = float("inf")
    best_energy = float("inf")
    best_score = float("inf")

    total_transitions = sum(len(v) for v in train_data.values())
    print(
        f"{tag}: train={len(train_data)} val={len(val_data)} test={len(test_data)} | "
        f"{total_transitions} transitions train, device={agent.device}"
    )
    train_horizon = max(train_data)

    for ep in sorted(train_data):
        ep_lat = []
        ep_en = []
        for row in rows:
            if int(row["episode"]) == ep:
                ep_lat.append(float(row["step_latency_ms"]))
                ep_en.append(float(row["step_energy"]))

        if ep in episode_totals:
            mean_latency = float(episode_totals[ep][0])
            mean_energy = float(episode_totals[ep][1])
            latency_label = "total"
        else:
            mean_latency = float(np.mean(ep_lat)) if ep_lat else float("inf")
            mean_energy = float(np.mean(ep_en)) if ep_en else 0.0
            latency_label = "step_avg"

        lat_n = mean_latency / max(ep_lat_ref, 1e-6) if ep in episode_totals else (
            mean_latency / max(lat_ref, 1e-6)
        )
        en_n = mean_energy / max(ep_en_ref, 1e-6) if ep in episode_totals else (
            mean_energy / max(en_ref, 1e-6)
        )
        score = REWARD_LATENCY_WEIGHT * lat_n + REWARD_ENERGY_WEIGHT * en_n

        ep_reward = None
        if HYBRID_EPISODE_REWARD and ep in episode_totals:
            tot_lat, tot_en = episode_totals[ep]
            ep_reward = normalized_reward(tot_lat, tot_en, ep_lat_ref, ep_en_ref)

        ep_rewards = []
        if is_madqn:
            for local_s, action, reward, next_row, done in episode_data[ep]:
                buffer.push(local_s.tolist(), action, reward, next_row, done)
            for row in rows:
                if int(row["episode"]) != ep:
                    continue
                latency = float(row["step_latency_ms"])
                energy = float(row["step_energy"])
                step_reward = normalized_reward(
                    latency, energy, lat_ref, en_ref, str(row.get("device_name", ""))
                )
                ep_rewards.append(hybrid_reward(step_reward, ep_reward, HYBRID_EPISODE_LAMBDA))
            avg_loss, n_steps, train_metrics = _run_gradient_steps_madqn(
                agent,
                buffer,
                gamma,
                BATCH_SIZE,
                effective_steps,
                per_beta=_per_beta(ep, train_horizon),
            )
        else:
            for state, action, reward, next_state, done in episode_data[ep]:
                ep_rewards.append(reward)
                buffer.push(
                    state.tolist(),
                    action,
                    reward,
                    next_state.tolist() if next_state is not None else [],
                    done,
                )
            avg_loss, n_steps, train_metrics = _run_gradient_steps(
                agent, buffer, gamma, batch_size, effective_steps
            )
        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else -float("inf")

        save_best = n_steps > 0 and score < best_score

        if save_best:
            best_score = score
            best_latency = mean_latency
            best_energy = mean_energy
            best_reward = mean_reward
            best_episode = ep
            agent.save(profile.best_model_file)
            if is_madqn:
                print(
                    f"  -> meilleur {profile.key} ep={ep} "
                    f"latency_{latency_label}={mean_latency:.4f} "
                    f"reward={mean_reward:.4f} loss={avg_loss:.6f} -> {profile.best_model_file.name}"
                )
            else:
                print(
                    f"  -> meilleur {profile.key} ep={ep} "
                    f"latency_{latency_label}={mean_latency:.4f} -> {profile.best_model_file.name}"
                )

        if avg_loss > 0 and avg_loss < best_loss:
            best_loss = avg_loss

        loss_rows.append({
            "episode": ep,
            "split": "train",
            "loss": f"{avg_loss:.6f}",
            "loss_raw": f"{train_metrics['loss_raw']:.6f}",
            "td_error": f"{train_metrics['td_error']:.6f}",
            "max_q": f"{train_metrics['max_q']:.6f}",
            "mean_q": f"{train_metrics['mean_q']:.6f}",
            "epsilon": f"{epsilon_for_episode(ep):.6f}",
            "latency_ms": f"{mean_latency if mean_latency < float('inf') else 0.0:.4f}",
            "energy": f"{mean_energy:.4f}",
            "reward": f"{mean_reward:.6f}",
            "transitions": len(train_data[ep]),
            "n_gradient_steps": n_steps,
            "algo": profile.key,
        })
        print(
            f"train {ep}/{train_horizon} loss={avg_loss:.6f} "
            f"reward={mean_reward:.4f} buffer={len(buffer)}"
        )

    _append_holdout_loss_rows(
        loss_rows, "val", val_data, rows, episode_totals,
        lat_ref, en_ref, ep_lat_ref, ep_en_ref, profile, is_madqn,
    )
    _append_holdout_loss_rows(
        loss_rows, "test", test_data, rows, episode_totals,
        lat_ref, en_ref, ep_lat_ref, ep_en_ref, profile, is_madqn,
    )

    select_label = "val" if val_data else "train"
    val_last = _policy_infer_score(agent, is_madqn, rows, select_data, lat_ref, en_ref)
    refine_best = val_last
    if val_data:
        print(f"{tag}: infer {select_label} (last)={val_last:.4f}")
        if profile.best_model_file.exists():
            ckpt = MADQNAgent.load(profile.best_model_file) if is_madqn else DQNAgent.load(profile.best_model_file)
            if ckpt is not None:
                if is_madqn:
                    ckpt.set_norm_stats(madqn_norm)
                    ckpt.set_double_dqn(MADQN_USE_DOUBLE_DQN)
                else:
                    ckpt.set_double_dqn(profile.double_dqn)
                val_ckpt = _policy_infer_score(ckpt, is_madqn, rows, select_data, lat_ref, en_ref)
                print(f"{tag}: infer {select_label} (best train)={val_ckpt:.4f}")
                if val_ckpt < val_last:
                    agent = ckpt
                    refine_best = val_ckpt
                    best_score = val_ckpt
                else:
                    agent.save(profile.best_model_file)
                    best_score = val_last
            else:
                agent.save(profile.best_model_file)
                best_score = val_last
        else:
            agent.save(profile.best_model_file)
            best_score = val_last
    else:
        print(f"{tag}: pas de val — selection sur train")

    if REFINE_PASSES > 0:
        lr_start = LEARNING_RATE * REFINE_LR_FRAC
        lr_end = lr_start * 0.2
        print(
            f"{tag}: raffinement sur {select_label} — {REFINE_PASSES} passes x {REFINE_STEPS} steps "
            f"(lr {lr_start:.2e}->{lr_end:.2e})"
        )
        for p in range(REFINE_PASSES):
            t = p / max(REFINE_PASSES - 1, 1)
            lr = lr_start + (lr_end - lr_start) * t
            for group in agent.optimizer.param_groups:
                group["lr"] = lr
            if is_madqn:
                avg_loss, n_steps, _train_metrics = _run_gradient_steps_madqn(
                    agent,
                    buffer,
                    gamma,
                    batch_size,
                    REFINE_STEPS,
                    per_beta=PER_BETA_END,
                )
                policy_score = _policy_infer_score(
                    agent, True, rows, select_data, lat_ref, en_ref
                )
                loss_ok = avg_loss <= BEST_MAX_LOSS
            else:
                avg_loss, n_steps, _train_metrics = _run_gradient_steps(
                    agent, buffer, gamma, batch_size, REFINE_STEPS
                )
                policy_score = _policy_infer_score(
                    agent, False, rows, select_data, lat_ref, en_ref
                )
                loss_ok = avg_loss > 0
            if n_steps > 0 and policy_score < refine_best and loss_ok:
                refine_best = policy_score
                best_score = policy_score
                best_episode = train_horizon + p + 1
                agent.save(profile.best_model_file)
                print(
                    f"  refine {p + 1}/{REFINE_PASSES} {select_label}={policy_score:.4f} "
                    f"-> {profile.best_model_file.name}"
                )
            else:
                print(
                    f"  refine {p + 1}/{REFINE_PASSES} loss={avg_loss:.4f} "
                    f"{select_label}={policy_score:.4f}"
                )

    write_loss_rows(profile, loss_rows)
    agent.save(profile.last_model_file)

    if is_madqn:
        if profile.best_model_file.exists():
            best_agent = MADQNAgent.load(profile.best_model_file)
            if best_agent is not None:
                best_agent.save(profile.model_file)
            else:
                agent.save(profile.model_file)
        else:
            agent.save(profile.model_file)
        print(
            f"{tag}: MADQN deploy ep best={best_episode} reward={best_reward:.4f} "
            f"-> {profile.model_file.name}"
        )
    elif profile.best_model_file.exists():
        best_agent = DQNAgent.load(profile.best_model_file)
        if best_agent is not None:
            best_agent.set_double_dqn(profile.double_dqn)
            best_agent.save(profile.model_file)
        print(
            f"{tag}: meilleur ep={best_episode} -> {profile.model_file.name}"
        )
    else:
        agent.save(profile.model_file)
        print(f"{tag}: modele final -> {profile.model_file.name}")

    deployed = None
    if is_madqn:
        deployed = MADQNAgent.load(profile.model_file)
        if deployed is not None:
            deployed.set_norm_stats(madqn_norm)
            deployed.set_double_dqn(MADQN_USE_DOUBLE_DQN)
    else:
        deployed = DQNAgent.load(profile.model_file)
        if deployed is not None:
            deployed.set_double_dqn(profile.double_dqn)
    eval_agent = deployed if deployed is not None else agent
    val_infer = _policy_infer_score(eval_agent, is_madqn, rows, val_data, lat_ref, en_ref)
    test_infer = _policy_infer_score(eval_agent, is_madqn, rows, test_data, lat_ref, en_ref)
    if val_data:
        print(f"{tag}: VAL infer={val_infer:.4f} ({len(val_data)} ep.)")
    if test_data:
        print(f"{tag}: TEST infer={test_infer:.4f} ({len(test_data)} ep., held-out)")
    else:
        print(f"{tag}: TEST absent — collectez les episodes {ranges['test'][0]}-{ranges['test'][1]}")

    session = load_session()
    session["episodes_simulated"] = len(episode_data)
    session["train_runs_done"] = int(session.get("train_runs_done", 0)) + 1
    session["train_episodes_done"] = int(session.get("train_episodes_done", 0)) + len(train_data)
    session[f"best_episode_{profile.key}"] = best_episode
    session[f"best_score_{profile.key}"] = best_score
    session[f"val_score_{profile.key}"] = val_infer if val_data else None
    session[f"test_score_{profile.key}"] = test_infer if test_data else None
    session["split"] = {
        "total": TARGET_EPISODES,
        "train": TRAIN_EPISODES,
        "val": VAL_EPISODES,
        "test": TEST_EPISODES,
        "train_range": list(ranges["train"]),
        "val_range": list(ranges["val"]),
        "test_range": list(ranges["test"]),
        "available": {
            "train": len(train_data),
            "val": len(val_data),
            "test": len(test_data),
        },
    }
    session[f"model_{profile.key}"] = profile.model_file.name
    session["predict_model"] = profile.model_file.name
    if seed is not None:
        session["train_seed"] = seed
    session["double_dqn"] = profile.double_dqn
    session["epsilon"] = 0.0
    session["epsilon_decay"] = False
    save_session(session)

    print(f"{tag}: loss -> {profile.loss_file}")
    print(f"{tag}: epsilon=0 (pret pour eval avec ce modele)")


def run_train(
    algo: str | None = None,
    steps_per_episode: int = STEPS_PER_EPISODE,
    gamma: float = GAMMA,
    batch_size: int = BATCH_SIZE,
    fresh: bool = False,
    seed: int | None = None,
) -> None:
    if algo is None:
        algo = "ddqn" if DOUBLE_DQN else "dqn"
    profile = profile_with_seed(resolve_algo(algo), seed)
    train_per_episode(profile, steps_per_episode, gamma, batch_size, fresh=fresh, seed=seed)
    if seed is not None and profile.model_file.exists():
        deploy = deploy_model_path(profile)
        deploy.write_bytes(profile.model_file.read_bytes())
        print(f"deploy seed {seed} -> {deploy.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrainement DQN / Double-DQN separes")
    parser.add_argument(
        "--algo",
        choices=[
            "dqn", "ddqn", "madqn", "madqn_no_per",
            "classic", "double-dqn", "multi-agent-dqn", "madqn-no-per",
        ],
        default=None,
        help="dqn = classique, ddqn = Double-DQN (sinon lit DOUBLE_DQN dans dqn_config.py)",
    )
    parser.add_argument("--steps-per-episode", type=int, default=STEPS_PER_EPISODE)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    run_train(args.algo, args.steps_per_episode, args.gamma, args.batch_size)


if __name__ == "__main__":
    main()
