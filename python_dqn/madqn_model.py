"""Multi-Agent DQN (IQL) + PER : Q partage par obs locale noeud."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dqn_config import (
    GRAD_CLIP,
    HIDDEN_LAYERS,
    LEARNING_RATE,
    MADQN_NON_CHOSEN_REWARD_DELTA,
    MADQN_USE_DOUBLE_DQN,
    TAU,
)
from dqn_features import feasible_node_indices, local_state_features, parse_nodes
from dqn_model import QNetwork
from madqn_norm import LocalNormStats, load_norm_stats

MODEL_FILE = Path(__file__).resolve().parent / "dqn_model_madqn.pth"

# Stabilite IQL (interne MADQN, pas dans dqn_config)
_Q_CLIP_MIN = -5.0
_Q_CLIP_MAX = 2.5
_MAX_TRAIN_LOSS = 5000.0
BEST_MAX_LOSS = 999.0

NON_CHOSEN_REWARD_DELTA = MADQN_NON_CHOSEN_REWARD_DELTA


def _clip_q_scalar(q: float) -> float:
    return float(max(_Q_CLIP_MIN, min(_Q_CLIP_MAX, q)))


def _init_q_output_small(net: QNetwork) -> None:
    last = net.net[-1]
    if isinstance(last, nn.Linear):
        nn.init.uniform_(last.weight, -1e-3, 1e-3)
        nn.init.constant_(last.bias, 0.0)


class MADQNAgent:
    """
    Reseau Q unique : Q(local_obs) -> scalaire.
    Action jointe = argmax_i Q(local_obs_i) (comme vote multi-agent).
    """

    def __init__(
        self,
        learning_rate: float = LEARNING_RATE,
        hidden_layers: list[int] | None = None,
        tau: float = TAU,
        grad_clip: float = GRAD_CLIP,
        device: torch.device | None = None,
        norm_stats: LocalNormStats | None = None,
    ) -> None:
        self.local_dim = 9
        self.hidden_layers = list(hidden_layers or HIDDEN_LAYERS)
        self.tau = tau
        self.grad_clip = grad_clip
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_double_dqn = MADQN_USE_DOUBLE_DQN
        self.norm_stats = norm_stats or load_norm_stats()

        self.policy_net = QNetwork(self.local_dim, 1, self.hidden_layers).to(self.device)
        self.target_net = QNetwork(self.local_dim, 1, self.hidden_layers).to(self.device)
        _init_q_output_small(self.policy_net)
        _init_q_output_small(self.target_net)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=learning_rate,
            weight_decay=1e-5,
        )

    def set_norm_stats(self, stats: LocalNormStats) -> None:
        self.norm_stats = stats

    def set_double_dqn(self, enabled: bool) -> None:
        self.use_double_dqn = enabled

    def _local_obs(self, row: dict, node_index: int) -> np.ndarray:
        return local_state_features(row, node_index, self.norm_stats)

    def q_scalar(self, local_obs: np.ndarray, clip_for_bootstrap: bool = False) -> float:
        self.policy_net.eval()
        with torch.no_grad():
            t = torch.tensor(local_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = float(self.policy_net(t).squeeze().item())
            if clip_for_bootstrap:
                return _clip_q_scalar(q)
            return q

    def q_values_valid(self, row: dict, valid: list[int] | None = None) -> np.ndarray:
        """Q(local_obs_i) pour les noeuds faisables (aligne train bootstrap et eval)."""
        if valid is None:
            valid = feasible_node_indices(row, parse_nodes(row))
        if not valid:
            n = int(row["action_space_size"])
            valid = list(range(n))
        return np.array(
            [self.q_scalar(self._local_obs(row, i)) for i in valid],
            dtype=np.float32,
        )

    def q_values_row(self, row: dict) -> np.ndarray:
        n = int(row["action_space_size"])
        out = np.full(n, -np.inf, dtype=np.float32)
        valid = feasible_node_indices(row, parse_nodes(row))
        for i, q in zip(valid, self.q_values_valid(row, valid)):
            out[i] = q
        return out

    def _max_next_q(self, next_row: dict | None, done: bool) -> float:
        if done or next_row is None:
            return 0.0
        valid = feasible_node_indices(next_row, parse_nodes(next_row))
        if not valid:
            return 0.0
        locals_t = torch.tensor(
            np.stack([self._local_obs(next_row, j) for j in valid]),
            dtype=torch.float32,
            device=self.device,
        )
        self.policy_net.eval()
        self.target_net.eval()
        with torch.no_grad():
            q_pol = self.policy_net(locals_t).squeeze(-1)
            q_pol = torch.clamp(q_pol, _Q_CLIP_MIN, _Q_CLIP_MAX)
            if self.use_double_dqn:
                best_j = int(torch.argmax(q_pol).item())
                q = float(self.target_net(locals_t[best_j : best_j + 1]).squeeze().item())
            else:
                q_tgt = self.target_net(locals_t).squeeze(-1)
                q = float(torch.max(torch.clamp(q_tgt, _Q_CLIP_MIN, _Q_CLIP_MAX)).item())
            return _clip_q_scalar(q)

    def train_batch(
        self,
        batch: list[tuple],
        gamma: float,
        is_weights: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, float, float, float]:
        """Retourne (loss_ponderee, td_errors, loss_brute, max_q, mean_q)."""
        if not batch:
            return 0.0, np.array([], dtype=np.float32), 0.0, 0.0, 0.0

        locals_s, rewards, next_rows, dones = [], [], [], []
        for local_s, _action, reward, next_row, done in batch:
            locals_s.append(local_s)
            rewards.append(reward)
            next_rows.append(next_row)
            dones.append(done)

        state_t = torch.tensor(np.array(locals_s), dtype=torch.float32, device=self.device)
        reward_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        done_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        self.policy_net.train()
        current_q = self.policy_net(state_t).squeeze(-1)

        with torch.no_grad():
            next_q_list = [self._max_next_q(nr, bool(d)) for nr, d in zip(next_rows, dones)]
            next_q = torch.tensor(next_q_list, dtype=torch.float32, device=self.device)
            target_q = reward_t + gamma * next_q * (1.0 - done_t)
            target_q = torch.clamp(target_q, _Q_CLIP_MIN, _Q_CLIP_MAX)

        td_errors = (current_q.detach() - target_q).abs().cpu().numpy()
        element_loss = nn.functional.smooth_l1_loss(current_q, target_q, reduction="none")
        loss_raw = float(element_loss.mean().item())
        max_q = float(current_q.detach().max().item())
        mean_q = float(current_q.detach().mean().item())
        if is_weights is not None and len(is_weights) == len(batch):
            w_t = torch.tensor(is_weights, dtype=torch.float32, device=self.device)
            loss = (element_loss * w_t).mean()
        else:
            loss = element_loss.mean()
        loss_val = float(loss.item())
        if loss_val > _MAX_TRAIN_LOSS or not np.isfinite(loss_val):
            return loss_val, td_errors, loss_raw, max_q, mean_q

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip)
        self.optimizer.step()
        self.soft_update()
        return loss_val, td_errors, loss_raw, max_q, mean_q

    def soft_update(self) -> None:
        for tp, pp in zip(self.target_net.parameters(), self.policy_net.parameters()):
            tp.data.copy_(self.tau * pp.data + (1.0 - self.tau) * tp.data)

    def save(self, path: Path | None = None) -> None:
        path = path or MODEL_FILE
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "local_dim": self.local_dim,
                "hidden_layers": self.hidden_layers,
                "use_double_dqn": self.use_double_dqn,
                "use_per": True,
                "agent_type": "madqn",
                "norm_stats": self.norm_stats.to_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | None = None) -> "MADQNAgent | None":
        path = path or MODEL_FILE
        if not path.exists():
            return None
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("agent_type") != "madqn":
            return None
        norm = LocalNormStats.from_dict(checkpoint["norm_stats"]) if checkpoint.get("norm_stats") else load_norm_stats()
        agent = cls(
            hidden_layers=list(checkpoint.get("hidden_layers", HIDDEN_LAYERS)),
            norm_stats=norm,
        )
        agent.use_double_dqn = bool(checkpoint.get("use_double_dqn", MADQN_USE_DOUBLE_DQN))
        agent.policy_net.load_state_dict(checkpoint["policy_net"])
        agent.target_net.load_state_dict(checkpoint["target_net"])
        agent.policy_net.to(agent.device)
        agent.target_net.to(agent.device)
        agent.target_net.eval()
        return agent
