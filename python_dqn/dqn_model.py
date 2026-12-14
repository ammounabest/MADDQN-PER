"""Deep Q-Network / Double DQN PyTorch avec reseau cible et soft update."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from dqn_config import GRAD_CLIP, HIDDEN_LAYERS, LEARNING_RATE, TAU

MODEL_FILE = Path(__file__).resolve().parent / "dqn_model.pth"  # legacy


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_layers: Iterable[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DQNAgent:
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        learning_rate: float = LEARNING_RATE,
        hidden_layers: list[int] | None = None,
        tau: float = TAU,
        grad_clip: float = GRAD_CLIP,
        device: torch.device | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_layers = list(hidden_layers or HIDDEN_LAYERS)
        self.tau = tau
        self.grad_clip = grad_clip
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = QNetwork(input_dim, output_dim, self.hidden_layers).to(self.device)
        self.target_net = QNetwork(input_dim, output_dim, self.hidden_layers).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.use_double_dqn = False

    def set_double_dqn(self, enabled: bool) -> None:
        self.use_double_dqn = enabled

    def q_values(self, state: np.ndarray) -> np.ndarray:
        self.policy_net.eval()
        with torch.no_grad():
            tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy_net(tensor).cpu().numpy().squeeze(0)

    def predict(self, state: np.ndarray) -> int:
        return int(np.argmax(self.q_values(state)))

    def predict_masked(self, state: np.ndarray, valid_indices: list[int]) -> int:
        if not valid_indices:
            return self.predict(state)
        q = self.q_values(state)
        best_idx = valid_indices[0]
        best_q = float("-inf")
        for i in valid_indices:
            if 0 <= i < len(q) and float(q[i]) > best_q:
                best_q = float(q[i])
                best_idx = i
        return int(best_idx)

    def train_batch(self, batch: list[tuple], gamma: float) -> tuple[float, float, float, float]:
        """Retourne (loss, td_error_moyen, max_q, mean_q)."""
        if not batch:
            return 0.0, 0.0, 0.0, 0.0

        states, actions, rewards, next_states, dones = [], [], [], [], []
        for state, action, reward, next_state, done in batch:
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            dones.append(done)
            if done or next_state is None:
                next_states.append(np.zeros(self.input_dim, dtype=np.float32))
            else:
                next_states.append(next_state.astype(np.float32))

        state_t = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        action_t = torch.tensor(actions, dtype=torch.long, device=self.device)
        reward_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_state_t = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        done_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        self.policy_net.train()
        current_q = self.policy_net(state_t).gather(1, action_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN : argmax via policy, evaluation via target.
                next_actions = self.policy_net(next_state_t).argmax(1)
                next_q = self.target_net(next_state_t).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            else:
                # DQN classique : max sur le reseau cible.
                next_q = self.target_net(next_state_t).max(1)[0]
            target_q = reward_t + gamma * next_q * (1.0 - done_t)

        loss = nn.functional.smooth_l1_loss(current_q, target_q)
        td_error = float((current_q.detach() - target_q).abs().mean().item())
        max_q = float(current_q.detach().max().item())
        mean_q = float(current_q.detach().mean().item())

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip)
        self.optimizer.step()
        self.soft_update()

        return float(loss.item()), td_error, max_q, mean_q

    def soft_update(self) -> None:
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

    def save(self, path: Path | None = None) -> None:
        path = path or MODEL_FILE
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "input_dim": self.input_dim,
                "output_dim": self.output_dim,
                "hidden_layers": self.hidden_layers,
                "use_double_dqn": self.use_double_dqn,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | None = None) -> "DQNAgent | None":
        path = path or MODEL_FILE
        if not path.exists():
            return None

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(
            int(checkpoint["input_dim"]),
            int(checkpoint["output_dim"]),
            hidden_layers=list(checkpoint.get("hidden_layers", HIDDEN_LAYERS)),
        )
        if "use_double_dqn" in checkpoint:
            agent.use_double_dqn = bool(checkpoint["use_double_dqn"])
        agent.policy_net.load_state_dict(checkpoint["policy_net"])
        agent.target_net.load_state_dict(checkpoint["target_net"])
        agent.policy_net.to(agent.device)
        agent.target_net.to(agent.device)
        agent.target_net.eval()
        return agent
