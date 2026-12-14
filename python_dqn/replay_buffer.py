"""Experience replay buffer for DQN / MADQN training."""
from __future__ import annotations

from collections import deque
import random

import numpy as np

Transition = tuple[list[float], int, float, list[float], bool]
MadqnTransition = tuple[list[float], int, float, dict | None, bool]


class ReplayBuffer:
    def __init__(self, capacity: int = 15000) -> None:
        self.buffer: deque[Transition] = deque(maxlen=capacity)

    def push(self, state: list[float], action: int, reward: float, next_state: list[float], done: bool) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        return len(self.buffer)


class MadqnReplayBuffer:
    """Replay uniforme pour MADQN : next_state = ligne CSV suivante (dict) ou None."""

    def __init__(self, capacity: int = 15000) -> None:
        self.buffer: deque[MadqnTransition] = deque(maxlen=capacity)

    def push(
        self,
        local_state: list[float],
        action: int,
        reward: float,
        next_row: dict | None,
        done: bool,
    ) -> None:
        self.buffer.append((local_state, action, reward, next_row, done))

    def sample(self, batch_size: int) -> list[MadqnTransition]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedMadqnReplayBuffer:
    """
    PER pour MADQN (Schaul et al.) : echantillonnage proportionnel aux priorites |TD|^alpha.
    Retourne (batch, indices, is_weights) pour correction biais importance sampling.
    """

    def __init__(
        self,
        capacity: int = 15000,
        alpha: float = 0.6,
        epsilon: float = 1e-6,
    ) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.epsilon = epsilon
        self.buffer: list[MadqnTransition | None] = [None] * capacity
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.pos = 0
        self.size = 0

    def push(
        self,
        local_state: list[float],
        action: int,
        reward: float,
        next_row: dict | None,
        done: bool,
    ) -> None:
        max_prio = float(self.priorities[: self.size].max()) if self.size > 0 else 1.0
        self.buffer[self.pos] = (local_state, action, reward, next_row, done)
        self.priorities[self.pos] = max(max_prio, self.epsilon)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        beta: float = 0.4,
    ) -> tuple[list[MadqnTransition], list[int], np.ndarray]:
        n = min(batch_size, self.size)
        if n <= 0:
            return [], [], np.array([], dtype=np.float32)

        prios = self.priorities[: self.size].astype(np.float64)
        prios = np.power(prios + self.epsilon, self.alpha)
        probs = prios / prios.sum()

        replace = self.size < batch_size
        indices = np.random.choice(self.size, n, replace=replace, p=probs)
        batch = [self.buffer[i] for i in indices]  # type: ignore[misc]

        weights = (self.size * probs[indices]) ** (-beta)
        weights /= weights.max() + 1e-8
        return batch, indices.tolist(), weights.astype(np.float32)

    def update_priorities(self, indices: list[int], td_errors: np.ndarray) -> None:
        for idx, err in zip(indices, td_errors):
            if 0 <= idx < self.size:
                self.priorities[idx] = float(abs(err)) + self.epsilon

    def __len__(self) -> int:
        return self.size
