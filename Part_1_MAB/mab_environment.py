"""CardFraud: a stationary stochastic multi-armed bandit environment.

Each valid arm is an (amount-cluster, merchant-category) segment. Pulling an arm
means "investigate one transaction from that segment": the environment samples
one transaction uniformly WITH replacement from the arm and returns its fraud
label as the reward. Sampling with replacement keeps every arm's reward
distribution fixed (Bernoulli(mu_k)), i.e. the bandit is stationary.

As the assignment specifies, the environment also maintains the per-arm pull
counts N(k) and sample-average estimates Q(k), updated incrementally:

    Q(k) <- Q(k) + (R - Q(k)) / N(k),   N(k) includes the current pull.

Learning policies only ever see read-only views of Q, N and the round number;
the true mu_k values are kept for the evaluation code (regret, optimal-arm %).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


class CardFraud:
    """Credit-card fraud investigation bandit."""

    def __init__(self, arm_labels: Mapping[int, np.ndarray], rng: np.random.Generator):
        if not arm_labels:
            raise ValueError("CardFraud needs at least one non-empty arm")
        if any(len(labels) == 0 for labels in arm_labels.values()):
            raise ValueError("Empty arms must be removed before building the environment")
        self.valid_arms = np.array(sorted(arm_labels), dtype=np.int64)
        self._labels = [np.asarray(arm_labels[arm], dtype=np.int8) for arm in self.valid_arms]
        self._sizes = np.array([len(labels) for labels in self._labels], dtype=np.int64)
        # Lookup table arm_index -> position in valid_arms (-1 = invalid arm).
        self._position = np.full(self.valid_arms.max() + 1, -1, dtype=np.int64)
        self._position[self.valid_arms] = np.arange(len(self.valid_arms))
        # Hidden, evaluation-only ground truth.
        self._true_means = np.array([labels.mean() for labels in self._labels])
        self._rng = rng
        self.reset()

    # ------------------------------------------------------------------ API
    def reset(self) -> np.ndarray:
        """Start a fresh run: zero estimates, zero counts, round counter 0."""
        self._q = np.zeros(self.n_arms)
        self._n = np.zeros(self.n_arms, dtype=np.int64)
        self.t = 0
        self._q_view = self._q.view()
        self._q_view.flags.writeable = False
        self._n_view = self._n.view()
        self._n_view.flags.writeable = False
        return self.valid_arms

    def step(self, action: int) -> int:
        """Investigate one transaction of arm ``action`` (an arm_index); return 1 if fraud."""
        position = self.position_of(action)
        sampled = self._rng.integers(self._sizes[position])   # uniform, with replacement
        reward = int(self._labels[position][sampled])
        self._n[position] += 1
        self._q[position] += (reward - self._q[position]) / self._n[position]
        self.t += 1
        return reward

    def position_of(self, action: int) -> int:
        """Translate an arm_index into its position in ``valid_arms`` (validated)."""
        if not 0 <= action < len(self._position) or self._position[action] < 0:
            raise ValueError(f"Arm {action} is not a valid (non-empty) arm")
        return int(self._position[action])

    # ------------------------------------------- what policies may look at
    @property
    def n_arms(self) -> int:
        return len(self.valid_arms)

    @property
    def estimates(self) -> np.ndarray:
        """Read-only view of Q(k), aligned with ``valid_arms``."""
        return self._q_view

    @property
    def counts(self) -> np.ndarray:
        """Read-only view of N(k), aligned with ``valid_arms``."""
        return self._n_view

    # ------------------------------------------- evaluation-only ground truth
    @property
    def true_means(self) -> np.ndarray:
        """Empirical fraud probabilities mu_k. EVALUATION CODE ONLY."""
        return self._true_means.copy()

    @property
    def optimal_mean(self) -> float:
        return float(self._true_means.max())

    @property
    def optimal_mask(self) -> np.ndarray:
        """Boolean mask of ALL optimal arms (ties included)."""
        return np.isclose(self._true_means, self.optimal_mean, rtol=0.0, atol=1e-12)
