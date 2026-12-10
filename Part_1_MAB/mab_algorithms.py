"""Bandit selection strategies: Random, Greedy, epsilon-Greedy and UCB.

Every policy works on arm *positions* 0..K-1 (aligned with
``CardFraud.valid_arms``) and only receives the information a real learner
would have: the current estimates Q, the counts N and the round number t.
The hidden fraud probabilities are never passed in.

Greedy, epsilon-Greedy and UCB share the mandatory initialisation phase
("pull every valid arm once"), implemented once in ``InitialSweepPolicy``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def argmax_random_tiebreak(values: np.ndarray, rng: np.random.Generator) -> int:
    """Index of the maximum of ``values``; ties are broken uniformly at random."""
    best = np.flatnonzero(values == values.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


class BanditPolicy(ABC):
    """Common interface of every selection strategy."""

    algorithm: str = "abstract"

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    @abstractmethod
    def select(self, estimates: np.ndarray, counts: np.ndarray, t: int) -> int:
        """Return the position of the arm to pull in round ``t`` (1-based).

        ``estimates`` and ``counts`` are the values from BEFORE this round.
        """

    @property
    def configuration(self) -> str:
        return "-"


class RandomPolicy(BanditPolicy):
    """Uniform random selection among valid arms (no learning, no initial sweep)."""

    algorithm = "Random"

    def select(self, estimates: np.ndarray, counts: np.ndarray, t: int) -> int:
        return int(self.rng.integers(len(estimates)))


class InitialSweepPolicy(BanditPolicy):
    """Pull every never-pulled arm once (in index order), then delegate."""

    def select(self, estimates: np.ndarray, counts: np.ndarray, t: int) -> int:
        unpulled = np.flatnonzero(counts == 0)
        if len(unpulled):
            return int(unpulled[0])
        return self._select_after_sweep(estimates, counts, t)

    @abstractmethod
    def _select_after_sweep(self, estimates: np.ndarray, counts: np.ndarray, t: int) -> int:
        """Selection rule once every arm has N(k) >= 1."""


class GreedyPolicy(InitialSweepPolicy):
    """Always exploit the arm with the highest current estimate."""

    algorithm = "Greedy"

    def _select_after_sweep(self, estimates, counts, t):
        return argmax_random_tiebreak(estimates, self.rng)


class EpsilonGreedyPolicy(InitialSweepPolicy):
    """Explore uniformly with probability epsilon, otherwise exploit."""

    algorithm = "Epsilon-Greedy"

    def __init__(self, rng: np.random.Generator, epsilon: float):
        super().__init__(rng)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must lie in [0, 1]")
        self.epsilon = epsilon

    @property
    def configuration(self) -> str:
        return f"epsilon={self.epsilon:g}"

    def _select_after_sweep(self, estimates, counts, t):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(estimates)))
        return argmax_random_tiebreak(estimates, self.rng)


class UCBPolicy(InitialSweepPolicy):
    """Upper Confidence Bound, exactly as written in the assignment:

        A_t = argmax_k [ Q_t(k) + c * sqrt( ln(t) / N_t(k) ) ]

    The initial sweep guarantees N_t(k) >= 1 before this formula is ever
    evaluated, so there is no division by zero.
    """

    algorithm = "UCB"

    def __init__(self, rng: np.random.Generator, c: float):
        super().__init__(rng)
        if c < 0:
            raise ValueError("c must be non-negative")
        self.c = c

    @property
    def configuration(self) -> str:
        return f"c={self.c:g}"

    def _select_after_sweep(self, estimates, counts, t):
        upper_bounds = estimates + self.c * np.sqrt(np.log(t) / counts)
        return argmax_random_tiebreak(upper_bounds, self.rng)
