"""Pieces shared by Value Iteration and Policy Iteration."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.config import THETA  # noqa: F401  (re-exported for the solvers)
from inventory_environment import HORIZON, InventoryEnv

TIE_TOLERANCE = 1e-9


@dataclass
class DPResult:
    """Output of a DP solver.

    values[m]  = V(month m+1, a) for m = 0..11; values[12] = terminal row (zeros)
    policy[m]  = optimal ORDER QUANTITY in month m+1 for every inventory level
    """

    algorithm: str
    values: np.ndarray
    policy: np.ndarray
    bellman_sweeps: int
    runtime_seconds: float
    final_delta: float
    delta_history: list[float] = field(default_factory=list)
    improvement_iterations: int | None = None       # PI only
    evaluation_sweeps_per_iteration: list[int] | None = None  # PI only

    def initial_state_value(self, env: InventoryEnv) -> float:
        return float(self.values[0, env.config.initial_inventory // env.delta])


def zero_values(env: InventoryEnv) -> np.ndarray:
    """V = 0 for all months 1..13 (row 12 is the terminal month and stays 0)."""
    return np.zeros((HORIZON + 1, len(env.inventory_levels)))


def greedy_action_indices(q_table: np.ndarray) -> np.ndarray:
    """Consistent tie-breaking: the SMALLEST order whose value is within tolerance of the max."""
    best = q_table.max(axis=1, keepdims=True)
    near_best = q_table >= best - TIE_TOLERANCE * np.maximum(1.0, np.abs(best))
    return near_best.argmax(axis=1)


def greedy_policy(env: InventoryEnv, values: np.ndarray) -> np.ndarray:
    """Order quantities that are greedy with respect to ``values``."""
    return np.vstack([env.order_quantities[greedy_action_indices(
        env.action_value_table(month, values[month]))] for month in range(1, HORIZON + 1)])
