"""Policy Iteration for the finite-horizon inventory MDP.

Initial policy: order nothing (x = 0) in every state -- always feasible.

Policy evaluation (iterative, synchronous, warm-started from the previous V):
    V_pi(i, a) <- sum_w P(w|i) [ r(i,a,pi(i,a),w) + V_pi(i+1, a') ]
until max change < theta.

Policy improvement:
    pi'(i, a) = argmax_x sum_w P(w|i) [ r(i,a,x,w) + V_pi(i+1, a') ]
with the same tie-breaking as VI (smallest order among ties). Stop when the
policy no longer changes.
"""
from __future__ import annotations

import time

import numpy as np

from dp_core import THETA, DPResult, greedy_policy, zero_values
from inventory_environment import HORIZON, InventoryEnv


def evaluate_policy(env: InventoryEnv, policy: np.ndarray, values: np.ndarray,
                    theta: float = THETA, max_sweeps: int = 10_000) -> tuple[np.ndarray, list[float]]:
    """Iterative policy evaluation; returns (V_pi, per-sweep max changes)."""
    history: list[float] = []
    for _ in range(max_sweeps):
        updated = values.copy()
        for month in range(1, HORIZON + 1):
            updated[month - 1] = env.expected_backup(month, env.inventory_levels,
                                                     policy[month - 1], values[month])
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        history.append(delta)
        if delta < theta:
            return values, history
    raise RuntimeError("Policy evaluation did not converge")


def policy_iteration(env: InventoryEnv, theta: float = THETA,
                     max_iterations: int = 1_000) -> DPResult:
    start = time.perf_counter()
    values = zero_values(env)
    policy = np.zeros((HORIZON, len(env.inventory_levels)), dtype=np.int64)
    history: list[float] = []
    sweeps_per_iteration: list[int] = []
    for iteration in range(1, max_iterations + 1):
        values, eval_history = evaluate_policy(env, policy, values, theta)
        history.extend(eval_history)
        sweeps_per_iteration.append(len(eval_history))
        improved = greedy_policy(env, values)
        if np.array_equal(improved, policy):
            break
        policy = improved
    else:
        raise RuntimeError("Policy iteration did not converge")
    return DPResult("Policy Iteration", values, policy, bellman_sweeps=len(history),
                    runtime_seconds=time.perf_counter() - start, final_delta=history[-1],
                    delta_history=history, improvement_iterations=iteration,
                    evaluation_sweeps_per_iteration=sweeps_per_iteration)
