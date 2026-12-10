"""Synchronous Value Iteration for the finite-horizon inventory MDP.

    V_{k+1}(i, a) = max_{x in A(i,a)} sum_w P(w|i) [ r(i,a,x,w) + V_k(i+1, a') ]

All 12 non-terminal months are updated from the SAME previous value table V_k
(synchronous update); V(13, .) stays 0. Iteration stops once
max |V_{k+1} - V_k| < theta. Because gamma = 1 and the horizon is finite,
correct values propagate back one month per sweep, so convergence is reached
after at most 12 sweeps plus one confirming sweep.
"""
from __future__ import annotations

import time

import numpy as np

from dp_core import THETA, DPResult, greedy_policy, zero_values
from inventory_environment import HORIZON, InventoryEnv


def value_iteration(env: InventoryEnv, theta: float = THETA, max_sweeps: int = 10_000) -> DPResult:
    start = time.perf_counter()
    values = zero_values(env)
    history: list[float] = []
    for _ in range(max_sweeps):
        updated = values.copy()
        for month in range(1, HORIZON + 1):
            # Row month-1 holds V(month, .); row `month` holds V(month+1, .) from the OLD table.
            updated[month - 1] = env.action_value_table(month, values[month]).max(axis=1)
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        history.append(delta)
        if delta < theta:
            break
    else:
        raise RuntimeError("Value iteration did not converge")
    policy = greedy_policy(env, values)
    return DPResult("Value Iteration", values, policy, bellman_sweeps=len(history),
                    runtime_seconds=time.perf_counter() - start, final_delta=history[-1],
                    delta_history=history)
