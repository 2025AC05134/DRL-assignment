"""Experiments for Part 2: validation, simulation, comparison and sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.config import N_SIMULATIONS  # noqa: F401  (re-exported for the notebook)
from dp_core import TIE_TOLERANCE, DPResult
from dp_data import ProductConfig, build_product_config
from inventory_environment import HORIZON, InventoryEnv
from value_iteration import value_iteration


# ------------------------------------------------------- hand-worked checks
def _example_config(capacity: int, max_order: int, unit_cost: float, demand_month1: int,
                    delta: int = 10, holding_rate: float = 0.05,
                    shortage_multiplier: float = 2.0) -> ProductConfig:
    """Small synthetic configuration used ONLY for the hand-worked examples."""
    demand = (demand_month1,) + (0,) * (HORIZON - 1)
    return ProductConfig(product="hand-worked example", delta=delta, capacity=capacity,
                         max_order=max_order, initial_inventory=0, nominal_demand=demand,
                         unit_cost=(unit_cost,) * HORIZON, raw_max_demand=demand_month1,
                         raw_avg_demand=demand_month1 / HORIZON, holding_rate=holding_rate,
                         shortage_multiplier=shortage_multiplier)


HAND_WORKED_EXAMPLES = (
    # name, config kwargs, state, action, expected outcomes {w: (prob, a', unmet, cost)},
    # expected immediate reward (computed by hand, see the report)
    ("E1: assignment worked example",
     dict(capacity=200, max_order=80, unit_cost=100, demand_month1=120), (1, 50), 80,
     {100: (0.2, 30, 0, 8150), 120: (0.6, 10, 0, 8050), 140: (0.2, 0, 10, 10000)}, -8460.0),
    ("E2: empty shelf, no order (all demand lost)",
     dict(capacity=100, max_order=50, unit_cost=10, demand_month1=50), (1, 0), 0,
     {40: (0.2, 0, 40, 800), 50: (0.6, 0, 50, 1000), 60: (0.2, 0, 60, 1200)}, -1000.0),
    ("E3: overstock (holding cost only after purchase)",
     dict(capacity=200, max_order=50, unit_cost=10, demand_month1=50), (1, 100), 20,
     {40: (0.2, 80, 0, 240), 50: (0.6, 70, 0, 235), 60: (0.2, 60, 0, 230)}, -235.0),
    ("E4: rounding merges all scenarios (d=10, delta=10)",
     dict(capacity=50, max_order=20, unit_cost=10, demand_month1=10), (1, 0), 20,
     {10: (1.0, 10, 0, 205)}, -205.0),
)


def validate_hand_worked_examples() -> pd.DataFrame:
    """Compare the environment's ``model`` against hand calculations."""
    rows = []
    for name, kwargs, state, action, expected, expected_reward in HAND_WORKED_EXAMPLES:
        env = InventoryEnv(_example_config(**kwargs))
        transitions = {t.demand: t for t in env.model(state, action)}
        outcomes_ok = set(transitions) == set(expected) and all(
            np.isclose(transitions[w].probability, p) and transitions[w].next_state[1] == a_next
            and transitions[w].unmet == unmet and np.isclose(-transitions[w].reward, cost)
            for w, (p, a_next, unmet, cost) in expected.items())
        computed = env.expected_reward(state, action)
        rows.append({"example": name, "state (i,a)": str(state), "order x": action,
                     "outcomes w:(P, a', U, cost)": "; ".join(
                         f"{t.demand}:({t.probability:.1f}, {t.next_state[1]}, {t.unmet}, "
                         f"{-t.reward:,.0f})" for t in transitions.values()),
                     "hand expected reward": expected_reward, "computed expected reward": computed,
                     "match": bool(outcomes_ok and np.isclose(computed, expected_reward))})
    return pd.DataFrame(rows)


def feasibility_checks() -> pd.DataFrame:
    """Hand-checked feasible action sets (capacity and order-limit constraints)."""
    env = InventoryEnv(_example_config(capacity=200, max_order=80, unit_cost=100,
                                       demand_month1=120))
    cases = [((1, 0), [0, 10, 20, 30, 40, 50, 60, 70, 80]),   # limited by Xmax
             ((1, 150), [0, 10, 20, 30, 40, 50]),             # limited by C - a
             ((1, 200), [0])]                                 # full warehouse
    return pd.DataFrame([{"state (i,a)": str(s), "expected A(s)": exp,
                          "computed A(s)": env.get_valid_actions(s).tolist(),
                          "match": env.get_valid_actions(s).tolist() == exp} for s, exp in cases])


def vectorised_model_consistency(env: InventoryEnv, values: np.ndarray, n_checks: int = 200,
                                 seed: int = 0) -> float:
    """Max |vectorised backup - scalar model backup| over random (state, action) pairs."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_checks):
        month = int(rng.integers(1, HORIZON + 1))
        inventory = int(rng.choice(env.inventory_levels))
        action = int(rng.choice(env.get_valid_actions((month, inventory))))
        scalar = sum(t.probability * (t.reward + values[month][t.next_state[1] // env.delta])
                     for t in env.model((month, inventory), action))
        vector = env.expected_backup(month, np.array([inventory]), np.array([action]),
                                     values[month])[0]
        worst = max(worst, abs(scalar - vector))
    return worst


# ---------------------------------------------------------- simulation
def simulate_policy(env: InventoryEnv, policy: np.ndarray, demand_paths: np.ndarray) -> pd.DataFrame:
    """Roll out ``policy`` on pre-sampled demand paths; one row per trajectory."""
    rows = []
    for path in demand_paths:
        state = env.reset()
        totals = dict.fromkeys(("purchase_cost", "holding_cost", "shortage_cost",
                                "demand", "fulfilled", "unmet"), 0.0)
        done = False
        while not done:
            month, inventory = state
            order = int(policy[month - 1, inventory // env.delta])
            state, _, done, info = env.step(order, demand=int(path[month - 1]))
            for key in totals:
                totals[key] += info[key]
        totals["total_cost"] = totals["purchase_cost"] + totals["holding_cost"] + totals["shortage_cost"]
        rows.append(totals)
    return pd.DataFrame(rows)


def summarise_simulation(trajectories: pd.DataFrame) -> dict[str, float | str]:
    total_demand = trajectories["demand"].sum()
    fulfilment = ("N/A" if total_demand == 0
                  else 100.0 * trajectories["fulfilled"].sum() / total_demand)
    return {"Mean purchasing cost": trajectories["purchase_cost"].mean(),
            "Mean holding cost": trajectories["holding_cost"].mean(),
            "Mean shortage cost": trajectories["shortage_cost"].mean(),
            "Mean total cost": trajectories["total_cost"].mean(),
            "Mean unmet demand (units)": trajectories["unmet"].mean(),
            "Demand fulfilment (%)": fulfilment}


def comparison_table(env: InventoryEnv, vi: DPResult, pi: DPResult,
                     vi_summary: dict, pi_summary: dict) -> pd.DataFrame:
    """Task-4 table for one product."""
    rows = [("Bellman update sweeps", vi.bellman_sweeps,
             f"{pi.bellman_sweeps} evaluation sweeps + {pi.improvement_iterations} improvement steps"),
            ("Execution time (s)", round(vi.runtime_seconds, 4), round(pi.runtime_seconds, 4)),
            ("Optimal initial-state value V(1, a0)", vi.initial_state_value(env),
             pi.initial_state_value(env))]
    for metric in ("Mean total cost", "Mean unmet demand (units)", "Demand fulfilment (%)"):
        rows.append((metric, vi_summary[metric], pi_summary[metric]))
    return pd.DataFrame(rows, columns=["Metric", "Value Iteration", "Policy Iteration"])


# ------------------------------------------------- sensitivity studies
def shortage_penalty_experiment(config: ProductConfig, demand_paths: np.ndarray,
                                multiplier: float = 5.0) -> dict:
    """Re-solve with p_i = multiplier * c_i (VI) and compare against the baseline."""
    outcome = {}
    for label, cfg in (("baseline (p = 2c)", config),
                       (f"high penalty (p = {multiplier:g}c)",
                        config.with_shortage_multiplier(multiplier))):
        env = InventoryEnv(cfg)
        result = value_iteration(env)
        sim = summarise_simulation(simulate_policy(env, result.policy, demand_paths))
        outcome[label] = {"env": env, "result": result, "summary": sim}
    return outcome


def delta_scalability(raw_demand: np.ndarray, unit_cost: np.ndarray, product: str,
                      deltas: tuple[int, ...]) -> pd.DataFrame:
    """Solve the same product with different discretisation steps (VI)."""
    rows = []
    for delta in deltas:
        config = build_product_config(product, raw_demand, unit_cost, delta=delta)
        if config.delta != delta:      # rule forced a smaller step; skip duplicate
            continue
        env = InventoryEnv(config)
        result = value_iteration(env)
        n_levels, n_actions = len(env.inventory_levels), len(env.order_quantities)
        rows.append({"delta": delta, "capacity_C": config.capacity, "max_order_Xmax": config.max_order,
                     "inventory_levels": n_levels, "order_choices": n_actions,
                     "non_terminal_states": HORIZON * n_levels,
                     "state_action_evaluations_per_sweep": HORIZON * n_levels * n_actions,
                     "VI_sweeps": result.bellman_sweeps,
                     "VI_runtime_s": result.runtime_seconds,
                     "V(1, a0)": result.initial_state_value(env)})
    return pd.DataFrame(rows)


def policy_difference(first: DPResult, second: DPResult) -> int:
    """Number of states where two policies prescribe different orders."""
    return int(np.sum(first.policy != second.policy))


def tied_optimal_states(env: InventoryEnv, values: np.ndarray) -> int:
    """Number of states with two or more optimal orders (within tie tolerance)."""
    tied = 0
    for month in range(1, HORIZON + 1):
        q = env.action_value_table(month, values[month])
        best = q.max(axis=1, keepdims=True)
        tied += int(np.sum((q >= best - TIE_TOLERANCE * np.maximum(1.0, np.abs(best))).sum(axis=1) > 1))
    return tied


def base_stock_consistency(env: InventoryEnv, policy: np.ndarray) -> tuple[list, float]:
    """Order-up-to levels S_i and the share of states where x* = min(Xmax, C - a, max(0, S_i - a))."""
    levels, matches = [], 0
    a = env.inventory_levels
    for month in range(HORIZON):
        ordering = policy[month] > 0
        level = int(np.max(a[ordering] + policy[month][ordering])) if ordering.any() else None
        levels.append(level)
        target = 0 if level is None else level
        implied = np.minimum(np.minimum(env.config.max_order, env.config.capacity - a),
                             np.maximum(0, target - a))
        matches += int(np.sum(implied == policy[month]))
    return levels, 100.0 * matches / policy.size
