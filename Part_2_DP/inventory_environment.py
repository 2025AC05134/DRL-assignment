"""Finite-horizon (12-month) inventory MDP for a single product.

Timeline within month i (state s = (i, a)):
    observe opening inventory a -> order x (arrives immediately)
    -> demand w realised -> serve min(w, a + x) -> pay costs -> carry stock.

    y  = a + x - w
    I  = max(0, y)          remaining inventory (also next opening inventory a')
    U  = max(0, -y)         unmet (lost) demand
    Cost = c_i x + h_i I + p_i U,   R = -Cost,   gamma = 1,   V(13, .) = 0

Demand: w in {0.8 d_i, d_i, 1.2 d_i} w.p. {0.2, 0.6, 0.2}, each rounded to a
multiple of delta; identical outcomes are merged (probabilities added).
``model`` keeps outcome-specific rewards, which the assignment explicitly allows.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from common.config import HORIZON
from dp_data import ProductConfig, round_to_multiple

TERMINAL_MONTH = HORIZON + 1
DEMAND_SCENARIOS = (("Low", 0.8, 0.2), ("Normal", 1.0, 0.6), ("High", 1.2, 0.2))

State = tuple[int, int]   # (month i, opening inventory a)


@dataclass(frozen=True)
class Transition:
    """One demand outcome of a (state, action) pair."""

    probability: float
    demand: int
    next_state: State
    reward: float
    purchase_cost: float
    holding_cost: float
    shortage_cost: float
    unmet: int
    done: bool


class InventoryEnv:
    """Gym-like environment + explicit model for one product."""

    def __init__(self, config: ProductConfig, rng: np.random.Generator | None = None):
        self.config = config
        self.delta = config.delta
        self.inventory_levels = np.arange(0, config.capacity + 1, config.delta)
        self.order_quantities = np.arange(0, config.max_order + 1, config.delta)
        self._distributions = [self._demand_distribution(month)
                               for month in range(1, HORIZON + 1)]
        self._rng = rng if rng is not None else np.random.default_rng()
        self.state: State | None = None

    # ---------------------------------------------------------- the model
    def _demand_distribution(self, month: int) -> tuple[np.ndarray, np.ndarray]:
        merged: dict[int, float] = {}
        nominal = self.config.nominal_demand[month - 1]
        for _, factor, probability in DEMAND_SCENARIOS:
            outcome = round_to_multiple(factor * nominal, self.delta)
            merged[outcome] = merged.get(outcome, 0.0) + probability
        outcomes = np.array(sorted(merged), dtype=np.int64)
        return outcomes, np.array([merged[w] for w in outcomes])

    def demand_distribution(self, month: int) -> tuple[np.ndarray, np.ndarray]:
        """(demand outcomes, probabilities) for ``month`` (1..12)."""
        self._check_month(month)
        return self._distributions[month - 1]

    def get_valid_actions(self, state: State) -> np.ndarray:
        """Feasible orders: multiples of delta with 0 <= x <= min(Xmax, C - a)."""
        month, inventory = self._check_state(state)
        limit = min(self.config.max_order, self.config.capacity - inventory)
        return self.order_quantities[self.order_quantities <= limit]

    def outcome(self, month: int, inventory: int, order: int, demand: int) -> Transition:
        """Deterministic consequence of one realised demand (probability set to 1)."""
        cfg = self.config
        available = inventory + order
        remaining, unmet = max(0, available - demand), max(0, demand - available)
        purchase = cfg.unit_cost[month - 1] * order
        holding = cfg.holding_cost(month) * remaining
        shortage = cfg.shortage_cost(month) * unmet
        return Transition(1.0, demand, (month + 1, remaining), -(purchase + holding + shortage),
                          purchase, holding, shortage, unmet, month + 1 == TERMINAL_MONTH)

    def model(self, state: State, action: int) -> list[Transition]:
        """All possible transitions of (state, action) with probabilities and rewards."""
        month, inventory = self._check_state(state)
        self._check_action(state, action)
        outcomes, probabilities = self.demand_distribution(month)
        return [replace(self.outcome(month, inventory, action, int(w)), probability=float(p))
                for w, p in zip(outcomes, probabilities)]

    def expected_reward(self, state: State, action: int) -> float:
        return sum(t.probability * t.reward for t in self.model(state, action))

    # ----------------------------------------------- vectorised backups
    def expected_backup(self, month: int, inventory: np.ndarray, order: np.ndarray,
                        next_values: np.ndarray) -> np.ndarray:
        """sum_w P(w|i) [ r(i,a,x,w) + V(i+1, a') ] for arrays of (a, x).

        Same equations as ``outcome``/``model`` but vectorised; VI and PI both
        use it so the Bellman maths lives in exactly one place.
        """
        cfg = self.config
        cost, holding, shortage = (cfg.unit_cost[month - 1], cfg.holding_cost(month),
                                   cfg.shortage_cost(month))
        outcomes, probabilities = self.demand_distribution(month)
        total = np.zeros(np.broadcast(inventory, order).shape)
        last_level = len(self.inventory_levels) - 1
        for demand, probability in zip(outcomes, probabilities):
            y = inventory + order - demand
            remaining, unmet = np.maximum(y, 0), np.maximum(-y, 0)
            reward = -(cost * order + holding * remaining + shortage * unmet)
            # Feasible pairs always satisfy remaining <= C; the clip only protects
            # infeasible cells of action_value_table, which are masked to -inf there.
            next_index = np.minimum(remaining // self.delta, last_level)
            total += probability * (reward + next_values[next_index])
        return total

    def action_value_table(self, month: int, next_values: np.ndarray) -> np.ndarray:
        """Q(i, a, x) for every inventory level (rows) and order (cols); -inf if infeasible."""
        inventory = self.inventory_levels[:, None]
        order = self.order_quantities[None, :]
        q = self.expected_backup(month, inventory, order, next_values)
        return np.where(order <= self.config.capacity - inventory, q, -np.inf)

    # ------------------------------------------------- simulation API
    def reset(self, initial_inventory: int | None = None) -> State:
        inventory = self.config.initial_inventory if initial_inventory is None else initial_inventory
        self.state = self._check_state((1, inventory))
        return self.state

    def step(self, action: int, demand: int | None = None) -> tuple[State, float, bool, dict]:
        """Apply order ``action``; sample demand unless a realisation is supplied."""
        if self.state is None or self.state[0] == TERMINAL_MONTH:
            raise RuntimeError("Call reset() before step(); the episode has terminated")
        month, inventory = self.state
        self._check_action(self.state, action)
        if demand is None:
            outcomes, probabilities = self.demand_distribution(month)
            demand = int(self._rng.choice(outcomes, p=probabilities))
        result = self.outcome(month, inventory, action, int(demand))
        self.state = result.next_state
        info = {"demand": int(demand), "fulfilled": int(demand) - result.unmet,
                "unmet": result.unmet, "purchase_cost": result.purchase_cost,
                "holding_cost": result.holding_cost, "shortage_cost": result.shortage_cost}
        return result.next_state, result.reward, result.done, info

    def sample_demand_paths(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        """(n_paths, 12) demand realisations, shared across policies for fairness."""
        paths = np.empty((n_paths, HORIZON), dtype=np.int64)
        for month in range(1, HORIZON + 1):
            outcomes, probabilities = self.demand_distribution(month)
            paths[:, month - 1] = rng.choice(outcomes, size=n_paths, p=probabilities)
        return paths

    # ---------------------------------------------------- validation
    def _check_month(self, month: int) -> None:
        if not 1 <= month <= HORIZON:
            raise ValueError(f"month must be in 1..{HORIZON}, got {month}")

    def _check_state(self, state: State) -> State:
        month, inventory = state
        self._check_month(month)
        if not 0 <= inventory <= self.config.capacity or inventory % self.delta:
            raise ValueError(f"inventory {inventory} must be a multiple of {self.delta} "
                             f"in [0, {self.config.capacity}]")
        return int(month), int(inventory)

    def _check_action(self, state: State, action: int) -> None:
        if action not in self.get_valid_actions(state):
            raise ValueError(f"order {action} is infeasible in state {state}")

