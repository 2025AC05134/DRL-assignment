"""Unit tests for Part 2 (run from the project root: pytest -q)."""
import numpy as np
import pytest

from dp_data import build_product_config, number_of_products, round_to_multiple
from dp_experiments import (feasibility_checks, simulate_policy, validate_hand_worked_examples,
                            vectorised_model_consistency)
from inventory_environment import InventoryEnv
from policy_iteration import policy_iteration
from value_iteration import value_iteration


@pytest.fixture
def env():
    demand = np.array([30, 0, 55, 80, 10, 0, 0, 120, 40, 0, 65, 20], dtype=float)
    cost = np.linspace(10, 15, 12)
    return InventoryEnv(build_product_config("synthetic", demand, cost), np.random.default_rng(0))


def test_group_specific_product_count():
    assert number_of_products(137) == 4


def test_half_up_rounding():
    assert round_to_multiple(15, 10) == 20 and round_to_multiple(14.9, 10) == 10
    assert round_to_multiple(96, 10) == 100 and round_to_multiple(144, 10) == 140


def test_delta_is_reduced_until_bounds_positive():
    demand = np.zeros(12)
    demand[9] = 46
    config = build_product_config("sparse", demand, np.full(12, 100.0))
    assert (config.delta, config.capacity, config.max_order) == (3, 90, 3)


def test_hand_worked_examples_and_feasibility():
    assert validate_hand_worked_examples()["match"].all()
    assert feasibility_checks()["match"].all()


def test_probabilities_sum_to_one(env):
    for month in range(1, 13):
        _, probabilities = env.demand_distribution(month)
        assert probabilities.sum() == pytest.approx(1.0)


def test_infeasible_action_rejected(env):
    with pytest.raises(ValueError):
        env.model((1, 0), env.config.max_order + env.delta)


def test_vectorised_backup_matches_model(env):
    values = np.random.default_rng(3).normal(size=(13, len(env.inventory_levels)))
    values[12] = 0
    assert vectorised_model_consistency(env, values) < 1e-9


def test_vi_and_pi_agree_and_terminal_zero(env):
    vi, pi = value_iteration(env), policy_iteration(env)
    assert np.allclose(vi.values, pi.values, atol=1e-6)
    assert not vi.values[12].any() and not pi.values[12].any()
    assert vi.final_delta < 1e-3 and vi.bellman_sweeps <= 13


def test_vi_matches_backward_induction(env):
    """Exact finite-horizon DP (one backward pass) must equal synchronous VI."""
    values = np.zeros((13, len(env.inventory_levels)))
    for month in range(12, 0, -1):
        values[month - 1] = env.action_value_table(month, values[month]).max(axis=1)
    assert np.allclose(value_iteration(env).values, values, atol=1e-6)


def test_policy_is_feasible(env):
    policy = value_iteration(env).policy
    for month in range(1, 13):
        for j, level in enumerate(env.inventory_levels):
            assert policy[month - 1, j] in env.get_valid_actions((month, int(level)))


def test_simulated_cost_matches_value(env):
    result = value_iteration(env)
    paths = env.sample_demand_paths(4000, np.random.default_rng(1))
    simulated = simulate_policy(env, result.policy, paths)["total_cost"].mean()
    assert simulated == pytest.approx(-result.initial_state_value(env), rel=0.02)
