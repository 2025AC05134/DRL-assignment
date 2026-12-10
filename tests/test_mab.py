"""Unit tests for Part 1 (run from the project root: pytest -q)."""
import numpy as np
import pandas as pd
import pytest

from mab_algorithms import EpsilonGreedyPolicy, GreedyPolicy, UCBPolicy, argmax_random_tiebreak
from mab_data import build_arm_table, number_of_amount_clusters
from mab_environment import CardFraud
from mab_experiments import BanditConfig, run_configuration, run_episode


@pytest.fixture
def labels():
    return {0: np.array([0, 0, 0, 1], dtype=np.int8), 3: np.array([1, 1], dtype=np.int8),
            5: np.array([0], dtype=np.int8)}


def test_cluster_count_for_team_137():
    assert number_of_amount_clusters(137) == 5


def test_arm_index_and_empty_arm_removal():
    frame = pd.DataFrame({"amt": [1, 2, 3, 4, 5, 6], "category": ["b", "a", "b", "a", "b", "b"],
                          "is_fraud": [0, 1, 0, 0, 1, 1]})
    table = build_arm_table(frame, n_clusters=2)
    assert table.categories == ("a", "b")
    # cluster 0 = {1,2,3}, cluster 1 = {4,5,6}; arm = cluster * 2 + category
    assert table.processed["arm_index"].tolist() == [1, 0, 1, 2, 3, 3]
    stats = table.arm_stats.set_index("arm_index")
    assert stats.loc[3, "fraud_probability"] == 1.0 and stats.loc[1, "fraud_probability"] == 0.0
    assert len(table.arm_stats) == 4


def test_incremental_update_equals_sample_mean(labels):
    env = CardFraud(labels, np.random.default_rng(0))
    rewards = [env.step(0) for _ in range(200)]
    assert env.counts[0] == 200
    assert env.estimates[0] == pytest.approx(np.mean(rewards))


def test_reset_and_read_only_views(labels):
    env = CardFraud(labels, np.random.default_rng(0))
    env.step(3)
    with pytest.raises(ValueError):
        env.estimates[0] = 5.0
    env.reset()
    assert env.counts.sum() == 0 and env.estimates.sum() == 0


def test_invalid_arm_rejected(labels):
    env = CardFraud(labels, np.random.default_rng(0))
    for bad in (1, 4, 99, -1):
        with pytest.raises(ValueError):
            env.step(bad)


def test_optimal_mask_includes_ties():
    env = CardFraud({0: np.array([1]), 1: np.array([1, 1]), 2: np.array([0])},
                    np.random.default_rng(0))
    assert env.optimal_mask.tolist() == [True, True, False]


def test_random_tiebreak_is_uniform():
    rng = np.random.default_rng(1)
    picks = [argmax_random_tiebreak(np.array([1.0, 0.0, 1.0]), rng) for _ in range(2000)]
    assert set(picks) == {0, 2} and abs(np.mean(np.array(picks) == 0) - 0.5) < 0.05


@pytest.mark.parametrize("policy", [GreedyPolicy(np.random.default_rng(0)),
                                    EpsilonGreedyPolicy(np.random.default_rng(0), 0.1),
                                    UCBPolicy(np.random.default_rng(0), 2.0)])
def test_initial_sweep_pulls_every_arm_once(labels, policy):
    env = CardFraud(labels, np.random.default_rng(0))
    episode = run_episode(env, policy, n_rounds=3)
    assert sorted(episode.actions.tolist()) == [0, 1, 2]


def test_ucb_never_divides_by_zero(labels):
    env = CardFraud(labels, np.random.default_rng(0))
    with np.errstate(all="raise"):
        run_episode(env, UCBPolicy(np.random.default_rng(0), 2.0), n_rounds=500)


def test_runs_are_reproducible(labels):
    config = BanditConfig("UCB", lambda rng: UCBPolicy(rng, 1.0))
    first = run_configuration(labels, config, 137, n_runs=2, n_rounds=300)
    second = run_configuration(labels, config, 137, n_runs=2, n_rounds=300)
    assert np.array_equal(first.cumulative_reward, second.cumulative_reward)
