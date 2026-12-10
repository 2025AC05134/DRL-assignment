"""Experiment orchestration for Part 1: runs, metrics and CSV persistence.

Reproducibility: run r (r = 0..n_runs-1) of EVERY configuration uses
    environment seed = G * 1000 + r        (transaction sampling)
    policy seed      = G * 1000 + 500 + r  (exploration / tie-breaking)
so all configurations face the same environment randomness per run
(common random numbers), which makes the comparison fairer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from common.config import EPSILONS, N_ROUNDS, N_RUNS, UCB_CS, run_seeds
from mab_algorithms import (BanditPolicy, EpsilonGreedyPolicy, GreedyPolicy, RandomPolicy,
                            UCBPolicy)
from mab_environment import CardFraud

CURVE_STRIDE = 50  # rounds between stored points of the mean curves CSV

PolicyFactory = Callable[[np.random.Generator], BanditPolicy]


@dataclass(frozen=True)
class BanditConfig:
    """One experimental configuration (label is used in plots / tables)."""

    label: str
    factory: PolicyFactory


def default_configs() -> list[BanditConfig]:
    """The seven configurations required by Tasks 2-5."""
    return [
        BanditConfig("Random", RandomPolicy),
        BanditConfig("Greedy", GreedyPolicy),
        *(BanditConfig(f"Epsilon-Greedy (eps={eps})",
                       lambda rng, eps=eps: EpsilonGreedyPolicy(rng, eps))
          for eps in EPSILONS),
        *(BanditConfig(f"UCB (c={c})", lambda rng, c=c: UCBPolicy(rng, c)) for c in UCB_CS),
    ]


@dataclass
class EpisodeResult:
    actions: np.ndarray   # arm POSITIONS chosen in rounds 1..T
    rewards: np.ndarray   # observed rewards (0/1)
    trace: pd.DataFrame | None = None


def run_episode(env: CardFraud, policy: BanditPolicy, n_rounds: int,
                trace_rounds: int = 0) -> EpisodeResult:
    """Play ``n_rounds`` rounds starting from fresh estimates and counts."""
    env.reset()
    actions = np.empty(n_rounds, dtype=np.int32)
    rewards = np.empty(n_rounds, dtype=np.int8)
    trace_rows = []
    for t in range(1, n_rounds + 1):
        position = policy.select(env.estimates, env.counts, t)
        reward = env.step(int(env.valid_arms[position]))
        actions[t - 1], rewards[t - 1] = position, reward
        if t <= trace_rounds:
            trace_rows.append({"round": t, "arm_index": int(env.valid_arms[position]),
                               "reward": reward, "N(k)": int(env.counts[position]),
                               "Q(k)": float(env.estimates[position])})
    trace = pd.DataFrame(trace_rows) if trace_rows else None
    return EpisodeResult(actions, rewards, trace)


@dataclass
class ConfigResults:
    """All runs of one configuration (arrays have shape (n_runs, n_rounds))."""

    label: str
    algorithm: str
    configuration: str
    cumulative_reward: np.ndarray
    cumulative_regret: np.ndarray
    optimal_pull_pct: np.ndarray
    seeds: list[tuple[int, int]]
    trace: pd.DataFrame | None


def run_configuration(arm_labels: Mapping[int, np.ndarray], config: BanditConfig,
                      team_number: int, n_runs: int = N_RUNS, n_rounds: int = N_ROUNDS,
                      trace_rounds: int = 0) -> ConfigResults:
    """Run one configuration ``n_runs`` times and compute evaluation metrics."""
    rewards, regrets, optimal_pct, seeds = [], [], [], []
    trace = None
    for run in range(n_runs):
        env_seed, policy_seed = run_seeds(team_number, run)
        env = CardFraud(arm_labels, np.random.default_rng(env_seed))
        policy = config.factory(np.random.default_rng(policy_seed))
        episode = run_episode(env, policy, n_rounds, trace_rounds if run == 0 else 0)
        gaps = env.optimal_mean - env.true_means           # evaluation only
        rewards.append(np.cumsum(episode.rewards, dtype=np.int64))
        regrets.append(np.cumsum(gaps[episode.actions]))
        optimal_pct.append(100.0 * env.optimal_mask[episode.actions].mean())
        seeds.append((env_seed, policy_seed))
        trace = trace if episode.trace is None else episode.trace
    return ConfigResults(config.label, policy.algorithm, policy.configuration,
                         np.vstack(rewards), np.vstack(regrets), np.array(optimal_pct),
                         seeds, trace)


def run_all(arm_labels: Mapping[int, np.ndarray], team_number: int,
            configs: list[BanditConfig] | None = None, n_runs: int = N_RUNS,
            n_rounds: int = N_ROUNDS, trace_rounds: int = 0) -> list[ConfigResults]:
    configs = default_configs() if configs is None else configs
    return [run_configuration(arm_labels, config, team_number, n_runs, n_rounds, trace_rounds)
            for config in configs]


# ------------------------------------------------------------------ tables
def run_summary_table(results: list[ConfigResults]) -> pd.DataFrame:
    """One row per (configuration, run) with final metrics."""
    rows = []
    for result in results:
        for run, (env_seed, policy_seed) in enumerate(result.seeds):
            rows.append({"label": result.label, "algorithm": result.algorithm,
                         "configuration": result.configuration, "run": run,
                         "environment_seed": env_seed, "policy_seed": policy_seed,
                         "cumulative_reward": int(result.cumulative_reward[run, -1]),
                         "cumulative_regret": float(result.cumulative_regret[run, -1]),
                         "optimal_pull_pct": float(result.optimal_pull_pct[run])})
    return pd.DataFrame(rows)


def comparison_table(results: list[ConfigResults]) -> pd.DataFrame:
    """Final comparison table (mean and standard deviation over runs)."""
    return pd.DataFrame([{
        "Algorithm": r.algorithm, "Configuration": r.configuration,
        "Mean cumulative reward": r.cumulative_reward[:, -1].mean(),
        "Std cumulative reward": r.cumulative_reward[:, -1].std(ddof=1),
        "Mean cumulative regret": r.cumulative_regret[:, -1].mean(),
        "Std cumulative regret": r.cumulative_regret[:, -1].std(ddof=1),
        "Optimal-arm pulls (%)": r.optimal_pull_pct.mean(),
    } for r in results])


def mean_curves_table(results: list[ConfigResults], stride: int = CURVE_STRIDE) -> pd.DataFrame:
    """Mean/std cumulative reward and regret every ``stride`` rounds (plus round 1)."""
    frames = []
    for r in results:
        n_rounds = r.cumulative_reward.shape[1]
        idx = np.unique(np.r_[0, np.arange(stride - 1, n_rounds, stride), n_rounds - 1])
        frames.append(pd.DataFrame({
            "label": r.label, "round": idx + 1,
            "mean_cumulative_reward": r.cumulative_reward[:, idx].mean(axis=0),
            "std_cumulative_reward": r.cumulative_reward[:, idx].std(axis=0, ddof=1),
            "mean_cumulative_regret": r.cumulative_regret[:, idx].mean(axis=0),
            "std_cumulative_regret": r.cumulative_regret[:, idx].std(axis=0, ddof=1),
        }))
    return pd.concat(frames, ignore_index=True)


def save_results(results: list[ConfigResults], results_dir: Path) -> dict[str, pd.DataFrame]:
    """Persist all experiment outputs as CSV and return the tables."""
    results_dir.mkdir(parents=True, exist_ok=True)
    tables = {"mab_run_summary": run_summary_table(results),
              "mab_comparison": comparison_table(results),
              "mab_mean_curves": mean_curves_table(results)}
    for name, table in tables.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
    for r in results:
        if r.trace is not None:
            slug = r.label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
            r.trace.to_csv(results_dir / f"mab_trace_{slug}.csv", index=False)
    return tables
