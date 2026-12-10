"""Single source of truth for every group-specific and experimental parameter.

Deliberately standard-library only: the notebooks' very first cell imports this
module to print the mandatory execution header BEFORE the prerequisites
(numpy, pandas, ...) are installed/verified.
"""
from __future__ import annotations

#: BITS WILP team / group number (G). Every group-specific quantity derives from it.
TEAM_NUMBER = 137

# ------------------------------------------------------------- Part 1: MAB
N_ROUNDS = 50_000                 # rounds per run, initial sweep included
N_RUNS = 5                        # independent runs per configuration
EPSILONS = (0.01, 0.05, 0.10)     # epsilon-Greedy configurations
UCB_CS = (2, 1)                   # UCB exploration constants (2 required, 1 our choice)
FRAUD_DATASET = "fraud_dataset.csv"

# -------------------------------------------------------------- Part 2: DP
DEFAULT_DELTA = 10                # nominal discretisation step
THETA = 1e-3                      # convergence threshold (VI and policy evaluation)
GAMMA = 1.0
HORIZON = 12
HOLDING_RATE = 0.05               # h_i = 0.05 c_i
SHORTAGE_MULTIPLIER = 2.0         # p_i = 2 c_i
N_SIMULATIONS = 1_000             # simulated 12-month trajectories per product (>= 100)
INVENTORY_DATASET = "inventory_dataset.csv"


def number_of_amount_clusters(team_number: int = TEAM_NUMBER) -> int:
    """L = (G mod 3) + 3."""
    return team_number % 3 + 3


def number_of_products(team_number: int = TEAM_NUMBER) -> int:
    """n = (G mod 3) + 2."""
    return team_number % 3 + 2


def run_seeds(team_number: int, run: int) -> tuple[int, int]:
    """(environment seed, policy seed) of MAB run ``run`` - shared by all configurations."""
    return team_number * 1000 + run, team_number * 1000 + 500 + run


def mab_header_configuration() -> dict:
    """Configuration printed in the Part-1 execution header."""
    return {
        "dataset": FRAUD_DATASET,
        "amount clusters L = (G mod 3) + 3": number_of_amount_clusters(),
        "discretisation": "quantile (pandas.qcut)",
        "rounds per run (incl. initial sweep)": N_ROUNDS,
        "independent runs per configuration": N_RUNS,
        "configurations": ["Random", "Greedy", *(f"Epsilon-Greedy (eps={e})" for e in EPSILONS),
                           *(f"UCB (c={c})" for c in UCB_CS)],
        "run seeds (env, policy)": [run_seeds(TEAM_NUMBER, r) for r in range(N_RUNS)],
    }


def dp_header_configuration() -> dict:
    """Configuration printed in the Part-2 execution header."""
    return {
        "dataset": INVENTORY_DATASET,
        "products n = (G mod 3) + 2": number_of_products(),
        "nominal delta": DEFAULT_DELTA, "theta": THETA, "gamma": GAMMA,
        "horizon (months)": HORIZON,
        "demand scenarios": "0.8d (0.2), d (0.6), 1.2d (0.2)",
        "holding cost": f"{HOLDING_RATE} c_i", "shortage penalty": f"{SHORTAGE_MULTIPLIER} c_i",
        "simulated trajectories per product": N_SIMULATIONS,
        "simulation seeds": f"{TEAM_NUMBER} * 100 + product index",
    }
