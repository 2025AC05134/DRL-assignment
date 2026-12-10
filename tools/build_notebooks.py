"""Generate the two assignment notebooks (run: python tools/build_notebooks.py).

Keeping the notebook source in Python means it is reviewable/diffable; the
notebooks themselves only orchestrate the tested modules and display results.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

PREREQUISITES_MD = (
    "## 0. Prerequisites\n"
    "Run these two cells right after the header on a fresh machine (e.g. a new Prayogshala VM). "
    "The first cell "
    "reads `../requirements.txt` and installs **only the missing** libraries into this kernel's "
    "own Python (`sys.executable -m pip`), so it is safe to re-run and needs no network when "
    "everything is already present. The second cell imports every library and prints its version. "
    "If anything was installed, restart the kernel once before continuing.\n\n"
    "The project folder must be present as a whole: the notebook imports the tested modules "
    "next to it and from `../common/`, and reads the datasets from `../data/`.")

PREREQUISITES_INSTALL = """\
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

REQUIREMENTS = Path.cwd().resolve().parent / "requirements.txt"
required = [re.split(r"[<>=!~;\\[ ]", line.strip(), maxsplit=1)[0]
            for line in REQUIREMENTS.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "-"))]
missing = [package for package in required if importlib.util.find_spec(package) is None]
print("Python:", sys.executable)
print("Required packages:", ", ".join(required))
if missing:
    print("Installing missing packages:", ", ".join(missing))
    if importlib.util.find_spec("pip") is None:      # e.g. venvs created by uv ship without pip
        subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQUIREMENTS)])
    print("Installed. Restart the kernel once, then run the notebook from the top.")
else:
    print("All prerequisites already installed - nothing to do.")"""

PREREQUISITES_CHECK = """\
import importlib
for package in required:
    module = importlib.import_module(package)
    print(f"{package:<12} {getattr(module, '__version__', getattr(module, 'Version', '?'))}")
for folder in ("../common", "../data"):
    assert Path(folder).is_dir(), f"{folder} not found - keep the project folder structure intact"
print("Imports OK, project folders found.")"""

PREREQUISITE_CELLS = [("md", PREREQUISITES_MD), ("code", PREREQUISITES_INSTALL),
                      ("code", PREREQUISITES_CHECK)]


def header_cell(part_name: str, configuration_function: str) -> str:
    """Very first cell: mandatory execution header, standard library only."""
    return f"""\
# MANDATORY EXECUTION HEADER - standard library only, so it runs first (before Section 0).
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
from common import config
from common.run_context import print_execution_header

G = config.TEAM_NUMBER
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)
context = print_execution_header("{part_name}", seed=G,
                                 configuration=config.{configuration_function}(),
                                 output_json=RESULTS / "execution_context.json")"""


SETUP = """\
import warnings
import numpy as np
import pandas as pd
from IPython.display import Image, display
from common.run_context import set_global_seeds

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
PLOTS = Path("plots"); REPORT = Path("report")
for folder in (PLOTS, REPORT):
    folder.mkdir(exist_ok=True)
set_global_seeds(G)          # random.seed(G) and numpy.random.seed(G)
"""

MAB_CELLS = [
    ("code", header_cell("Part 1 - Multi-Armed Bandit", "mab_header_configuration")),
    ("md", "# Deep RL Lab Assignment 1 - Part 1: Multi-Armed Bandit\n"
           "## Adaptive Credit Card Fraud Investigation (Team 137)\n"
           "The cell above prints the mandatory execution header (timestamp, VM ID, team, seed, "
           "configuration). Section 0 installs/verifies the prerequisites."),
    *PREREQUISITE_CELLS,
    ("md", "## 1. Setup: imports and global seeds"),
    ("code", SETUP + """
from mab_data import build_arm_table, load_fraud_transactions, number_of_amount_clusters
from mab_experiments import N_ROUNDS, N_RUNS, default_configs

L = number_of_amount_clusters(G)
DATA_PATH = PROJECT_ROOT / "data" / config.FRAUD_DATASET
print(f"Seeds set to G = {G}; L = {L}; data: {DATA_PATH}")"""),
    ("md", "## 2. Dataset preparation\nOnly `amt`, `category` and `is_fraud` are read from the CSV "
           "(`usecols`), so personal information (names, card numbers, job, transaction ids) is "
           "never loaded into memory."),
    ("code", """transactions = load_fraud_transactions(DATA_PATH)
print(f"Rows read: {transactions.attrs['rows_read']:,} | rows dropped (missing/invalid): "
      f"{transactions.attrs['rows_dropped']:,} | fraud rate: {transactions['is_fraud'].mean():.4%}")
arms = build_arm_table(transactions, L)
print(f"G = {G} | L = {L} | M = {arms.n_categories} | valid arms = {arms.n_valid_arms} "
      f"(of L x M = {L * arms.n_categories})")
arms.cluster_ranges.to_csv(RESULTS / "mab_cluster_ranges.csv", index=False)
arms.arm_stats.to_csv(RESULTS / "mab_arm_statistics.csv", index=False)
arms.processed.head(10).to_csv(RESULTS / "mab_processed_first10.csv", index=False)
print("Amount cluster ranges:"); display(arms.cluster_ranges)
print("Merchant category encoding:", dict(enumerate(arms.categories)))
all_arms = set(range(L * arms.n_categories))
print("Empty (removed) arms:", sorted(all_arms - set(arms.arm_stats['arm_index'])))"""),
    ("code", """print("First 10 processed rows:"); display(arms.processed.head(10))"""),
    ("code", """print("Transaction count and empirical fraud probability per valid arm:")
with pd.option_context("display.max_rows", 100):
    display(arms.arm_stats)"""),
    ("code", """from mab_visualizations import plot_arm_probability_heatmap
display(Image(plot_arm_probability_heatmap(arms.arm_stats, arms.categories, L,
                                           PLOTS / "mab_arm_fraud_probability.png"), width=900))
top = arms.arm_stats.sort_values("fraud_probability", ascending=False).head(5)
print("Highest-risk arms (evaluation information only):"); display(top)"""),
    ("md", "## 3. CardFraud environment (Task 1)\n"
           "**Why a bandit and not a sequential MDP?** Each round we choose one segment and observe "
           "one Bernoulli reward. Transactions are sampled i.i.d. with replacement, so the action "
           "taken today does not change which transaction appears tomorrow or the reward "
           "distribution of any arm: there is no state that evolves with actions, no transition "
           "dynamics and no delayed consequence. The only thing that changes is the agent's "
           "*knowledge* (Q, N). That is exactly a stationary stochastic K-armed bandit, i.e. a "
           "single-state MDP, where the challenge is exploration vs exploitation, not planning."),
    ("code", """from mab_environment import CardFraud
arm_labels = arms.arm_labels()
demo_env = CardFraud(arm_labels, np.random.default_rng(G))
print(f"valid arms: {demo_env.n_arms}, mu* = {demo_env.optimal_mean:.4f}, "
      f"optimal arm(s): {demo_env.valid_arms[demo_env.optimal_mask].tolist()}")
for arm in demo_env.valid_arms[:5]:
    reward = demo_env.step(int(arm))
    pos = demo_env.position_of(int(arm))
    print(f"pull arm {arm:>2}: reward={reward}  N={demo_env.counts[pos]}  Q={demo_env.estimates[pos]:.3f}")
demo_env.reset(); print("after reset: sum N =", demo_env.counts.sum(), "| sum Q =", demo_env.estimates.sum())"""),
    ("md", "## 4. Experiments (Tasks 2-4)\nEvery configuration: 5 independent runs x 50,000 "
           "rounds (initial sweep included), fresh estimates each run, common random numbers per "
           "run index."),
    ("code", """import time
from mab_experiments import comparison_table, run_configuration
configs = {c.label: c for c in default_configs()}
results = {}
def run_task(labels):
    for label in labels:
        start = time.perf_counter()
        results[label] = run_configuration(arm_labels, configs[label], G, N_RUNS, N_ROUNDS,
                                           trace_rounds=100)
        print(f"{label:<28} done in {time.perf_counter() - start:5.1f}s")
    return comparison_table([results[l] for l in labels])"""),
    ("md", "### Task 2 - Random and Greedy"),
    ("code", """display(run_task(["Random", "Greedy"]))
print("Representative iterations (Greedy, run 0, rounds 66-80 = end of initial sweep):")
display(results["Greedy"].trace.iloc[65:80])"""),
    ("md", "### Task 3 - epsilon-Greedy (eps = 0.01, 0.05, 0.10)"),
    ("code", """display(run_task([l for l in configs if l.startswith("Epsilon")]))"""),
    ("md", "### Task 4 - UCB (c = 2 and c = 1)\nUCB uses the PDF formula "
           "$A_t = \\arg\\max_k [Q_t(k) + c\\sqrt{\\ln t / N_t(k)}]$ with counts/estimates "
           "from before round t; the initial sweep guarantees $N_t(k) \\geq 1$."),
    ("code", """display(run_task([l for l in configs if l.startswith("UCB")]))
print("Representative iterations (UCB c=2, run 0, rounds 70-85):")
display(results["UCB (c=2)"].trace.iloc[69:85])"""),
    ("md", "## 5. Comparative analysis (Task 5)"),
    ("code", """from mab_experiments import save_results
from mab_visualizations import plot_mean_curve, plot_optimal_pull_share
ordered = [results[l] for l in configs]
tables = save_results(ordered, RESULTS)
display(tables["mab_comparison"])
for metric in ("reward", "regret"):
    display(Image(plot_mean_curve(tables["mab_mean_curves"], metric,
                                  PLOTS / f"mab_cumulative_{metric}.png"), width=800))
display(Image(plot_optimal_pull_share(tables["mab_comparison"], PLOTS / "mab_optimal_pull_share.png"),
              width=800))"""),
    ("md", "## 6. Supplementary analysis (NOT part of the required configuration)\n"
           "The best arm has only a handful of transactions and every one of them is fraudulent "
           "(mu = 1). A single pull therefore reveals it, which flatters Greedy. To illustrate the "
           "rare-reward failure mode the assignment asks us to discuss, we repeat the comparison "
           "on arms with at least 30 transactions (a common minimum-support rule). The required "
           "results above are unchanged."),
    ("code", """MIN_SUPPORT = 30
supported = {arm: labels for arm, labels in arm_labels.items() if len(labels) >= MIN_SUPPORT}
print(f"Arms kept: {len(supported)} of {len(arm_labels)}; removed: "
      f"{sorted(set(arm_labels) - set(supported))}")
supplementary = [run_configuration(supported, c, G, N_RUNS, N_ROUNDS) for c in configs.values()]
supp_tables = save_results(supplementary, RESULTS / "supplementary_min_support")
display(supp_tables["mab_comparison"])
for metric in ("reward", "regret"):
    display(Image(plot_mean_curve(supp_tables["mab_mean_curves"], metric,
                                  PLOTS / f"mab_supplementary_cumulative_{metric}.png"), width=800))"""),
    ("md", "## 7. Build the PDF report"),
    ("code", """from mab_report import build_mab_report
print("Report written to", build_mab_report(Path("."), REPORT / "Team_137_MAB.pdf"))"""),
]

DP_CELLS = [
    ("code", header_cell("Part 2 - Dynamic Programming", "dp_header_configuration")),
    ("md", "# Deep RL Lab Assignment 1 - Part 2: Dynamic Programming\n"
           "## Optimal Inventory Management with Value Iteration and Policy Iteration (Team 137)\n"
           "The cell above prints the mandatory execution header (timestamp, VM ID, team, seed, "
           "configuration). Section 0 installs/verifies the prerequisites."),
    *PREREQUISITE_CELLS,
    ("md", "## 1. Setup: imports and global seeds"),
    ("code", SETUP + """
from dp_data import (COLUMN_MAP, build_product_config, load_inventory_records,
                     monthly_profile, number_of_products, select_products)
from dp_experiments import N_SIMULATIONS

DATA_PATH = PROJECT_ROOT / "data" / config.INVENTORY_DATASET
n = number_of_products(G)
print(f"Seeds set to G = {G}; n = {n} products; data: {DATA_PATH}")
print("Column mapping (dataset -> assignment):", COLUMN_MAP)"""),
    ("md", "## 2. Dataset preparation and product selection"),
    ("code", """records = load_inventory_records(DATA_PATH)
print(f"Rows read: {records.attrs['rows_read']}, dropped: {records.attrs['rows_dropped']}, "
      f"rows with missing cost: {records.attrs['missing_cost_rows']}, "
      f"distinct products: {records['product'].nunique()}, "
      f"date range: {records['order_date'].min():%Y-%m-%d} .. {records['order_date'].max():%Y-%m-%d}")
products = select_products(records, n)     # uses numpy.random seeded with G
print("Selected products:", products)
months_per_product = records.groupby("product")["month"].nunique()
pd.DataFrame([{"rows_read": records.attrs["rows_read"], "rows_dropped": records.attrs["rows_dropped"],
               "rows_missing_cost": records.attrs["missing_cost_rows"],
               "distinct_products": records["product"].nunique(),
               "products_with_one_month": int((months_per_product == 1).sum()),
               "date_min": f"{records['order_date'].min():%Y-%m-%d}",
               "date_max": f"{records['order_date'].max():%Y-%m-%d}",
               "selected_products": " | ".join(products)}]).to_csv(RESULTS / "dp_dataset_summary.csv", index=False)
profiles, configs = {}, {}
for product in products:
    profiles[product] = monthly_profile(records, product)
    configs[product] = build_product_config(product, profiles[product]["demand"].to_numpy(),
                                            profiles[product]["unit_cost"].to_numpy())
pd.concat([p.assign(product=k) for k, p in profiles.items()]).to_csv(
    RESULTS / "dp_monthly_profiles.csv", index=False)
config_table = pd.DataFrame([c.as_row() for c in configs.values()])
config_table.to_csv(RESULTS / "dp_product_configs.csv", index=False)
display(config_table)"""),
    ("code", """for product, profile in profiles.items():
    print(f"--- {product}: monthly profile (filled months flagged) ---")
    display(profile.assign(nominal_demand_rounded=configs[product].nominal_demand))"""),
    ("md", "## 3. Environment and validation (Task 1)"),
    ("code", """from dp_experiments import feasibility_checks, validate_hand_worked_examples
validation = validate_hand_worked_examples(); feasibility = feasibility_checks()
validation.to_csv(RESULTS / "dp_hand_worked_validation.csv", index=False)
feasibility.to_csv(RESULTS / "dp_feasibility_checks.csv", index=False)
display(validation); display(feasibility)
assert validation["match"].all() and feasibility["match"].all()"""),
    ("code", """from inventory_environment import InventoryEnv
envs = {p: InventoryEnv(c, np.random.default_rng(G)) for p, c in configs.items()}
rows = []
for product, env in envs.items():
    for month in range(1, 13):
        outcomes, probs = env.demand_distribution(month)
        rows.append({"product": product, "month": month, "d_i": env.config.nominal_demand[month - 1],
                     "c_i": env.config.unit_cost[month - 1],
                     "P(w)": ", ".join(f"{w}:{p:.1f}" for w, p in zip(outcomes, probs))})
demand_table = pd.DataFrame(rows); demand_table.to_csv(RESULTS / "dp_demand_distributions.csv", index=False)
display(demand_table[demand_table["d_i"] > 0])
env = envs[products[0]]; state = env.reset(); done = False
print(f"Random-demand episode for {products[0]} with the 'always order max feasible' policy:")
while not done:
    action = int(env.get_valid_actions(state)[-1])
    next_state, reward, done, info = env.step(action)
    print(f"  s={state} x={action:>3} demand={info['demand']:>3} -> s'={next_state} r={reward:,.2f}")
    state = next_state"""),
    ("md", "## 4. Value Iteration (Task 2A) and Policy Iteration (Task 2B)"),
    ("code", """from value_iteration import value_iteration
from policy_iteration import policy_iteration
from dp_experiments import policy_difference, vectorised_model_consistency
vi_results, pi_results, solver_rows, convergence_rows = {}, {}, [], []
for product, env in envs.items():
    vi_results[product] = vi = value_iteration(env)
    pi_results[product] = pi = policy_iteration(env)
    for result in (vi, pi):
        solver_rows.append({"product": product, "algorithm": result.algorithm,
                            "bellman_sweeps": result.bellman_sweeps,
                            "improvement_iterations": result.improvement_iterations,
                            "evaluation_sweeps_per_iteration": result.evaluation_sweeps_per_iteration,
                            "final_max_change": result.final_delta,
                            "runtime_s": result.runtime_seconds,
                            "V(1,a0)": result.initial_state_value(env)})
        convergence_rows += [{"product": product, "algorithm": result.algorithm, "sweep": i + 1,
                              "max_change": d} for i, d in enumerate(result.delta_history)]
    print(f"{product}: max|V_VI - V_PI| = {np.abs(vi.values - pi.values).max():.2e}, "
          f"states with different actions = {policy_difference(vi, pi)}, "
          f"vectorised-vs-model backup error = {vectorised_model_consistency(env, vi.values):.2e}, "
          f"terminal row zero = {not vi.values[12].any() and not pi.values[12].any()}")
solver_table = pd.DataFrame(solver_rows); solver_table.to_csv(RESULTS / "dp_solver_summary.csv", index=False)
pd.DataFrame(convergence_rows).to_csv(RESULTS / "dp_convergence.csv", index=False)
display(solver_table)"""),
    ("code", """policy_rows = []
for product, env in envs.items():
    vi, pi = vi_results[product], pi_results[product]
    for m in range(12):
        for j, level in enumerate(env.inventory_levels):
            policy_rows.append({"product": product, "month": m + 1, "inventory": int(level),
                                "VI_order": int(vi.policy[m, j]), "PI_order": int(pi.policy[m, j]),
                                "VI_value": vi.values[m, j], "PI_value": pi.values[m, j]})
policy_table = pd.DataFrame(policy_rows); policy_table.to_csv(RESULTS / "dp_policies_and_values.csv", index=False)
print("Representative VI convergence (first product):")
display(pd.DataFrame(convergence_rows).query("product == @products[0] and algorithm == 'Value Iteration'"))
for product, env in envs.items():
    a0 = env.config.initial_inventory
    print(f"{product}: optimal policy around the initial inventory a0={a0} (rows = inventory, cols = month)")
    window = policy_table.query("product == @product and abs(inventory - @a0) <= 3 * @env.delta")
    display(window.pivot(index="inventory", columns="month", values="VI_order"))"""),
    ("code", """from dp_experiments import base_stock_consistency, tied_optimal_states
structure_rows = []
for product, env in envs.items():
    levels, consistency = base_stock_consistency(env, vi_results[product].policy)
    structure_rows.append({"product": product, "base_stock_consistency_pct": consistency,
                           "tied_optimal_states": tied_optimal_states(env, vi_results[product].values),
                           **{f"S_{m + 1}": level for m, level in enumerate(levels)}})
structure = pd.DataFrame(structure_rows); structure.to_csv(RESULTS / "dp_policy_structure.csv", index=False)
print("Order-up-to levels S_i (max a + x* over ordering states; None = never order) and the share of "
      "states where x* = min(Xmax, C - a, max(0, S_i - a)):")
display(structure)"""),
    ("md", "## 5. Policy visualisation and simulation (Task 3)"),
    ("code", """from dp_visualizations import plot_convergence, plot_policy_and_value
from dp_experiments import simulate_policy, summarise_simulation, comparison_table
display(Image(plot_convergence({p: [vi_results[p], pi_results[p]] for p in products},
                               PLOTS / "dp_convergence.png"), width=1000))
sim_rows, comparison_frames, demand_paths = [], [], {}
for index, (product, env) in enumerate(envs.items()):
    slug = f"product{index + 1}"
    for result in (vi_results[product], pi_results[product]):
        tag = "VI" if result.algorithm.startswith("Value") else "PI"
        display(Image(plot_policy_and_value(env, result, PLOTS / f"dp_heatmaps_{slug}_{tag}.png"), width=1000))
    demand_paths[product] = env.sample_demand_paths(N_SIMULATIONS, np.random.default_rng(G * 100 + index))
    summaries = {}
    for result in (vi_results[product], pi_results[product]):
        summaries[result.algorithm] = summarise_simulation(
            simulate_policy(env, result.policy, demand_paths[product]))   # SAME demand paths
        sim_rows.append({"product": product, "algorithm": result.algorithm, **summaries[result.algorithm]})
    comparison_frames.append(comparison_table(env, vi_results[product], pi_results[product],
                                              summaries["Value Iteration"], summaries["Policy Iteration"])
                             .assign(product=product))
simulation_table = pd.DataFrame(sim_rows); simulation_table.to_csv(RESULTS / "dp_simulation_summary.csv", index=False)
display(simulation_table)"""),
    ("md", "## 6. Comparative analysis and scalability (Task 4)"),
    ("code", """comparison = pd.concat(comparison_frames, ignore_index=True)
comparison.to_csv(RESULTS / "dp_comparison.csv", index=False)
for product in products:
    print(product); display(comparison.query("product == @product").drop(columns="product"))"""),
    ("code", """from dp_experiments import shortage_penalty_experiment
from dp_visualizations import plot_policy_comparison
shortage_rows = []
for index, product in enumerate(products):
    experiment = shortage_penalty_experiment(configs[product], demand_paths[product], multiplier=5.0)
    (base_label, base), (high_label, high) = experiment.items()
    changed = policy_difference(base["result"], high["result"])
    for label, item in experiment.items():
        shortage_rows.append({"product": product, "setting": label,
                              "V(1,a0)": item["result"].initial_state_value(item["env"]),
                              "mean order over all states": item["result"].policy.mean(),
                              "states with changed action": changed, **item["summary"]})
    display(Image(plot_policy_comparison(base["env"], base["result"], high["result"],
                                         (f"Optimal order, {base_label}", f"Optimal order, {high_label}"),
                                         PLOTS / f"dp_shortage_policy_product{index + 1}.png"), width=1100))
shortage_table = pd.DataFrame(shortage_rows); shortage_table.to_csv(RESULTS / "dp_shortage_experiment.csv", index=False)
display(shortage_table)"""),
    ("code", """from dp_experiments import delta_scalability
largest = max(products, key=lambda p: len(envs[p].inventory_levels))
scalability = delta_scalability(profiles[largest]["demand"].to_numpy(),
                                profiles[largest]["unit_cost"].to_numpy(), largest, deltas=(10, 5, 2, 1))
scalability.insert(0, "product", largest)
scalability.to_csv(RESULTS / "dp_delta_scalability.csv", index=False)
display(scalability)"""),
    ("md", "## 7. Build the PDF report"),
    ("code", """from dp_report import build_dp_report
print("Report written to", build_dp_report(Path("."), REPORT / "Team_137_DP.pdf"))"""),
]


def build(cells: list[tuple[str, str]], path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                      for kind, src in cells]
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                       "language": "python"}
    nbf.write(notebook, path)
    print("wrote", path)


if __name__ == "__main__":
    build(MAB_CELLS, ROOT / "Part_1_MAB" / "mab_main.ipynb")
    build(DP_CELLS, ROOT / "Part_2_DP" / "dp_main.ipynb")
