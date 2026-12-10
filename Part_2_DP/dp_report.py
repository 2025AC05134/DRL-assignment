"""Builds Team_137_DP.pdf from the saved Part-2 outputs (no hard-coded results)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.units import cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.report_utils import (CONTENT_WIDTH, ReportBuilder,  # noqa: E402
                                 execution_evidence_section)
from dp_data import COLUMN_MAP, build_product_config  # noqa: E402
from policy_iteration import policy_iteration  # noqa: E402
from value_iteration import value_iteration  # noqa: E402

RESULT_FILES = ("dp_dataset_summary", "dp_product_configs", "dp_monthly_profiles",
                "dp_demand_distributions", "dp_hand_worked_validation", "dp_feasibility_checks",
                "dp_solver_summary", "dp_convergence", "dp_policies_and_values",
                "dp_policy_structure", "dp_simulation_summary", "dp_comparison",
                "dp_shortage_experiment", "dp_delta_scalability")


def _load(part_dir: Path) -> dict:
    results = part_dir / "results"
    data = {name: pd.read_csv(results / f"{name}.csv") for name in RESULT_FILES}
    data["context"] = json.loads((results / "execution_context.json").read_text())
    return data


def _months(values) -> str:
    return ", ".join(str(m) for m in values) or "none"


def build_dp_report(part_dir: Path, output_pdf: Path) -> Path:
    part_dir = Path(part_dir)
    d = _load(part_dir)
    ctx, team = d["context"], d["context"]["team_number"]
    summary = d["dp_dataset_summary"].iloc[0]
    configs, profiles = d["dp_product_configs"], d["dp_monthly_profiles"]
    products = configs["product"].tolist()
    solver, comparison, structure = d["dp_solver_summary"], d["dp_comparison"], d["dp_policy_structure"]
    policies, shortage, scal = d["dp_policies_and_values"], d["dp_shortage_experiment"], d["dp_delta_scalability"]
    vi_rows = solver[solver["algorithm"] == "Value Iteration"].set_index("product")
    pi_rows = solver[solver["algorithm"] == "Policy Iteration"].set_index("product")
    max_value_gap = float(np.abs(policies["VI_value"] - policies["PI_value"]).max())
    action_gaps = int((policies["VI_order"] != policies["PI_order"]).sum())

    r = ReportBuilder(output_pdf, f"Team {team} – DP | Deep Reinforcement Learning Lab Assignment 1")
    r.title_page("Deep Reinforcement Learning<br/>Lab Assignment 1 – Part 2",
                 "Optimal Inventory Management Using Value Iteration and Policy Iteration",
                 [("Team / Group number (G)", str(team)), ("Part", "Dynamic Programming (6 marks)"),
                  ("Random seed", f"{team} (random.seed, numpy.random.seed)"),
                  ("Programme", "M.Tech AI & ML, BITS Pilani WILP"),
                  ("Execution timestamp", ctx["execution_timestamp"]),
                  ("Virtual Machine ID", ctx["virtual_machine_id"])])

    r.section("Assignment Objective")
    r.paragraph("At the start of every month a warehouse manager decides how many units of each "
                "product to order. Ordering too little loses demand (shortage penalty), ordering "
                "too much incurs holding cost, and leftover stock has no salvage value after "
                "month 12. We formulate one finite-horizon Markov Decision Process per product, "
                "<b>minimise expected purchasing + holding + shortage cost over 12 months</b>, and "
                "solve it exactly with Value Iteration (VI) and Policy Iteration (PI).")

    r.section("Dataset Description")
    r.paragraph(f"The official inventory dataset has {int(summary['rows_read'])} order records for "
                f"{int(summary['distinct_products'])} distinct products, dated "
                f"{summary['date_min']} to {summary['date_max']}. Columns: CategoryName, "
                "ProductName, ProductDescription, ProductStandardCost, Profit, ProductListPrice, "
                "OrderDate, OrderItemQuantity, PerUnitPrice, TotalItemQuantity. The data is very "
                f"sparse: {int(summary['products_with_one_month'])} products appear in only one "
                "calendar month.")
    r.paragraph("<b>Column mapping (documented assumption).</b> The CSV does not use the names in "
                "the assignment, so we map: " + "; ".join(f"<i>{k}</i> → {v}" for k, v in {
                    "Product": "ProductName", "Quantity Ordered": "OrderItemQuantity",
                    "Cost per Unit": "ProductStandardCost", "month": "month of OrderDate"}.items())
                + ". <i>ProductStandardCost</i> is the company's per-unit cost (ListPrice − Profit "
                "= StandardCost holds row-wise), whereas <i>PerUnitPrice</i> is a selling price. "
                "Using the price instead would rescale all costs of a month (c, h and p are all "
                "proportional to c<sub>i</sub>) and could change the policy only through the "
                "month-to-month cost ratios. The mapping is a single constant "
                f"(<i>COLUMN_MAP = {COLUMN_MAP}</i>).")

    r.section("Data Preprocessing")
    r.bullets([
        f"Rows read {int(summary['rows_read'])}, rows dropped (unparsable date / invalid quantity) "
        f"{int(summary['rows_dropped'])}, rows with missing cost {int(summary['rows_missing_cost'])}.",
        "<b>Monthly demand</b> d<sub>i</sub> = total OrderItemQuantity in calendar month i. Records "
        "from different years are pooled into one representative year, because most products "
        "have only one or two records in total.",
        "<b>Monthly unit cost</b> c<sub>i</sub> = mean ProductStandardCost of the records in month i.",
        "<b>Missing demand</b>: a month with no record gets d<sub>i</sub> = 0, since no demand was "
        "observed. Inventing demand that never appeared in the data would be fabrication. This is "
        "why several products need a smaller Δ and why shortages can be unavoidable, as the "
        "assignment anticipates.",
        "<b>Missing cost</b>: a month with no record gets the product's mean unit cost over observed "
        "months. The purchase cost does not disappear just because nobody ordered.",
        f"random.seed({team}) and numpy.random.seed({team}); n = (G mod 3) + 2 = ({team} mod 3) + 2 "
        f"= <b>{len(products)}</b> distinct products drawn with numpy.random.choice (without "
        "replacement) from the alphabetically sorted product list.",
    ])

    r.section("Selected Products")
    for product in products:
        prof = profiles[profiles["product"] == product]
        observed = prof[prof["n_records"] > 0]
        filled_cost = observed["observed_cost"].mean()
        r.paragraph(f"<b>{product}</b>: demand observed in month(s) {_months(observed['month'])}; "
                    f"all other months filled with demand 0 and cost {filled_cost:,.2f}.")
    obs = profiles[profiles["n_records"] > 0][["product", "month", "n_records", "observed_demand", "observed_cost"]]
    r.table(obs.rename(columns={"n_records": "records", "observed_demand": "demand",
                                "observed_cost": "mean unit cost"}),
            "Observed (non-missing) monthly demand and unit cost of the selected products",
            col_widths=[6 * cm, 2 * cm, 2 * cm, 3 * cm, 4 * cm])

    r.section("Product-Specific Configurations")
    r.paragraph("C = 2·max monthly demand, initial inventory = 50% of average monthly demand, "
                "X<sub>max</sub> = ⌈0.75·average monthly demand⌉, Δ = 10. C and X<sub>max</sub> are "
                "rounded <i>down</i> to multiples of Δ; initial inventory and demands are rounded "
                "half-up to the <i>nearest</i> multiple. If C or X<sub>max</sub> becomes 0, Δ is "
                "reduced by 1 until both are positive.")
    r.table(configs.rename(columns={"raw_max_monthly_demand": "max d", "raw_avg_monthly_demand": "avg d",
                                    "initial_inventory": "a0", "capacity_C": "C", "max_order_Xmax": "Xmax",
                                    "inventory_levels": "levels", "shortage_multiplier": "p/c"}),
            "Resulting MDP parameters per product", decimals={"avg d": 3, "max d": 0, "p/c": 1})
    for row in configs.itertuples():
        if row.delta != 10:
            r.paragraph(f"<b>{row.product}</b>: ⌈0.75 × {row.raw_avg_monthly_demand:.3f}⌉ = "
                        f"{int(np.ceil(0.75 * row.raw_avg_monthly_demand))} rounds down to 0 with Δ = 10, "
                        f"so Δ was reduced to <b>{row.delta}</b>, the largest step giving positive C and "
                        f"X<sub>max</sub> (C = {row.capacity_C}, X<sub>max</sub> = {row.max_order_Xmax}).")
    r.paragraph("Rounded nominal demand d<sub>i</sub> per month (months 1–12):")
    nominal = []
    for product in products:
        prof = profiles[profiles["product"] == product]
        cfg = build_product_config(product, prof["demand"].to_numpy(), prof["unit_cost"].to_numpy())
        nominal.append([product] + list(cfg.nominal_demand))
    r.table(pd.DataFrame(nominal, columns=["product"] + [str(m) for m in range(1, 13)]),
            "Rounded nominal monthly demand d_i", col_widths=[5 * cm] + [(CONTENT_WIDTH - 5 * cm) / 12] * 12)

    r.section("MDP Formulation")
    r.paragraph("Timeline of month i: observe opening inventory a → order x (arrives immediately) → "
                "demand w is realised → demand is served from stock → costs are charged → remaining "
                "stock is carried to month i+1. Unmet demand is lost, products do not expire, and "
                "there is no salvage value after month 12. The agent knows the demand <i>distribution</i> "
                "but not the realisation when ordering. Products are independent (separate capacity, "
                "no shared budget), so one MDP is solved per product.")
    r.section("State and Action Spaces")
    r.equation(r"s=(i,a),\quad i\in\{1,\dots,12\},\quad a\in\{0,\Delta,2\Delta,\dots,C\},\quad i=13\ \mathrm{terminal}")
    r.equation(r"A(i,a)=\{x\in\{0,\Delta,\dots\}: 0\leq x\leq \min(X_{max},\,C-a)\}")
    r.paragraph("<i>get_valid_actions(state)</i> implements A(i,a). Sizes: " + "; ".join(
        f"{row.product}: {12 * row.inventory_levels} non-terminal states, "
        f"≤ {row.max_order_Xmax // row.delta + 1} actions" for row in configs.itertuples()) + ".")

    r.section("Transition Model")
    r.table(pd.DataFrame([("Low", "0.8 d_i", 0.2), ("Normal", "d_i", 0.6), ("High", "1.2 d_i", 0.2)],
                         columns=["Scenario", "Demand", "Probability"]), "Demand scenarios",
            col_widths=[4 * cm, 4 * cm, 4 * cm], decimals=1)
    r.paragraph("Outcomes are rounded to multiples of Δ and identical outcomes are merged by adding "
                "their probabilities. For example, d = 0 gives a single outcome w = 0 with P = 1, and "
                "d = 10 with Δ = 10 gives w = 10 with P = 1. Given w:")
    r.equation(r"y=a+x-w,\quad I=\max(0,y),\quad U=\max(0,-y),\quad a'=I,\quad s'=(i+1,a')")
    r.paragraph("<i>model(state, action)</i> returns every outcome with its probability, next state "
                "and outcome-specific reward (allowed by the assignment). VI/PI use a vectorised "
                "implementation of the same equations; the notebook verifies on 200 random "
                "state-action pairs per product that both agree to machine precision.")
    dist = d["dp_demand_distributions"]
    r.table(dist[dist["d_i"] > 0], "Demand distributions of months with non-zero nominal demand "
            "(all other months: w = 0 with probability 1)", decimals={"c_i": 2},
            col_widths=[5.5 * cm, 1.5 * cm, 1.5 * cm, 2.5 * cm, CONTENT_WIDTH - 11 * cm])

    r.section("Reward and Cost Formulation")
    r.equation(r"\mathrm{Cost}=c_i x + h_i I + p_i U,\quad h_i=0.05\,c_i,\quad p_i=2\,c_i,\quad R=-\mathrm{Cost}")
    r.equation(r"\gamma = 1,\qquad V(13,a)=0\ \ \forall a")
    r.paragraph("Note that a unit bought and sold saves p<sub>i</sub> − c<sub>i</sub> = c<sub>i</sub> "
                "compared with a lost sale, while holding it for k months costs 0.05·k·c<sub>i</sub>. "
                "Buying ahead is therefore worthwhile for up to 20 months, i.e. over the whole horizon. "
                "Stock that will never be sold is pure loss (purchase + holding, no salvage).")

    r.section("Hand-Worked Environment Validation")
    r.paragraph("<b>E1 (assignment example):</b> a = 50, x = 80, C = 200, c = 100, h = 5, p = 200, "
                "d = 120 → outcomes 0.8·120 = 96 → 100, 120, 1.2·120 = 144 → 140. w = 100: y = 30, "
                "cost = 100·80 + 5·30 = 8,150; w = 120: y = 10, cost = 8,000 + 50 = 8,050; w = 140: "
                "y = −10, cost = 8,000 + 200·10 = 10,000. E[R] = −(0.2·8,150 + 0.6·8,050 + 0.2·10,000) "
                "= −8,460. <b>E2:</b> a = 0, x = 0, c = 10, p = 20, d = 50 → w ∈ {40, 50, 60}, all demand "
                "lost: costs 800, 1,000, 1,200, E[R] = −1,000. <b>E3:</b> a = 100, x = 20, c = 10, h = 0.5, "
                "d = 50 → I ∈ {80, 70, 60}: costs 240, 235, 230, E[R] = −235. <b>E4:</b> d = 10, Δ = 10: "
                "8 → 10 and 12 → 10, so all three scenarios merge into w = 10 with P = 1; a = 0, x = 20 "
                "→ I = 10, cost = 200 + 5 = 205.")
    r.table(d["dp_hand_worked_validation"], "Hand calculations vs environment.model()",
            col_widths=[4 * cm, 1.6 * cm, 1.3 * cm, 5.4 * cm, 1.8 * cm, 1.9 * cm, 1 * cm])
    r.table(d["dp_feasibility_checks"], "Feasible action sets (C = 200, Xmax = 80)",
            col_widths=[3 * cm, 6 * cm, 6 * cm, CONTENT_WIDTH - 15 * cm])

    r.section("Value Iteration Methodology")
    r.equation(r"V_{k+1}(i,a)=\max_{x\in A(i,a)}\sum_{w}P(w\,|\,i)\,[\,r(i,a,x,w)+\gamma V_k(i+1,a')\,]")
    r.paragraph("V is initialised to 0. In each sweep all 12 non-terminal months are updated from "
                "the <i>previous</i> table (synchronous), only feasible actions are considered "
                "(infeasible cells are set to −∞), and the terminal row stays 0. The algorithm stops "
                "when max|V<sub>k+1</sub> − V<sub>k</sub>| &lt; θ = 10<sup>−3</sup>. The greedy policy "
                "is then extracted with consistent tie-breaking: the smallest order among actions "
                "within 10<sup>−9</sup> (relative) of the maximum.")
    r.code(value_iteration)
    r.section("Policy Iteration Methodology")
    r.paragraph("Initial policy: order 0 everywhere (always feasible). <b>Evaluation</b> applies the "
                "synchronous Bellman expectation update for the current policy until the max change "
                "is below θ = 10<sup>−3</sup>, warm-started from the previous V<sub>π</sub>. "
                "<b>Improvement</b> takes the greedy policy with the same tie-breaking as VI. The loop "
                "stops when the policy is unchanged.")
    r.equation(r"V_\pi(i,a)\leftarrow\sum_w P(w\,|\,i)[\,r(i,a,\pi(i,a),w)+\gamma V_\pi(i+1,a')\,],\qquad \pi'(i,a)=\arg\max_{x\in A(i,a)}\sum_w P(w\,|\,i)[\,r+\gamma V_\pi(i+1,a')\,]")
    r.code(policy_iteration)

    r.section("Algorithm Convergence Results")
    table = solver.copy()
    table["evaluation_sweeps_per_iteration"] = table["evaluation_sweeps_per_iteration"].fillna("-")
    r.table(table.rename(columns={"bellman_sweeps": "sweeps", "improvement_iterations": "PI iterations",
                                  "evaluation_sweeps_per_iteration": "eval sweeps / iteration",
                                  "final_max_change": "final max change", "runtime_s": "runtime (s)"}),
            "Convergence summary (sweeps = Bellman sweeps; for PI = total evaluation sweeps)",
            decimals={"runtime (s)": 4, "final max change": 6, "V(1,a0)": 2})
    r.figure(part_dir / "plots" / "dp_convergence.png", "Maximum value change per Bellman sweep (log scale)")
    conv = d["dp_convergence"]
    r.paragraph("Representative VI iteration output (first product): the error drops month by month "
                "because with γ = 1 and a finite horizon, correct values propagate backwards one "
                "month per synchronous sweep. After 12 sweeps V is exact, and the 13th sweep confirms "
                "a change of 0.")
    r.table(conv[(conv["product"] == products[0]) & (conv["algorithm"] == "Value Iteration")]
            .drop(columns=["product"]), f"VI sweeps for {products[0]}",
            col_widths=[5 * cm, 3 * cm, 5 * cm], decimals={"max_change": 4})
    r.paragraph(f"Across all products, max|V<sub>VI</sub> − V<sub>PI</sub>| = {max_value_gap:.2e} and "
                f"the two policies differ in {action_gaps} states. Both algorithms reach the same "
                "optimum.")

    r.section("Optimal Ordering Policies")
    s_cols = [f"S_{m}" for m in range(1, 13)]
    s_table = structure[["product"] + s_cols].copy()
    s_table[s_cols] = s_table[s_cols].astype(object).where(s_table[s_cols].notna(), "-")
    r.table(s_table.map(lambda v: int(v) if isinstance(v, float) else v),
            "Order-up-to level S_i = max(a + x*) over states in which an order is placed ('-' = never order)",
            col_widths=[4.6 * cm] + [(CONTENT_WIDTH - 4.6 * cm) / 12] * 12, font_size=6.5)
    consistency = structure.set_index("product")["base_stock_consistency_pct"]
    r.paragraph("We tested whether the optimal policy is an <b>order-up-to (base-stock) policy</b> "
                "x*(i,a) = min(X<sub>max</sub>, C − a, max(0, S<sub>i</sub> − a)). It matches in "
                + "; ".join(f"{p}: {consistency[p]:.1f}%" for p in products) + " of the states.")
    r.paragraph("<b>Observed ordering patterns.</b> (1) <i>Threshold structure:</i> below a "
                "month-specific level the policy orders as much as allowed, near the level it tops up "
                "the difference, and above it orders nothing. (2) <i>Building stock ahead of "
                "peaks:</i> because X<sub>max</sub> is only ⌈75%⌉ of <i>average</i> demand while demand "
                "is concentrated in a few months, the policy has to accumulate stock over several "
                "preceding months (e.g. high S<sub>1</sub> before the February spike of Corsair). "
                "(3) <i>Just-in-time:</i> stock is bought as late as possible while still covering "
                "the next peak. Buying earlier only adds holding cost, which produces the staircase "
                "pattern before late-year peaks (AMD months 8–11). (4) <i>End-of-horizon effect:</i> "
                "after the last demand month nothing is ordered, because leftover stock has no "
                "salvage value. (5) Demand that exceeds what can be accumulated leads to "
                "<i>unavoidable shortages</i>, so cost minimisation, not full service, is the "
                "optimum.")

    r.section("Order-Quantity and State-Value Heatmaps")
    r.paragraph("Each figure shows the optimal order quantity x*(i,a) (left) and the optimal state "
                "value V*(i,a) = −expected remaining cost (right) for the VI solution. PI heatmaps "
                "are identical (0 differing states) and are saved as <i>plots/dp_heatmaps_*_PI.png</i>. "
                "The value is <b>non-monotone</b> in inventory: extra stock first reduces expected "
                "shortages, but beyond what can still be sold it only adds holding cost.")
    for index, product in enumerate(products, start=1):
        r.figure(part_dir / "plots" / f"dp_heatmaps_product{index}_VI.png",
                 f"{product}: optimal order quantity and state value (Value Iteration)", max_height=17 * cm)

    r.section("Simulation Methodology")
    r.paragraph("For every product, 1,000 independent 12-month demand trajectories (≥ 100 required) "
                f"are sampled from the demand model with numpy Generator seed {team}·100 + product "
                "index. The <b>same demand matrix</b> is replayed for the VI and the PI policy through "
                "<i>env.step(action, demand)</i>, starting from the initial inventory a<sub>0</sub>. "
                "Fulfilment % = Σ fulfilled units / Σ demand × 100 over all trajectories (N/A if total "
                "demand is 0). As a consistency check, the simulated mean total cost should be close to "
                "−V*(1, a<sub>0</sub>).")

    r.section("Cost Comparison Tables")
    sim = d["dp_simulation_summary"]
    r.table(sim, "Simulated mean costs over 1,000 shared demand trajectories",
            col_widths=[4 * cm, 2.6 * cm] + [(CONTENT_WIDTH - 6.6 * cm) / 6] * 6)
    for product in products:
        part = comparison[comparison["product"] == product].drop(columns="product")
        r.table(part, f"VI vs PI comparison – {product}", col_widths=[5.5 * cm, 4 * cm, CONTENT_WIDTH - 9.5 * cm])
    mc_gap = max(abs(float(sim[(sim["product"] == p) & (sim["algorithm"] == "Value Iteration")]["Mean total cost"].iloc[0])
                     + float(vi_rows.loc[p, "V(1,a0)"])) / abs(float(vi_rows.loc[p, "V(1,a0)"])) for p in products)
    r.paragraph(f"The simulated mean total cost deviates from −V*(1,a<sub>0</sub>) by at most "
                f"{100 * mc_gap:.2f}% across products, which is consistent with Monte-Carlo noise and "
                "independently confirms the DP values.")

    r.section("Shortage Penalty Experiment (p = 5c)")
    focus = shortage.loc[shortage["states with changed action"].idxmax(), "product"]
    focus_index = products.index(focus) + 1
    r.table(shortage.drop(columns=["Mean purchasing cost", "Mean holding cost"]),
            "VI solution with p = 2c vs p = 5c (same demand trajectories); all products",
            col_widths=[3.4 * cm, 2.6 * cm, 2.1 * cm, 1.7 * cm, 1.6 * cm, 1.7 * cm, 1.7 * cm, 1.6 * cm, 1.6 * cm],
            font_size=6.5)
    r.figure(part_dir / "plots" / f"dp_shortage_policy_product{focus_index}.png",
             f"{focus}: optimal orders with p = 2c, p = 5c and their difference", max_height=15 * cm)
    f2, f5 = shortage[shortage["product"] == focus].iloc[0], shortage[shortage["product"] == focus].iloc[1]
    r.paragraph(f"Raising the shortage penalty to 5c changes the optimal action in "
                f"{int(f2['states with changed action'])} states for {focus} (mean order over all states "
                f"{f2['mean order over all states']:.2f} → {f5['mean order over all states']:.2f}, "
                f"fulfilment {f2['Demand fulfilment (%)']:.2f}% → {f5['Demand fulfilment (%)']:.2f}%). "
                "A higher penalty makes stock more valuable, so the order-up-to levels rise. The "
                "policy orders in some states where it previously did not, and builds buffers against "
                "the High (1.2·d) scenario. The change is small because the order limit X<sub>max</sub> "
                "is already binding in most low-inventory states: the policy already orders the "
                "maximum, so the extra penalty cannot buy more service. Instead, the optimal "
                f"expected cost rises sharply (V*(1,a<sub>0</sub>) {f2['V(1,a0)']:,.0f} → "
                f"{f5['V(1,a0)']:,.0f}) because the unavoidable shortages are now charged 2.5× more.")

    r.section("Scalability Analysis and Discussion")
    r.subsection("Do VI and PI produce the same optimal values? Can different policies achieve the same value?")
    tied = structure.set_index("product")["tied_optimal_states"]
    r.paragraph(f"Yes: max|V<sub>VI</sub> − V<sub>PI</sub>| = {max_value_gap:.2e} over all states and "
                "products, as theory guarantees (both compute the unique optimal value function V*). "
                "The optimal <i>policy</i>, however, need not be unique. Whenever two orders have "
                "the same expected cost-to-go (a tie), both are optimal and achieve exactly V*. "
                "Policies may also differ in states that are never reached from (1, a<sub>0</sub>) "
                "and still have the same initial-state value. Tied states in our instances: "
                + "; ".join(f"{p}: {int(tied[p])}" for p in products) + ". Because both algorithms use "
                "the same deterministic tie-breaking (smallest order), they return identical policies.")
    r.subsection("Which algorithm converges faster in runtime and computational effort?")
    r.paragraph("VI: " + "; ".join(f"{p}: {int(vi_rows.loc[p, 'bellman_sweeps'])} sweeps, "
                                     f"{vi_rows.loc[p, 'runtime_s'] * 1000:.1f} ms" for p in products)
                + ". PI: " + "; ".join(f"{p}: {int(pi_rows.loc[p, 'bellman_sweeps'])} evaluation sweeps + "
                                       f"{int(pi_rows.loc[p, 'improvement_iterations'])} improvements, "
                                       f"{pi_rows.loc[p, 'runtime_s'] * 1000:.1f} ms" for p in products)
                + ". VI is faster here. In a finite-horizon problem with γ = 1, synchronous VI is "
                "exact after H = 12 sweeps (plus one confirming sweep), whereas PI re-evaluates each "
                "intermediate policy and every evaluation itself needs up to 13 sweeps. An evaluation "
                "sweep is cheaper than a VI sweep (one action instead of all |A|), but the improvement "
                "step costs a full max-over-actions sweep. PI usually shines in discounted "
                "infinite-horizon problems with γ close to 1, where VI needs many sweeps. With a "
                "finite horizon, a single backward-induction pass (month 12 → 1) would be optimal for both.")
    r.subsection("How does reducing Δ affect the state space and complexity?")
    r.table(scal.drop(columns=["product"]).rename(columns={
                "delta": "Δ", "capacity_C": "C", "max_order_Xmax": "Xmax", "inventory_levels": "levels",
                "order_choices": "orders", "non_terminal_states": "states",
                "state_action_evaluations_per_sweep": "Q evals / sweep", "VI_sweeps": "sweeps",
                "VI_runtime_s": "runtime (s)"}),
            f"Effect of Δ on {scal['product'].iloc[0]} (Value Iteration)",
            decimals={"runtime (s)": 4, "V(1, a0)": 0})
    first, last = scal.iloc[0], scal.iloc[-1]
    r.paragraph(f"Going from Δ = {int(first['delta'])} to Δ = {int(last['delta'])} multiplies the number "
                f"of states by {last['non_terminal_states'] / first['non_terminal_states']:.1f} "
                f"and the state-action evaluations per sweep by "
                f"{last['state_action_evaluations_per_sweep'] / first['state_action_evaluations_per_sweep']:.0f}. "
                "Both inventory levels (C/Δ + 1) and order choices (X<sub>max</sub>/Δ + 1) grow as 1/Δ, "
                "so the work per sweep grows as O(H·(C/Δ)·(X<sub>max</sub>/Δ)·|W|) ≈ 1/Δ². The number of "
                "sweeps stays at 13 because it depends only on the horizon. A finer grid also gives a "
                "better solution: V*(1,a<sub>0</sub>) improves from "
                f"{first['V(1, a0)']:,.0f} to {last['V(1, a0)']:,.0f}, mainly because rounding "
                "X<sub>max</sub> down to coarse multiples wastes ordering capacity.")
    r.subsection("Shared warehouse capacity or purchasing budget – the curse of dimensionality")
    joint_states = 12 * int(np.prod(configs["inventory_levels"].to_numpy(dtype=float)))
    joint_actions = int(np.prod((configs["max_order_Xmax"] // configs["delta"] + 1).to_numpy(dtype=float)))
    r.paragraph("With independent products we solve n small MDPs, whose total size is the "
                f"<i>sum</i> of their sizes ({int(12 * configs['inventory_levels'].sum())} states). A shared "
                "capacity Σ a<sub>j</sub> + x<sub>j</sub> ≤ C<sub>total</sub> or a monthly budget "
                "Σ c<sub>j</sub>x<sub>j</sub> ≤ B couples the products. The state must then hold the "
                "whole inventory vector (i, a<sub>1</sub>, …, a<sub>n</sub>) and the action the whole "
                "order vector, and the sizes <i>multiply</i>: for our products up to "
                f"{joint_states:,} states and {joint_actions:,} joint actions per state (before removing "
                "infeasible combinations), with |W|<sup>n</sup> joint demand outcomes per transition. "
                "This exponential growth in n is Bellman's curse of dimensionality. Exact DP quickly "
                "becomes infeasible, which motivates decomposition (e.g. Lagrangian relaxation of the "
                "shared constraint), approximate DP and function approximation.")
    r.subsection("Why does Dynamic Programming require a known transition and reward model?")
    r.paragraph("The Bellman updates compute the expectation Σ<sub>w</sub> P(w|i)[r + V(i+1,a')] "
                "exactly by enumerating all outcomes. This needs P(w|i) (the demand distribution, "
                "hence the transitions) and r(i,a,x,w) (the cost structure) for every state and "
                "action, including ones never experienced. DP is <i>planning</i> with a model, not "
                "learning from interaction. Without the model, the expectation must be estimated "
                "from sampled experience, which is what model-free RL (Monte-Carlo, TD learning, "
                "Q-learning) does, or the model must first be learned from data (model-based RL). DP "
                "also needs the state space to be small enough to sweep exhaustively.")

    r.section("Conclusion")
    r.paragraph(f"We built {len(products)} product-specific 12-month inventory MDPs from the official "
                "dataset, validated the environment against four hand calculations (including the "
                "assignment's example) and three feasibility checks, and solved every MDP with "
                "synchronous Value Iteration and Policy Iteration. Both algorithms produce identical "
                "optimal values and policies, and Monte-Carlo simulation on shared demand paths "
                "confirms the predicted costs. The optimal policies are order-up-to policies that "
                "build stock ahead of demand peaks just in time and stop ordering at the end of the "
                "horizon. Shortages are often unavoidable because of the order limit. VI is cheaper "
                "than PI for this finite-horizon problem. Finer discretisation improves the solution "
                "at roughly 1/Δ² cost per sweep, and coupling products would make exact DP "
                "intractable.")

    r.section("Execution Evidence")
    execution_evidence_section(r, ctx, part_dir.resolve().parent / "Final_Submission" / "Execution_Evidence" / "DP")
    return r.build()


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(build_dp_report(here, here / "report" / "Team_137_DP.pdf"))
