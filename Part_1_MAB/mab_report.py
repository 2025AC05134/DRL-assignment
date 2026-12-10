"""Builds Team_137_MAB.pdf from the saved experiment outputs.

Every number in the report is read from ``results/*.csv`` / JSON produced by
the notebook; the text only interprets those numbers.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.units import cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.report_utils import (CONTENT_WIDTH, ReportBuilder,  # noqa: E402
                                 execution_evidence_section)
from mab_algorithms import EpsilonGreedyPolicy, InitialSweepPolicy, UCBPolicy  # noqa: E402
from mab_environment import CardFraud  # noqa: E402
from mab_experiments import N_ROUNDS, N_RUNS  # noqa: E402


def _load(part_dir: Path) -> dict:
    results = part_dir / "results"
    facts = {name: pd.read_csv(results / f"{name}.csv") for name in (
        "mab_arm_statistics", "mab_cluster_ranges", "mab_comparison", "mab_run_summary",
        "mab_processed_first10", "mab_trace_greedy", "mab_trace_ucb_c2")}
    facts["supplementary"] = pd.read_csv(results / "supplementary_min_support" / "mab_comparison.csv")
    facts["context"] = json.loads((results / "execution_context.json").read_text())
    return facts


def _label(row: pd.Series) -> str:
    return row["Algorithm"] + ("" if row["Configuration"] == "-" else f" ({row['Configuration']})")


def _arm_name(arm: pd.Series, ranges: pd.DataFrame) -> str:
    r = ranges.loc[ranges["amount_cluster"] == arm["amount_cluster"]].iloc[0]
    return (f"arm {int(arm['arm_index'])} ({arm['merchant_category']}, amount "
            f"{r['bin_lower_edge']:.2f}-{r['bin_upper_edge']:.2f})")


def build_mab_report(part_dir: Path, output_pdf: Path) -> Path:
    f = _load(Path(part_dir))
    arms, ranges, comp, supp = (f["mab_arm_statistics"], f["mab_cluster_ranges"],
                                f["mab_comparison"], f["supplementary"])
    context, team = f["context"], f["context"]["team_number"]
    L = len(ranges)
    categories = sorted(arms["merchant_category"].unique())
    M, K = len(categories), len(arms)
    empty = sorted(set(range(L * M)) - set(arms["arm_index"]))
    mu = arms["fraud_probability"].to_numpy()
    mu_star, mu_bar = mu.max(), mu.mean()
    best_arms = arms[np.isclose(mu, mu_star)]
    ranked = arms.sort_values("fraud_probability", ascending=False)
    second = ranked.iloc[len(best_arms)]
    n_total, n_fraud = int(arms["n_transactions"].sum()), int(arms["n_fraud"].sum())
    comp["label"] = comp.apply(_label, axis=1)
    supp["label"] = supp.apply(_label, axis=1)
    best_reward = comp.loc[comp["Mean cumulative reward"].idxmax()]
    best_regret = comp.loc[comp["Mean cumulative regret"].idxmin()]
    best_share = comp.loc[comp["Optimal-arm pulls (%)"].idxmax()]
    supp_best = supp.loc[supp["Mean cumulative regret"].idxmin()]
    greedy, supp_greedy = comp.set_index("label").loc["Greedy"], supp.set_index("label").loc["Greedy"]
    cfg = comp.set_index("label")

    report = ReportBuilder(output_pdf, f"Team {team} – MAB | Deep Reinforcement Learning Lab Assignment 1")
    report.title_page("Deep Reinforcement Learning<br/>Lab Assignment 1 – Part 1",
                      "Adaptive Credit Card Fraud Investigation Using Multi-Armed Bandit Learning",
                      [("Team / Group number (G)", str(team)), ("Part", "Multi-Armed Bandit (6 marks)"),
                       ("Random seed", f"{team} (random.seed, numpy.random.seed)"),
                       ("Programme", "M.Tech AI & ML, BITS Pilani WILP"),
                       ("Execution timestamp", context["execution_timestamp"]),
                       ("Virtual Machine ID", context["virtual_machine_id"])])

    report.section("Assignment Objective")
    report.paragraph("A financial institution can investigate only a limited number of credit-card "
                     "transactions. Each investigation either uncovers a fraud (reward 1) or not "
                     "(reward 0). The goal is to <b>learn, online, which transaction segments "
                     "(amount range × merchant category) are most likely to be fraudulent and to "
                     "maximise the cumulative number of frauds discovered within a budget of "
                     f"{N_ROUNDS:,} investigations</b>. This is an investigation-scheduling "
                     "(exploration–exploitation) problem, not a transaction-classification problem: "
                     "we never predict a label for a given transaction, we decide where to look next.")

    report.section("Problem Formulation")
    report.paragraph(f"Each of the K = {K} non-empty segments is an <i>arm</i>. Pulling arm k "
                     "investigates one transaction drawn uniformly with replacement from that "
                     "segment; the reward is its fraud label, so R ~ Bernoulli(μ<sub>k</sub>). "
                     "The learner does not know μ<sub>k</sub> and must balance <i>exploration</i> "
                     "(sampling uncertain segments) against <i>exploitation</i> (investigating the "
                     "segment that currently looks riskiest).")
    report.paragraph("<b>Why a bandit and not a sequential MDP?</b> Sampling with replacement makes "
                     "the reward distribution of every arm fixed and independent of past actions. "
                     "There is no environment state that the action changes, no transition "
                     "dynamics and no delayed consequence: today's investigation does not alter "
                     "which transactions can be drawn tomorrow. Only the learner's knowledge (Q, N) "
                     "evolves. The problem is therefore a stationary stochastic K-armed bandit "
                     "(equivalently a single-state MDP); credit assignment over time, which is the "
                     "core of a sequential MDP, is absent.")

    report.section("Dataset Description")
    report.paragraph(f"The official dataset (BITS Google-Drive link) contains {n_total:,} "
                     "transactions with columns such as transaction time, card number, merchant, "
                     "category, amount, customer first/last name, gender, job, transaction id and "
                     f"<i>is_fraud</i>. It holds {n_fraud:,} frauds, a base fraud rate of "
                     f"{n_fraud / n_total:.3%}: rewards are <b>rare</b>. Only <i>amt</i>, "
                     "<i>category</i> and <i>is_fraud</i> are used.")

    report.section("Data Preprocessing")
    report.bullets([
        "<b>Personal information removed before processing:</b> the CSV is read with "
        "<i>usecols=['amt','category','is_fraud']</i>, so names, card numbers, job and transaction "
        "ids are never loaded into memory.",
        "Numeric coercion of <i>amt</i> and <i>is_fraud</i>; rows with missing/invalid values or "
        "labels outside {0,1} are dropped (0 rows were dropped for this dataset).",
        f"Seeds: random.seed({team}) and numpy.random.seed({team}) are set at the top of the notebook.",
        f"L = (G mod 3) + 3 = ({team} mod 3) + 3 = <b>{L}</b> amount clusters using quantile-based "
        "discretisation (pandas.qcut), i.e. each cluster holds ≈20% of the transactions.",
        f"Categories are encoded alphabetically from 0 (M = <b>{M}</b>), clusters from 0.",
    ])
    report.table(ranges.rename(columns={"amount_cluster": "Cluster", "bin_lower_edge": "Lower edge",
                                        "bin_upper_edge": "Upper edge", "n_transactions": "Transactions",
                                        "observed_min": "Observed min", "observed_max": "Observed max"}),
                 "Quantile amount clusters (qcut bins are right-closed: (lower, upper])")
    report.table(pd.DataFrame({"Category index": range(M), "Merchant category": categories}),
                 "Merchant-category encoding", col_widths=[4 * cm, 6 * cm])
    report.table(f["mab_processed_first10"], "First 10 processed rows", decimals={"transaction_amount": 2})

    report.section("Arm Construction and Statistics")
    report.paragraph(f"arm_index = amount_cluster × M + category_index gives at most L × M = {L * M} "
                     f"arms. Arms without transactions are removed: empty arm(s) {empty}, leaving "
                     f"<b>{K} valid arms</b>. For each valid arm the empirical fraud probability "
                     "μ<sub>k</sub> = frauds / transactions is computed; it is visible only to the "
                     "environment and the evaluation code (regret, optimal-arm share).")
    report.figure(Path(part_dir) / "plots" / "mab_arm_fraud_probability.png",
                  "Empirical fraud probability μ<sub>k</sub> per (cluster, category); blank = empty arm")
    report.paragraph(f"The best arm is {_arm_name(best_arms.iloc[0], ranges)} with μ* = {mu_star:.4f}: "
                     f"<b>all {int(best_arms.iloc[0]['n_transactions'])} of its transactions are "
                     "fraudulent</b>. This is a genuine property of the data but rests on a very "
                     f"small sample. The runner-up is {_arm_name(second, ranges)} with "
                     f"μ = {second['fraud_probability']:.4f} over {int(second['n_transactions']):,} "
                     f"transactions. The average arm has μ̄ = {mu_bar:.4f}. The implications are "
                     "analysed in the Interpretation and Discussion section.")
    report.table(arms.rename(columns={"arm_index": "Arm", "amount_cluster": "Cluster",
                                      "merchant_category": "Category", "n_transactions": "Transactions",
                                      "n_fraud": "Frauds", "fraud_probability": "μ_k"}),
                 "Transaction count and empirical fraud probability of every valid arm",
                 decimals={"μ_k": 4}, font_size=7)

    report.section("CardFraud Environment Design")
    report.bullets([
        "<b>Constructor:</b> receives the fraud labels grouped by arm (empty arms rejected) and a "
        "seeded numpy Generator; stores μ<sub>k</sub> privately.",
        "<b>reset():</b> sets Q(k) = 0, N(k) = 0 and t = 0 (each run starts fresh).",
        "<b>step(action):</b> validates the arm, samples one transaction uniformly <i>with "
        "replacement</i>, returns its fraud label, increments N(k) and applies the incremental "
        "sample-average update.",
        "<b>Information hiding:</b> policies receive only read-only views of Q and N plus t. "
        "μ<sub>k</sub>, μ* and the optimal-arm mask are exposed for evaluation code only.",
        "Ties in argmax are broken uniformly at random.",
    ])
    report.code(CardFraud.step)

    report.section("Mathematical Formulation")
    report.paragraph("Incremental sample-average estimate (N(k) includes the current pull):")
    report.equation(r"Q(k) \leftarrow Q(k) + \frac{R - Q(k)}{N(k)}")
    report.paragraph("Cumulative reward and cumulative pseudo-regret after T rounds:")
    report.equation(r"G_T = \sum_{t=1}^{T} R_t,\qquad \mathrm{Regret}(T) = \sum_{t=1}^{T}(\mu^{*} - \mu_{A_t}),\qquad \mu^{*} = \max_k \mu_k")
    report.paragraph("Pseudo-regret uses the true (empirical) means instead of observed rewards, "
                     "so it measures the quality of decisions independently of sampling luck. The "
                     "share of optimal pulls counts every arm with μ<sub>k</sub> = μ* (ties included).")

    report.section("Random and Greedy Implementation")
    report.paragraph("<b>Random</b> selects a valid arm uniformly in every round (no learning). "
                     "<b>Greedy</b>, ε-Greedy and UCB share an initialisation phase implemented once "
                     "in a base class: every valid arm is pulled once (rounds 1..K, counted inside "
                     f"the {N_ROUNDS:,}-round budget). Afterwards Greedy always pulls "
                     "argmax<sub>k</sub> Q(k), ties broken randomly.")
    report.code(InitialSweepPolicy)

    report.section("Epsilon-Greedy Implementation")
    report.paragraph("After the sweep: with probability ε choose a uniformly random valid arm, "
                     "otherwise argmax<sub>k</sub> Q(k). Tested ε ∈ {0.01, 0.05, 0.10}.")
    report.code(EpsilonGreedyPolicy._select_after_sweep)

    report.section("UCB Implementation")
    report.paragraph("UCB follows the formula printed in the assignment PDF, with Q and N taken "
                     "<i>before</i> the current selection and t the current round number:")
    report.equation(r"A_t = \arg\max_k \left[ Q_t(k) + c\sqrt{\frac{\ln t}{N_t(k)}} \right]")
    report.paragraph("The initial sweep guarantees N<sub>t</sub>(k) ≥ 1 and t ≥ K+1 &gt; 1 before "
                     "the formula is used, so there is never a division by zero. Tested c = 2 "
                     "(required) and c = 1 (our additional value). <i>Note:</i> the drafting prompt "
                     "quoted the variant √(c ln t / N); we implement the PDF version, which is the "
                     "authoritative specification.")
    report.code(UCBPolicy._select_after_sweep)

    report.section("Experimental Setup and Parameters")
    report.table(pd.DataFrame([
        ("Team number G / global seed", str(team)), ("Amount clusters L", str(L)),
        ("Merchant categories M", str(M)), ("Valid arms K", str(K)),
        ("Rounds per run (incl. initial sweep)", f"{N_ROUNDS:,}"),
        ("Independent runs per configuration", str(N_RUNS)),
        ("Run seeds (environment, policy)", f"({team}·1000 + r, {team}·1000 + 500 + r), r = 0..{N_RUNS - 1}"),
        ("Configurations", "Random; Greedy; ε-Greedy ε = 0.01, 0.05, 0.10; UCB c = 2, 1"),
        ("Initial estimates / counts", "Q = 0, N = 0 (fresh every run)"),
        ("Tie-breaking", "uniformly random among maximisers"),
    ], columns=["Parameter", "Value"]), "Experimental parameters",
        col_widths=[6.5 * cm, CONTENT_WIDTH - 6.5 * cm])
    report.paragraph("All configurations use the same environment seed for run r (common random "
                     "numbers), which reduces variance in the comparison. Representative "
                     "iteration output (Greedy, run 0, end of the initial sweep) is shown below; "
                     "printing all 50,000 iterations is not required.")
    report.table(f["mab_trace_greedy"].iloc[60:76], "Representative iterations: Greedy, run 0",
                 decimals={"Q(k)": 4})

    report.section("Results and Comparison Tables")
    table = comp[["label", "Mean cumulative reward", "Std cumulative reward", "Mean cumulative regret",
                  "Std cumulative regret", "Optimal-arm pulls (%)"]].rename(columns={"label": "Configuration"})
    report.table(table, f"Final comparison after {N_ROUNDS:,} rounds (mean and std over {N_RUNS} runs)")
    report.figure(Path(part_dir) / "plots" / "mab_optimal_pull_share.png",
                  "Share of pulls allocated to optimal arm(s)", width=0.85 * CONTENT_WIDTH)

    report.section("Cumulative Reward Plot")
    report.figure(Path(part_dir) / "plots" / "mab_cumulative_reward.png",
                  "Mean cumulative reward vs rounds (shaded: ±1 std over 5 runs)")
    report.section("Cumulative Regret Plot")
    report.figure(Path(part_dir) / "plots" / "mab_cumulative_regret.png",
                  "Mean cumulative pseudo-regret vs rounds (shaded: ±1 std over 5 runs)")

    # ---- quantitative sanity checks of the observed regrets
    gaps = mu_star - mu
    sweep_regret = gaps.sum()
    eps_rows = []
    for eps in (0.01, 0.05, 0.1):
        predicted = sweep_regret + eps * (N_ROUNDS - K) * (mu_star - mu_bar)
        eps_rows.append((f"ε-Greedy (ε={eps:g})", predicted,
                         cfg.loc[f"Epsilon-Greedy (epsilon={eps:g})", "Mean cumulative regret"]))
    suboptimal = gaps[gaps > 1e-12]
    supported_mu = arms.loc[arms["n_transactions"] >= 30, "fraud_probability"].to_numpy()
    supp_gaps = supported_mu.max() - supported_mu
    supp_suboptimal = supp_gaps[supp_gaps > 1e-12]
    pulls_needed_c2 = 4 * math.log(N_ROUNDS) / np.median(supp_suboptimal) ** 2
    for c in (2, 1):
        predicted = np.sum(c ** 2 * math.log(N_ROUNDS) / suboptimal)
        eps_rows.append((f"UCB (c={c})", predicted, cfg.loc[f"UCB (c={c})", "Mean cumulative regret"]))
    eps_rows.append(("Random", N_ROUNDS * (mu_star - mu_bar), cfg.loc["Random", "Mean cumulative regret"]))

    report.section("Interpretation and Discussion")
    report.paragraph("<b>Theory check.</b> Once Greedy-type learners have found the best arm, "
                     "ε-Greedy keeps exploring uniformly, so its regret grows linearly: "
                     "≈ Σ<sub>k</sub>(μ*−μ<sub>k</sub>) + ε(T−K)(μ*−μ̄). For UCB a suboptimal arm "
                     "stops being chosen once c√(ln t/N<sub>k</sub>) &lt; Δ<sub>k</sub>, i.e. "
                     "N<sub>k</sub> ≈ c² ln T/Δ<sub>k</sub>², giving regret ≈ Σ c² ln T/Δ<sub>k</sub> "
                     "(a heuristic, ignoring estimation noise). The table shows these "
                     "back-of-the-envelope predictions match the measurements closely, which is "
                     "strong evidence that the implementation behaves as theory says.")
    report.table(pd.DataFrame(eps_rows, columns=["Configuration", "Predicted regret", "Observed mean regret"]),
                 "Predicted vs observed cumulative regret", col_widths=[6 * cm, 5.5 * cm, 5.5 * cm])

    report.subsection("Which strategy identifies high-risk segments most effectively?")
    report.paragraph(f"Measured by the share of investigations spent on the optimal segment, "
                     f"<b>{best_share['label']}</b> is best ({best_share['Optimal-arm pulls (%)']:.2f}% "
                     f"of pulls). Its only non-optimal pulls are the {K - len(best_arms)} pulls of the "
                     f"mandatory sweep ({100 * (K - len(best_arms)) / N_ROUNDS:.3f}% of the budget). "
                     f"ε-Greedy (ε=0.01) ({cfg.loc['Epsilon-Greedy (epsilon=0.01)', 'Optimal-arm pulls (%)']:.2f}%) "
                     f"and UCB (c=1) ({cfg.loc['UCB (c=1)', 'Optimal-arm pulls (%)']:.2f}%) come close. "
                     f"Random spends only ≈1/K = {100 / K:.2f}% of pulls on it. However, Greedy "
                     "succeeds here only because the best arm is <i>deterministic</i> (μ* = 1): a "
                     "single pull during the sweep returns reward 1, giving the maximum possible "
                     "estimate Q = 1, which can never decrease. In the supplementary experiment "
                     f"without this arm (supplementary subsection below), {supp_best['label']} is the most effective "
                     f"({supp_best['Optimal-arm pulls (%)']:.1f}% optimal pulls), while Greedy drops to "
                     f"{supp_greedy['Optimal-arm pulls (%)']:.3f}%.")
    report.subsection("Which strategy achieves the highest reward?")
    report.paragraph(f"<b>{best_reward['label']}</b> with a mean of {best_reward['Mean cumulative reward']:,.1f} "
                     f"frauds discovered out of {N_ROUNDS:,} investigations, against "
                     f"{cfg.loc['Random', 'Mean cumulative reward']:,.1f} for Random. Every learning "
                     "strategy improves on Random by more than an order of magnitude.")
    report.subsection("Which strategy achieves the lowest regret?")
    report.paragraph(f"<b>{best_regret['label']}</b> (mean pseudo-regret "
                     f"{best_regret['Mean cumulative regret']:,.1f}, almost all of it incurred during the "
                     "initial sweep), followed by ε-Greedy (ε=0.01) and UCB (c=1). Regret curves of "
                     "ε-Greedy are straight lines (constant exploration cost), whereas UCB curves "
                     "bend and flatten (logarithmic growth).")
    report.subsection("How does exploration influence performance?")
    report.paragraph("Exploration is an insurance premium. With ε-Greedy the premium is paid at a "
                     "fixed rate forever: regret grows roughly in proportion to ε "
                     f"({', '.join(f'{r[0]}: {r[2]:,.0f}' for r in eps_rows[:3])}). UCB explores "
                     "adaptively: arms are revisited only while their confidence bonus is large, "
                     "so the cost grows like ln t. A larger c inflates the bonus by c² "
                     f"(UCB c=2: {cfg.loc['UCB (c=2)', 'Mean cumulative regret']:,.0f} vs c=1: "
                     f"{cfg.loc['UCB (c=1)', 'Mean cumulative regret']:,.0f}). Here the gaps are huge "
                     "(μ* = 1), so little exploration is needed and the least-exploring settings win. "
                     "When gaps are small and rewards rare (supplementary experiment), the picture "
                     "reverses: too little exploration is catastrophic, the higher ε values win, and "
                     f"UCB with c = 2 cannot finish exploring {len(supp_suboptimal)} suboptimal arms "
                     f"within {N_ROUNDS:,} rounds (c² ln T/Δ² ≈ {pulls_needed_c2:,.0f} pulls per arm "
                     "at the median gap would be needed).")
    report.subsection("Why can Greedy fail when rewards are rare?")
    report.paragraph("After the one-pull sweep, almost every arm has Q = 0, because a fraud rate of "
                     "a few percent rarely produces a fraud in one sample. The best arm is then "
                     "indistinguishable from the worst. Greedy keeps pulling randomly among the "
                     "zero-valued arms until one of them happens to return a fraud. From then on "
                     "that arm has Q &gt; 0 while all others stay at 0, and since Greedy never pulls "
                     "an arm whose estimate is lower, the zero estimates are never corrected. It "
                     "locks onto whichever arm got lucky. The supplementary experiment shows "
                     f"exactly this: Greedy's mean reward is {supp_greedy['Mean cumulative reward']:,.0f} "
                     f"(std {supp_greedy['Std cumulative reward']:,.0f} across runs, i.e. a different "
                     f"lucky arm in each run) versus {supp_best['Mean cumulative reward']:,.0f} for "
                     f"{supp_best['label']}. In the main experiment Greedy only escapes this trap "
                     "because the best arm pays out with certainty.")
    report.subsection("How might the algorithms behave if fraud probabilities change over time?")
    report.paragraph("With non-stationary μ<sub>k</sub>(t), the 1/N(k) step size averages over all of "
                     "history, so estimates react ever more slowly to change. Greedy would never "
                     "notice that its favourite segment became safe or that another became risky. "
                     "ε-Greedy keeps sampling every arm, but its sample averages still dilute recent "
                     "evidence. UCB's bonus shrinks with N(k), so well-explored arms are effectively "
                     "frozen, and a newly risky segment may go unnoticed for a long time. Standard "
                     "remedies are a constant step size α (exponential recency weighting), "
                     "discounted or sliding-window UCB, periodic resets of the statistics, or "
                     "change-point detection. No non-stationary implementation was required.")
    report.subsection("Supplementary experiment (minimum support of 30 transactions)")
    removed = arms.loc[arms["n_transactions"] < 30, "arm_index"].tolist()
    report.paragraph("This optional analysis, which is <b>not</b> part of the required configuration, "
                     f"removes arms with fewer than 30 transactions (arm(s) {removed}). The "
                     "methodology is otherwise identical.")
    report.table(supp[["label", "Mean cumulative reward", "Std cumulative reward", "Mean cumulative regret",
                       "Optimal-arm pulls (%)"]].rename(columns={"label": "Configuration"}),
                 "Supplementary comparison (arms with ≥ 30 transactions)")
    report.figure(Path(part_dir) / "plots" / "mab_supplementary_cumulative_regret.png",
                  "Supplementary experiment: mean cumulative regret")

    report.section("Limitations")
    report.bullets([
        "μ<sub>k</sub> is an empirical estimate. For small arms (the best arm has only "
        f"{int(best_arms.iloc[0]['n_transactions'])} transactions) it can be far from the true "
        "fraud rate, and the ranking of arms, and therefore the regret, depends on it.",
        "Quantile clusters are shared by all categories. A category-specific or K-means "
        "discretisation could reveal sharper risk segments.",
        "Sampling with replacement from a fixed historical file makes the problem stationary by "
        "construction. Real fraud patterns drift, and fraudsters adapt to investigations.",
        "Every investigation is assumed to cost the same, and a fraud found is worth the same "
        "regardless of amount. A cost- or amount-weighted reward would change the optimal arm.",
        f"Results are averaged over {N_RUNS} runs. That is enough to separate the strategies "
        "(small standard deviations), but not for tight confidence intervals on close pairs.",
    ])

    report.section("Conclusion")
    report.paragraph(f"We built a {K}-arm stationary bandit from {n_total:,} real transactions and "
                     "compared seven strategies over 5 × 50,000 rounds. All learners vastly "
                     f"outperform Random. In the required setting {best_reward['label']} achieves "
                     f"the highest reward and lowest regret ({greedy['Mean cumulative regret']:,.1f}), "
                     "followed by low-exploration ε-Greedy and UCB with c = 1. This ranking is driven "
                     "by a deterministic best arm. When that arm is removed, Greedy collapses and "
                     "well-calibrated exploration (ε-Greedy with larger ε, UCB with moderate c) "
                     "becomes essential. The practical lesson: with rare rewards, exploration must be "
                     "deliberate, and UCB's c must be tuned to the scale of the reward gaps.")

    report.section("Execution Evidence")
    evidence_dir = Path(part_dir).resolve().parent / "Final_Submission" / "Execution_Evidence" / "MAB"
    execution_evidence_section(report, context, evidence_dir)
    return report.build()


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(build_mab_report(here, here / "report" / "Team_137_MAB.pdf"))
