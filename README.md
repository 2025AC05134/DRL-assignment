# BITS WILP – Deep Reinforcement Learning – Lab Assignment 1 (Team 137)

Complete, reproducible implementation of both mandatory parts:

| Part | Topic | Notebook | Report |
|---|---|---|---|
| 1 (6 marks) | Multi-Armed Bandit – adaptive credit-card fraud investigation | `Part_1_MAB/mab_main.ipynb` | `Final_Submission/Team_137_MAB.pdf` |
| 2 (6 marks) | Dynamic Programming – inventory management with VI and PI | `Part_2_DP/dp_main.ipynb` | `Final_Submission/Team_137_DP.pdf` |

Every number in the reports is read from CSV/JSON files written by the notebooks. Nothing is typed in by hand.

## Group-specific configuration (G = 137)

| Quantity | Formula | Value |
|---|---|---|
| Seeds | `random.seed(G)`, `numpy.random.seed(G)` | 137 |
| MAB amount clusters L | (G mod 3) + 3 | 5 (quantile bins) |
| DP products n | (G mod 3) + 2 | 4 |
| MAB run seeds | env `G·1000 + r`, policy `G·1000 + 500 + r` | r = 0..4 |
| DP simulation seeds | `G·100 + product index` | 1,000 trajectories per product |

All parameters live in **`common/config.py`** (single source of truth, standard library only).

## Project structure

```
DRL_Lab_Assignment_1/
├── README.md, requirements.txt, requirements-dev.txt, run_all.sh, pytest.ini
├── common/            config.py (parameters), run_context.py (execution header), report_utils.py (PDF builder)
├── data/              fraud_dataset.csv, inventory_dataset.csv   (NOT committed – BITS-restricted, fraud file has PII)
├── Part_1_MAB/        mab_data, mab_environment (CardFraud), mab_algorithms, mab_experiments,
│                      mab_visualizations, mab_report, mab_main.ipynb, results/, plots/, report/
├── Part_2_DP/         dp_data, inventory_environment, dp_core, value_iteration, policy_iteration,
│                      dp_experiments, dp_visualizations, dp_report, dp_main.ipynb, results/, plots/, report/
├── tests/             23 unit tests (environment maths, hand-worked examples, VI ≡ PI ≡ backward induction, ...)
├── tools/             build_notebooks.py (notebook source, so the notebooks stay reviewable)
└── Final_Submission/  Team_137_MAB.pdf, Team_137_DP.pdf, Notebook_HTML/, Execution_Evidence/{MAB,DP}/
```

## How to run

1. Download both datasets from the official links **with your BITS e-mail** and save them as
   `data/fraud_dataset.csv` and `data/inventory_dataset.csv`.
2. Either open a notebook and **Run All**, or rebuild everything headlessly:

```bash
python -m venv .venv && source .venv/bin/activate      # or: uv venv
pip install -r requirements-dev.txt
bash run_all.sh            # tests -> notebooks -> PDFs -> Final_Submission/
```

Notebook layout (both parts):

* **Cell 0 – mandatory execution header**: timestamp, Virtual Machine ID, team, seed and configuration. It uses
  only the standard library, so it runs even before anything is installed.
* **0. Prerequisites**: installs only the *missing* packages from `requirements.txt` into the kernel's own Python,
  then prints the library versions. Restart the kernel once if something was installed.
* **1. Setup** onwards: the assignment tasks. The last cell builds the PDF report.

Runtime: the whole `run_all.sh` pipeline (tests + both notebooks + PDFs + HTML) takes about 70 s on a laptop.

## Assumptions and design decisions (also documented in the reports)

* **UCB formula**: implemented exactly as printed in the PDF, `Q + c·sqrt(ln t / N)`, with c = 2 and c = 1.
* **Fraud data**: only `amt, category, is_fraud` are read (`usecols`), so PII is never loaded. The two downloaded
  fraud files were byte-identical (same SHA-1), so only one is used.
* **Inventory column mapping** (the CSV does not use the PDF names): `Product → ProductName`,
  `Quantity Ordered → OrderItemQuantity`, `Cost per Unit → ProductStandardCost` (a cost, unlike `PerUnitPrice`,
  which is a selling price). To switch, change one constant: `COLUMN_MAP` in `Part_2_DP/dp_data.py`.
* **Monthly aggregation**: records from all years are pooled per calendar month. A month with no record gets
  **demand 0** (nothing observed, nothing invented) and the product's **mean unit cost**.
* **Rounding**: C and Xmax are rounded down, initial inventory and demand half-up to the nearest multiple. Δ is
  reduced from 10 until C and Xmax are positive (two of the four products need Δ = 3 and Δ = 9).
* **Tie-breaking**: MAB uses uniform random tie-breaking. DP picks the smallest order among optimal actions, in
  both VI and PI.
* **Supplementary MAB experiment** (clearly labelled, *not* the required configuration): the best arm has only
  20 transactions, all of them fraud (μ = 1), which flatters Greedy. A re-run on arms with ≥ 30 transactions
  shows the rare-reward failure of Greedy that the assignment asks us to discuss.

## Prayogshala checklist (still to be done by the team)

The submitted results were produced by a **local** run, which is *not* equivalent to Prayogshala execution.

1. Upload the whole `DRL_Lab_Assignment_1/` folder (without `.venv/`) plus the two datasets to Prayogshala.
2. Open `Part_1_MAB/mab_main.ipynb` and choose **Run All**: cell 0 prints the timestamp and the VM ID,
   Section 0 installs what is missing, and the last cell rebuilds the PDF.
3. Take timestamped screenshots of: cell 0 (header and VM ID), the comparison table, both plots, and the
   final "Report written to" cell. Save them as PNG in `Final_Submission/Execution_Evidence/MAB/`.
4. Repeat for `Part_2_DP/dp_main.ipynb` and save the screenshots in `Final_Submission/Execution_Evidence/DP/`.
5. Re-run the last cell of each notebook (or `bash run_all.sh`). The screenshots and the Prayogshala VM ID are
   then embedded automatically in the "Execution Evidence" section of each PDF, replacing the PENDING note.
6. Copy the two refreshed PDFs from `Part_*/report/` to `Final_Submission/` (`run_all.sh` does this for you).

## Verification performed

* 23/23 unit tests pass. They cover the incremental update, tie-breaking, the initial sweep, UCB without
  division by zero, empty-arm removal, the four hand-worked DP examples (including the PDF's −8,460),
  feasibility, merged probabilities, vectorised vs scalar model equality, VI = PI = exact backward induction,
  and Monte-Carlo cost ≈ −V*(1, a0).
* Re-running the pipeline reproduces every result CSV byte for byte.
