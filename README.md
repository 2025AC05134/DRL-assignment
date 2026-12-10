# BITS WILP – Deep Reinforcement Learning – Lab Assignment 1 (Team 137)

Complete, reproducible implementation of both parts of the assignment:

| Part | Topic | Notebook | PDF report |
|---|---|---|---|
| 1 (6 marks) | Multi-Armed Bandit – adaptive credit-card fraud investigation | `Part_1_MAB/mab_main.ipynb` | `Final_Submission/Team_137_MAB.pdf` |
| 2 (6 marks) | Dynamic Programming – inventory management with Value & Policy Iteration | `Part_2_DP/dp_main.ipynb` | `Final_Submission/Team_137_DP.pdf` |

Every number in the reports is read from CSV/JSON files written by the notebooks. Nothing is typed in by hand.

---

## TL;DR (macOS / Linux)

```bash
git clone https://github.com/2025AC05134/DRL-assignment.git
cd DRL-assignment
# 1) put the two datasets into data/ (see Step 2 - they are NOT in the repo)
# 2) create an environment and install everything
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
# 3) run everything: tests -> both notebooks -> both PDFs
PYTHON=.venv/bin/python bash run_all.sh
```

Then open `Final_Submission/Team_137_MAB.pdf` and `Final_Submission/Team_137_DP.pdf`.

---

## Step 0 – Requirements

* **Python 3.10 or newer** (tested with 3.12). Check with `python3 --version` (Windows: `py --version`).
* **git**.
* About 200 MB of free disk space (the datasets are ~87 MB).
* A **BITS Google account** to download the datasets.

## Step 1 – Clone the repository

```bash
git clone https://github.com/2025AC05134/DRL-assignment.git
cd DRL-assignment
```

All commands below are run from this folder, the project root.

## Step 2 – Add the datasets (required, not included in the repo)

The datasets are restricted to BITS accounts, and the fraud file contains personal data, so they are **not**
committed. Download them **while logged in to Google with your BITS e-mail**:

| Dataset | Link | Downloaded as | Must be saved as |
|---|---|---|---|
| Credit-card fraud (Part 1) | https://drive.google.com/file/d/1BxeUHfHk9OH9fEFmenW78b5BPR2aJKia/view | `fraudDataset.csv` (~87 MB) | `data/fraud_dataset.csv` |
| Inventory (Part 2) | https://drive.google.com/file/d/1L2fjBAYANi2ctrNW5ScCB5eARNBT8Hwm/view | `InventoryDataset.csv` (~49 KB) | `data/inventory_dataset.csv` |

Click the download icon in Google Drive, then copy and rename the files.

**macOS / Linux** (assuming they landed in `~/Downloads`):

```bash
cp ~/Downloads/fraudDataset.csv     data/fraud_dataset.csv
cp ~/Downloads/InventoryDataset.csv data/inventory_dataset.csv
```

**Windows (PowerShell):**

```powershell
Copy-Item "$HOME\Downloads\fraudDataset.csv"     data\fraud_dataset.csv
Copy-Item "$HOME\Downloads\InventoryDataset.csv" data\inventory_dataset.csv
```

**Verify:** the first line of each file must contain these columns.

```bash
head -1 data/fraud_dataset.csv       # ... category, amt, ... is_fraud
head -1 data/inventory_dataset.csv   # CategoryName, ProductName, ..., OrderDate, OrderItemQuantity, ...
```

> The file names must match exactly (lower case, underscore). If the browser saved a file as
> `fraudDataset (1).csv`, rename it anyway.

## Step 3 – Create a Python environment and install the dependencies

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

* `requirements.txt` contains the libraries the code imports: numpy, pandas, matplotlib, seaborn, reportlab.
* `requirements-dev.txt` adds the tools for running notebooks headlessly and testing: jupyter, nbconvert,
  nbformat, ipykernel, pytest.
* Optional, faster: `uv venv && uv pip install -r requirements-dev.txt`.

## Step 4 – Run it

### Option A – one command (recommended for testing)

**macOS / Linux**

```bash
PYTHON=.venv/bin/python bash run_all.sh
```

**Windows**, using Git Bash (installed with Git for Windows):

```bash
PYTHON=.venv/Scripts/python.exe bash run_all.sh
```

or **Windows PowerShell** without bash:

```powershell
python -m pytest -q
python tools/build_notebooks.py
python -m nbconvert --to notebook --execute --inplace Part_1_MAB/mab_main.ipynb
python -m nbconvert --to notebook --execute --inplace Part_2_DP/dp_main.ipynb
Copy-Item Part_1_MAB/report/Team_137_MAB.pdf, Part_2_DP/report/Team_137_DP.pdf Final_Submission/
```

`run_all.sh` runs 23 unit tests, regenerates and executes both notebooks, rebuilds both PDFs, exports the
notebooks to HTML and copies everything into `Final_Submission/`. It takes about 1–2 minutes.

### Option B – interactively in Jupyter / VS Code

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
jupyter lab                        # or open the folder in VS Code
```

Open `Part_1_MAB/mab_main.ipynb` (then `Part_2_DP/dp_main.ipynb`). In VS Code, select the **`.venv`** kernel
(top right). Then use **Run All**. Notebook layout:

| Cell | Purpose |
|---|---|
| **Cell 0** | Mandatory execution header: timestamp, Virtual Machine ID, team, seed, configuration. Uses only the standard library, so it runs even before anything is installed. |
| **0. Prerequisites** | Installs only the *missing* packages from `requirements.txt` into the kernel's Python, then prints the library versions. If something was installed, restart the kernel once. |
| **1. Setup** onwards | The assignment tasks. The **last cell builds the PDF report**. |

> Always open the notebooks from inside the cloned folder structure. They import the modules next to them
> and from `../common/`, and read the data from `../data/`.

## Step 5 – Check your results

Outputs are written to:

| Folder | Content |
|---|---|
| `Part_1_MAB/results/`, `Part_2_DP/results/` | all experiment outputs as CSV, plus `execution_context.json` |
| `Part_1_MAB/plots/`, `Part_2_DP/plots/` | all figures as 300-dpi PNG |
| `Part_*/report/` and `Final_Submission/` | the two PDF reports |
| `Final_Submission/Notebook_HTML/` | executed notebooks as HTML (Option A only) |

Everything is seeded, so **with the official datasets and `TEAM_NUMBER = 137` you should get exactly these
numbers.** If yours differ, something is wrong with the data files.

**Part 1 – MAB:** 5 amount clusters, 14 categories, **69 valid arms** (arm 4 is empty).

| Configuration | Mean cumulative reward | Mean cumulative regret | Optimal-arm pulls |
|---|---|---|---|
| Random | 1,043.4 | 48,960.94 | 1.44 % |
| Greedy | 49,932.0 | 67.94 | 99.86 % |
| ε-Greedy ε = 0.01 | 49,452.2 | 547.82 | 98.90 % |
| ε-Greedy ε = 0.05 | 47,491.0 | 2,509.74 | 94.95 % |
| ε-Greedy ε = 0.10 | 45,031.6 | 4,969.30 | 90.00 % |
| UCB c = 2 | 47,192.0 | 2,808.33 | 94.34 % |
| UCB c = 1 | 49,246.0 | 754.44 | 98.48 % |

**Part 2 – DP:** the 4 selected products and their optimal initial-state values. VI always needs 13 sweeps,
and PI gives exactly the same values.

| Product | Δ | C | Xmax | a0 | V*(1, a0) | PI evaluation sweeps |
|---|---|---|---|---|---|---|
| EVGA 11G-P4-6696-KR | 3 | 90 | 3 | 3 | −36,915.97 | 34 |
| Corsair Dominator Platinum | 10 | 870 | 40 | 30 | −921,363.81 | 54 |
| Samsung MZ-V6P2T0BW | 10 | 270 | 10 | 10 | −2,432,729.89 | 32 |
| AMD 100-506061 | 9 | 207 | 9 | 9 | −163,654.05 | 32 |

Runtimes and the timestamp / machine ID will naturally differ on your machine.

## Running it for a different team number

All group-specific settings derive from one constant in **`common/config.py`**:

```python
TEAM_NUMBER = 137
```

Changing it changes the seeds, the number of amount clusters L = (G mod 3) + 3, the number of products
n = (G mod 3) + 2, which products are selected, and every result. Re-run Option A afterwards. The PDF file names
still say `Team_137` (they are set in the last notebook cell and in `run_all.sh`), and the text of the reports
interprets Team 137's results.

---

## Project structure

```
DRL-assignment/
├── README.md, requirements.txt, requirements-dev.txt, run_all.sh, pytest.ini, .gitignore
├── common/            config.py (all parameters), run_context.py (execution header), report_utils.py (PDF builder)
├── data/              put the two CSVs here (see data/README.md) - git-ignored
├── Part_1_MAB/        mab_data.py         dataset preparation, quantile clusters, arms, mu_k
│                      mab_environment.py  CardFraud environment: reset(), step(), incremental Q update
│                      mab_algorithms.py   Random, Greedy, epsilon-Greedy, UCB
│                      mab_experiments.py  runs, seeds, regret, comparison tables, CSV export
│                      mab_visualizations.py, mab_report.py, mab_main.ipynb, results/, plots/, report/
├── Part_2_DP/         dp_data.py          aggregation, missing values, product selection, C / Xmax / delta
│                      inventory_environment.py  reset(), step(), get_valid_actions(), model()
│                      dp_core.py, value_iteration.py, policy_iteration.py
│                      dp_experiments.py   hand-worked validation, simulation, shortage & delta studies
│                      dp_visualizations.py, dp_report.py, dp_main.ipynb, results/, plots/, report/
├── tests/             23 unit tests (pytest)
├── tools/             build_notebooks.py - the notebooks are generated from this file
└── Final_Submission/  Team_137_MAB.pdf, Team_137_DP.pdf, Notebook_HTML/, Execution_Evidence/{MAB,DP}/
```

> To change a notebook, edit `tools/build_notebooks.py` and run `python tools/build_notebooks.py`, which
> regenerates both notebooks. Direct edits to the `.ipynb` files are overwritten by `run_all.sh`.

## Group-specific configuration (G = 137)

| Quantity | Formula | Value |
|---|---|---|
| Seeds | `random.seed(G)`, `numpy.random.seed(G)` | 137 |
| MAB amount clusters L | (G mod 3) + 3 | 5 (quantile bins) |
| DP products n | (G mod 3) + 2 | 4 |
| MAB run seeds | environment `G·1000 + r`, policy `G·1000 + 500 + r` | r = 0..4 |
| DP simulation seeds | `G·100 + product index` | 1,000 trajectories per product |

## Assumptions and design decisions (also documented in the reports)

* **UCB formula:** implemented exactly as printed in the PDF, `Q + c·sqrt(ln t / N)`, with c = 2 and c = 1.
* **Fraud data:** only `amt, category, is_fraud` are read (`usecols`), so personal data is never loaded.
* **Inventory column mapping** (the CSV does not use the PDF's names): `Product → ProductName`,
  `Quantity Ordered → OrderItemQuantity`, `Cost per Unit → ProductStandardCost` (a cost, unlike
  `PerUnitPrice`, which is a selling price). To switch, change one constant: `COLUMN_MAP` in
  `Part_2_DP/dp_data.py`.
* **Monthly aggregation:** records from all years are pooled per calendar month. A month without records gets
  **demand 0** (nothing observed, nothing invented) and the product's **mean unit cost**.
* **Rounding:** C and Xmax are rounded down, initial inventory and demand half-up to the nearest multiple. Δ is
  reduced from 10 until C and Xmax are positive (two products need Δ = 3 and Δ = 9).
* **Tie-breaking:** MAB uses uniform random tie-breaking. DP picks the smallest order among optimal actions, in
  both VI and PI.
* **Supplementary MAB experiment** (labelled, not the required configuration): the best arm has only 20
  transactions, all of them fraud (μ = 1), which flatters Greedy. A re-run on arms with ≥ 30 transactions shows
  Greedy's rare-reward failure.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: Fraud dataset not found at .../data/fraud_dataset.csv` | Step 2: the files are missing or named differently (exact names: `fraud_dataset.csv`, `inventory_dataset.csv`). |
| `Missing data/fraud_dataset.csv - download it ...` from `run_all.sh` | Same as above. |
| `ModuleNotFoundError: No module named 'reportlab'` (or numpy / pandas) inside a notebook | The notebook is using a different Python than your `.venv`. Select the `.venv` kernel, or run the **0. Prerequisites** cell, then restart the kernel. |
| `run_all.sh` executes notebooks with the wrong Python | Always pass `PYTHON=...` pointing at your venv's Python. The script uses `python -m nbconvert` on purpose: `python -m jupyter nbconvert` can pick up another installation from `PATH`. |
| `No module named pip` in the Prerequisites cell | The cell runs `ensurepip` automatically. If that fails: `python -m ensurepip --upgrade`. |
| `ModuleNotFoundError: No module named 'common'` | Run from the cloned folder structure; notebooks must stay in `Part_1_MAB/` and `Part_2_DP/`. |
| `bash: command not found` on Windows | Use Git Bash, or the PowerShell commands in Option A. |
| Activate.ps1 "running scripts is disabled" (Windows) | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| Numbers differ from the "expected results" tables | Check that the datasets are the official ones (row counts: fraud 555,719, inventory 400) and that `TEAM_NUMBER` is 137. |

## Prayogshala checklist (for the submitting team)

The committed results come from a local run, which is *not* equivalent to the required Prayogshala run.

1. Upload the project folder (without `.venv/`) plus the two datasets to Prayogshala.
2. Open `Part_1_MAB/mab_main.ipynb` and choose **Run All**: cell 0 prints the timestamp and the VM ID,
   Section 0 installs what is missing, and the last cell rebuilds the PDF.
3. Take timestamped screenshots (cell 0 with the header and VM ID, the comparison table, both plots, the final
   cell). Save them as PNG in `Final_Submission/Execution_Evidence/MAB/`.
4. Repeat for `Part_2_DP/dp_main.ipynb`, saving the screenshots in `Final_Submission/Execution_Evidence/DP/`.
5. Re-run the last cell of each notebook (or `run_all.sh`). The screenshots and the Prayogshala VM ID are then
   embedded automatically in the "Execution Evidence" section of each PDF.

## Verification performed

* 23/23 unit tests pass. They cover the incremental update, tie-breaking, the initial sweep, UCB without
  division by zero, empty-arm removal, the four hand-worked DP examples (including the PDF's −8,460),
  feasibility, merged probabilities, vectorised vs scalar model equality, VI = PI = exact backward induction,
  and Monte-Carlo cost ≈ −V*(1, a0).
* Re-running the pipeline reproduces every result CSV byte for byte.
