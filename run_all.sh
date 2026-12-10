#!/usr/bin/env bash
# Rebuild everything from scratch: tests -> notebooks (executed) -> PDFs -> Final_Submission.
# Usage (from the project root, inside an environment with requirements-dev.txt installed):
#   bash run_all.sh            # or: PYTHON=.venv/bin/python bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"

for dataset in data/fraud_dataset.csv data/inventory_dataset.csv; do
    [[ -f "$dataset" ]] || { echo "Missing $dataset - download it with your BITS e-mail (see README)"; exit 1; }
done

echo "== 1/4 unit tests"
"$PYTHON" -m pytest -q

echo "== 2/4 (re)generate notebooks"
"$PYTHON" tools/build_notebooks.py

echo "== 3/4 execute notebooks (also writes results/, plots/ and the PDF reports)"
# 'python -m nbconvert' (not 'python -m jupyter nbconvert') guarantees nbconvert and the kernel run
# in $PYTHON's environment instead of whichever jupyter-nbconvert happens to be first on PATH.
for notebook in Part_1_MAB/mab_main.ipynb Part_2_DP/dp_main.ipynb; do
    "$PYTHON" -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 "$notebook"
    "$PYTHON" -m nbconvert --to html "$notebook" --output-dir Final_Submission/Notebook_HTML
done

echo "== 4/4 assemble Final_Submission"
mkdir -p Final_Submission/Execution_Evidence/MAB Final_Submission/Execution_Evidence/DP
cp Part_1_MAB/report/Team_137_MAB.pdf Part_2_DP/report/Team_137_DP.pdf Final_Submission/
echo "Done. Reports are in Final_Submission/."
