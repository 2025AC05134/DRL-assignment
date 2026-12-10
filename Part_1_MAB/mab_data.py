"""Dataset preparation and arm construction for the CardFraud bandit (Part 1).

Pipeline (assignment section "1. Dataset preparation"):
    1. Read ONLY ``amt``, ``category`` and ``is_fraud`` -> personal information
       (names, card numbers, addresses, DOB, ...) is never even loaded.
    2. Discretise ``amt`` into L = (G mod 3) + 3 quantile bins.
    3. Encode merchant categories alphabetically from zero (M categories).
    4. arm_index = amount_cluster * M + category_index.
    5. Drop empty arms and compute the empirical fraud rate mu_k per valid arm.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import number_of_amount_clusters  # noqa: F401  (re-exported for callers)

REQUIRED_COLUMNS = ("amt", "category", "is_fraud")
PROCESSED_COLUMNS = ("transaction_amount", "amount_cluster", "merchant_category",
                     "fraud_label", "arm_index")


@dataclass(frozen=True)
class ArmTable:
    """Everything the environment and the reports need to know about the arms."""

    processed: pd.DataFrame        # one row per transaction, PROCESSED_COLUMNS
    cluster_ranges: pd.DataFrame   # amount range of each quantile cluster
    categories: tuple[str, ...]    # category_index -> category name
    arm_stats: pd.DataFrame        # one row per VALID arm with mu_k
    n_clusters: int

    @property
    def n_categories(self) -> int:
        return len(self.categories)

    @property
    def n_valid_arms(self) -> int:
        return len(self.arm_stats)

    def arm_labels(self) -> dict[int, np.ndarray]:
        """Fraud labels grouped by arm; the environment samples from these."""
        grouped = self.processed.groupby("arm_index", sort=True)["fraud_label"]
        return {int(arm): labels.to_numpy(dtype=np.int8) for arm, labels in grouped}


def load_fraud_transactions(csv_path: str | Path) -> pd.DataFrame:
    """Load the three required columns, validate them and drop unusable rows."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Fraud dataset not found at {csv_path}. Download it from the official "
            "BITS Google-Drive link with your BITS e-mail and save it there.")
    header = pd.read_csv(csv_path, nrows=0).columns
    missing = [column for column in REQUIRED_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"Fraud dataset is missing required columns: {missing}")

    frame = pd.read_csv(csv_path, usecols=list(REQUIRED_COLUMNS))
    frame["amt"] = pd.to_numeric(frame["amt"], errors="coerce")
    frame["is_fraud"] = pd.to_numeric(frame["is_fraud"], errors="coerce")
    frame["category"] = frame["category"].astype("string").str.strip()
    cleaned = frame.dropna(subset=list(REQUIRED_COLUMNS))
    cleaned = cleaned[cleaned["is_fraud"].isin([0, 1]) & (cleaned["category"] != "")]
    cleaned = cleaned.astype({"is_fraud": "int8", "category": str})
    cleaned.attrs["rows_read"] = len(frame)
    cleaned.attrs["rows_dropped"] = len(frame) - len(cleaned)
    return cleaned.reset_index(drop=True)


def discretise_amounts(amounts: pd.Series, n_clusters: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Quantile-based discretisation of transaction amounts into ``n_clusters`` bins."""
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive")
    codes, edges = pd.qcut(amounts, q=n_clusters, labels=False, retbins=True, duplicates="drop")
    if len(edges) - 1 != n_clusters:
        raise ValueError(f"Only {len(edges) - 1} distinct quantile bins could be formed "
                         f"(requested {n_clusters}); amounts have too many ties.")
    codes = codes.to_numpy(dtype=np.int64)
    ranges = (pd.DataFrame({"amount_cluster": codes, "amt": amounts.to_numpy()})
              .groupby("amount_cluster")["amt"]
              .agg(n_transactions="size", observed_min="min", observed_max="max"))
    ranges.insert(0, "bin_lower_edge", edges[:-1])
    ranges.insert(1, "bin_upper_edge", edges[1:])
    return codes, ranges.reset_index()


def build_arm_table(transactions: pd.DataFrame, n_clusters: int) -> ArmTable:
    """Create processed columns, arm indices and per-arm empirical fraud rates."""
    cluster_codes, cluster_ranges = discretise_amounts(transactions["amt"], n_clusters)
    categories = tuple(sorted(transactions["category"].unique()))
    category_index = transactions["category"].map({name: i for i, name in enumerate(categories)})

    processed = pd.DataFrame({
        "transaction_amount": transactions["amt"].to_numpy(),
        "amount_cluster": cluster_codes,
        "merchant_category": transactions["category"].to_numpy(),
        "fraud_label": transactions["is_fraud"].to_numpy(dtype=np.int8),
    })
    processed["arm_index"] = cluster_codes * len(categories) + category_index.to_numpy()

    # groupby only produces rows for arms that actually contain transactions,
    # so empty arms are removed by construction.
    arm_stats = (processed.groupby("arm_index", sort=True)
                 .agg(amount_cluster=("amount_cluster", "first"),
                      merchant_category=("merchant_category", "first"),
                      n_transactions=("fraud_label", "size"),
                      n_fraud=("fraud_label", "sum"))
                 .reset_index())
    arm_stats["fraud_probability"] = arm_stats["n_fraud"] / arm_stats["n_transactions"]
    return ArmTable(processed=processed, cluster_ranges=cluster_ranges,
                    categories=categories, arm_stats=arm_stats, n_clusters=n_clusters)
