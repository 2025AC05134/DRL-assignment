"""Inventory dataset preparation and product-specific MDP configuration (Part 2).

Column mapping (the official CSV does not use the PDF's column names):
    Product          -> ProductName
    Quantity Ordered -> OrderItemQuantity
    Cost per Unit    -> ProductStandardCost   (the per-unit purchase *cost*;
                        ``PerUnitPrice`` is a selling price, see README/report)
    month            -> calendar month of OrderDate (format DD-Mon-YY)

Aggregation: demand d_i = total quantity ordered in calendar month i (records
from all years pooled into one representative year); unit cost c_i = mean
unit cost of the records in month i.

Missing values:
    * demand of a month without any order record -> 0 (no demand was observed)
    * cost of such a month -> the product's mean unit cost over observed
      months (the purchase cost does not vanish just because nobody ordered)
    * rows with an unparsable date / non-numeric quantity or cost are dropped
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import (DEFAULT_DELTA, HOLDING_RATE, SHORTAGE_MULTIPLIER,  # noqa: F401
                           number_of_products)

COLUMN_MAP = {"ProductName": "product", "OrderItemQuantity": "quantity",
              "ProductStandardCost": "unit_cost", "OrderDate": "order_date"}
DATE_FORMAT = "%d-%b-%y"
MONTHS = np.arange(1, 13)


def round_to_multiple(value: float, step: int) -> int:
    """Round half-up to the nearest multiple of ``step`` (avoids banker's rounding)."""
    return int(math.floor(value / step + 0.5)) * step


def floor_to_multiple(value: float, step: int) -> int:
    return int(math.floor(value / step + 1e-9)) * step


def load_inventory_records(csv_path: str | Path) -> pd.DataFrame:
    """Load, rename and clean the order records."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Inventory dataset not found at {csv_path}.")
    raw = pd.read_csv(csv_path)
    missing = [column for column in COLUMN_MAP if column not in raw.columns]
    if missing:
        raise ValueError(f"Inventory dataset is missing required columns: {missing}")
    records = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)
    records["product"] = records["product"].astype("string").str.strip()
    records["quantity"] = pd.to_numeric(records["quantity"], errors="coerce")
    records["unit_cost"] = pd.to_numeric(records["unit_cost"], errors="coerce")
    records["order_date"] = pd.to_datetime(records["order_date"], format=DATE_FORMAT,
                                           errors="coerce")
    valid = (records["product"].notna() & records["order_date"].notna()
             & (records["quantity"] >= 0))
    cleaned = records[valid].copy()
    cleaned["month"] = cleaned["order_date"].dt.month
    cleaned.attrs["rows_read"] = len(raw)
    cleaned.attrs["rows_dropped"] = int((~valid).sum())
    cleaned.attrs["missing_cost_rows"] = int(cleaned["unit_cost"].isna().sum())
    return cleaned.reset_index(drop=True)


def select_products(records: pd.DataFrame, n_products: int) -> list[str]:
    """Pick ``n_products`` distinct products with the (already seeded) global RNG.

    Products are sorted first so the draw depends only on the seed and the
    dataset, not on file row order.
    """
    candidates = np.array(sorted(records["product"].unique()))
    if n_products > len(candidates):
        raise ValueError("Not enough distinct products in the dataset")
    return [str(p) for p in np.random.choice(candidates, size=n_products, replace=False)]


def monthly_profile(records: pd.DataFrame, product: str) -> pd.DataFrame:
    """12-row table of observed + filled monthly demand and unit cost."""
    rows = records[records["product"] == product]
    if rows.empty:
        raise ValueError(f"No records for product {product!r}")
    grouped = rows.groupby("month").agg(observed_demand=("quantity", "sum"),
                                        observed_cost=("unit_cost", "mean"),
                                        n_records=("quantity", "size"))
    profile = grouped.reindex(MONTHS)
    profile.index.name = "month"
    profile["n_records"] = profile["n_records"].fillna(0).astype(int)
    profile["demand"] = profile["observed_demand"].fillna(0.0)
    if profile["observed_cost"].notna().sum() == 0:
        raise ValueError(f"Product {product!r} has no usable unit cost")
    profile["unit_cost"] = profile["observed_cost"].fillna(profile["observed_cost"].mean())
    profile["demand_filled"] = profile["observed_demand"].isna()
    profile["cost_filled"] = profile["observed_cost"].isna()
    return profile.reset_index()


@dataclass(frozen=True)
class ProductConfig:
    """All parameters of one product's finite-horizon inventory MDP."""

    product: str
    delta: int
    capacity: int
    max_order: int
    initial_inventory: int
    nominal_demand: tuple[int, ...]      # d_i rounded to multiples of delta (12 values)
    unit_cost: tuple[float, ...]         # c_i (12 values)
    raw_max_demand: float
    raw_avg_demand: float
    holding_rate: float = HOLDING_RATE
    shortage_multiplier: float = SHORTAGE_MULTIPLIER

    def holding_cost(self, month: int) -> float:
        return self.holding_rate * self.unit_cost[month - 1]

    def shortage_cost(self, month: int) -> float:
        return self.shortage_multiplier * self.unit_cost[month - 1]

    def with_shortage_multiplier(self, multiplier: float) -> "ProductConfig":
        return replace(self, shortage_multiplier=multiplier)

    def as_row(self) -> dict:
        return {"product": self.product, "delta": self.delta, "capacity_C": self.capacity,
                "max_order_Xmax": self.max_order, "initial_inventory": self.initial_inventory,
                "raw_max_monthly_demand": self.raw_max_demand,
                "raw_avg_monthly_demand": round(self.raw_avg_demand, 3),
                "inventory_levels": self.capacity // self.delta + 1,
                "shortage_multiplier": self.shortage_multiplier}


def build_product_config(product: str, demand: np.ndarray, unit_cost: np.ndarray,
                         delta: int = DEFAULT_DELTA) -> ProductConfig:
    """Apply the assignment's parameter rules, shrinking delta if a bound becomes 0."""
    demand = np.asarray(demand, dtype=float)
    unit_cost = np.asarray(unit_cost, dtype=float)
    if demand.shape != (12,) or unit_cost.shape != (12,):
        raise ValueError("demand and unit_cost must contain 12 monthly values")
    if (demand < 0).any() or (unit_cost <= 0).any():
        raise ValueError("demand must be >= 0 and unit cost > 0")
    max_demand, avg_demand = float(demand.max()), float(demand.mean())
    raw_capacity = 2 * max_demand
    raw_max_order = math.ceil(0.75 * avg_demand)
    for step in range(delta, 0, -1):
        capacity = floor_to_multiple(raw_capacity, step)
        max_order = floor_to_multiple(raw_max_order, step)
        if capacity > 0 and max_order > 0:
            break
    else:
        raise ValueError(f"{product!r}: capacity or max order is zero even with delta = 1")
    initial = min(round_to_multiple(0.5 * avg_demand, step), capacity)
    return ProductConfig(product=product, delta=step, capacity=capacity, max_order=max_order,
                         initial_inventory=initial,
                         nominal_demand=tuple(round_to_multiple(d, step) for d in demand),
                         unit_cost=tuple(float(c) for c in unit_cost),
                         raw_max_demand=max_demand, raw_avg_demand=avg_demand)
