"""Loaders for the processed Instacart CSVs."""

from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_DTYPES = {
    "user_id": "int32",
    "product_id": "int32",
    "purchase_count": "int32",
    "reorder_count": "int32",
    "first_purchase_order_number": "int16",
    "last_purchase_order_number": "int16",
    "reference_order_number": "int16",
    "orders_since_last_purchase": "int16",
}


def load_products(processed_dir) -> pd.DataFrame:
    return pd.read_csv(
        Path(processed_dir) / "products.csv",
        dtype={"product_id": "int32", "aisle_id": "int16", "department_id": "int8"},
    )


def load_cutoffs(processed_dir) -> pd.DataFrame:
    return pd.read_csv(
        Path(processed_dir) / "validation_cutoffs.csv",
        dtype={
            "validation_order_id": "int32",
            "user_id": "int32",
            "validation_order_number": "int16",
        },
    )


def load_user_history(processed_dir, validation: bool = True) -> pd.DataFrame:
    name = "user_history_validation.csv" if validation else "user_history.csv"
    return pd.read_csv(Path(processed_dir) / name, dtype=HISTORY_DTYPES)


def sample_users(user_ids, frac: float = 1.0, seed: int = 42) -> np.ndarray:
    """Sample by USER (never by row) so each user's history stays intact."""
    users = pd.Series(np.asarray(user_ids)).drop_duplicates()
    if frac >= 1.0:
        return users.to_numpy()
    return users.sample(frac=frac, random_state=seed).to_numpy()


def parse_product_ids(product_ids: pd.Series) -> np.ndarray:
    """Space-separated strings -> one flat int32 array (row order preserved)."""
    flat = " ".join(product_ids.tolist()).split()
    return np.array(flat).astype(np.int32)


def load_baskets_long(processed_dir, wanted: pd.DataFrame, chunksize: int = 500_000):
    """
    Return long-format (one row per order-product) baskets for the requested
    (user_id, order_number) pairs. Extra columns in `wanted` (e.g. 'role') are kept.
    """
    path = Path(processed_dir) / "transactions.csv"
    wanted = wanted.copy()
    wanted["user_id"] = wanted["user_id"].astype("int32")
    wanted["order_number"] = wanted["order_number"].astype("int16")

    parts = []
    reader = pd.read_csv(
        path,
        usecols=["order_id", "user_id", "order_number", "basket_size", "product_ids"],
        dtype={
            "order_id": "int32",
            "user_id": "int32",
            "order_number": "int16",
            "basket_size": "int16",
        },
        chunksize=chunksize,
    )
    for chunk in reader:
        m = chunk.merge(wanted, on=["user_id", "order_number"], how="inner")
        if m.empty:
            continue
        sizes = m["basket_size"].to_numpy()
        long = (
            m.drop(columns=["product_ids", "basket_size"])
            .iloc[np.repeat(np.arange(len(m)), sizes)]
            .reset_index(drop=True)
        )
        long["product_id"] = parse_product_ids(m["product_ids"])
        parts.append(long)
    return pd.concat(parts, ignore_index=True)
