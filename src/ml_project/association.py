"""Association mining via sparse pair counts (step 2)."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .data_loader import parse_product_ids
from .recommender import top_k_per_user


def build_basket_matrix(
    processed_dir,
    product_ids,
    eval_sets=("prior",),
    exclude_order_ids=None,
    chunksize=500_000,
):
    """
    Binary CSR matrix (orders x products) built straight from transactions.csv.
    Columns follow the order of `product_ids`.
    """
    path = Path(processed_dir) / "transactions.csv"
    product_ids = np.asarray(product_ids)
    n_products = len(product_ids)
    lookup = np.full(int(product_ids.max()) + 1, -1, dtype=np.int32)
    lookup[product_ids] = np.arange(n_products, dtype=np.int32)
    exclude = None if exclude_order_ids is None else np.asarray(exclude_order_ids)

    blocks, kept_orders = [], []
    reader = pd.read_csv(
        path,
        usecols=["order_id", "eval_set", "basket_size", "product_ids"],
        dtype={"order_id": "int32", "basket_size": "int16"},
        chunksize=chunksize,
    )
    for chunk in reader:
        mask = chunk["eval_set"].isin(eval_sets)
        if exclude is not None:
            mask &= ~chunk["order_id"].isin(exclude)
        chunk = chunk[mask]
        if chunk.empty:
            continue
        sizes = chunk["basket_size"].to_numpy().astype(np.int64)
        cols = lookup[parse_product_ids(chunk["product_ids"])]
        if len(cols) != sizes.sum() or (cols < 0).any():
            raise ValueError("Basket parsing mismatch or unknown product id")
        indptr = np.concatenate([[0], np.cumsum(sizes)])
        blocks.append(
            sparse.csr_matrix(
                (np.ones(len(cols), dtype=np.int32), cols, indptr),
                shape=(len(chunk), n_products),
            )
        )
        kept_orders.append(chunk["order_id"].to_numpy())
    return sparse.vstack(blocks, format="csr"), np.concatenate(kept_orders)


def mine_pair_rules(
    X, item_ids, n_top=None, min_count=100, min_lift=1.0
) -> pd.DataFrame:
    """
    Directed rules A -> B from co-occurrence counts (X.T @ X).
    n_top: only consider the n most frequent items (keeps the matrix small).
    min_count: minimum number of orders containing both A and B.
    """
    n_orders = X.shape[0]
    item_ids = np.asarray(item_ids)
    item_counts = np.asarray(X.sum(axis=0)).ravel().astype(np.int64)

    if n_top is None or n_top >= X.shape[1]:
        cols = np.arange(X.shape[1])
    else:
        cols = np.sort(np.argsort(-item_counts)[:n_top])

    Xs = X[:, cols]
    C = (Xs.T.tocsr() @ Xs).tocoo()
    keep = (C.row != C.col) & (C.data >= min_count)
    a = cols[C.row[keep]]
    b = cols[C.col[keep]]
    pair_count = C.data[keep].astype(np.int64)

    confidence = pair_count / item_counts[a]
    lift = confidence * n_orders / item_counts[b]
    rules = pd.DataFrame(
        {
            "antecedent_id": item_ids[a],
            "consequent_id": item_ids[b],
            "pair_count": pair_count,
            "support": (pair_count / n_orders).astype("float32"),
            "confidence": confidence.astype("float32"),
            "lift": lift.astype("float32"),
        }
    )
    rules = rules[rules["lift"] >= min_lift]
    return rules.sort_values(
        ["antecedent_id", "confidence"], ascending=[True, False], ignore_index=True
    )


def aggregate_to_groups(X, group_of_column):
    """Collapse product columns into aisle/department columns (binary)."""
    group_ids, group_cols = np.unique(np.asarray(group_of_column), return_inverse=True)
    P = sparse.csr_matrix(
        (
            np.ones(len(group_cols), dtype=np.int32),
            (np.arange(len(group_cols)), group_cols),
        ),
        shape=(len(group_cols), len(group_ids)),
    )
    Xg = (X @ P).tocsr()
    Xg.data[:] = 1
    return Xg, group_ids


def add_names(rules: pd.DataFrame, id_to_name: pd.Series) -> pd.DataFrame:
    out = rules.copy()
    out.insert(1, "antecedent", out["antecedent_id"].map(id_to_name))
    out.insert(3, "consequent", out["consequent_id"].map(id_to_name))
    return out


def recommend_from_last_basket(
    last_basket, rules, k, score_col="confidence", per_antecedent=30
):
    """
    Score = max rule score from any item in the user's last basket.
    last_basket: user_id, product_id. Keeps only the best `per_antecedent` rules
    per item so the join stays small.
    """
    top = (
        rules.sort_values(["antecedent_id", score_col], ascending=[True, False])
        .groupby("antecedent_id", sort=False)
        .head(per_antecedent)[["antecedent_id", "consequent_id", score_col]]
    )
    m = last_basket.merge(
        top, left_on="product_id", right_on="antecedent_id", how="inner"
    )
    scores = (
        m.groupby(["user_id", "consequent_id"], as_index=False)[score_col]
        .max()
        .rename(columns={"consequent_id": "product_id"})
    )
    return top_k_per_user(scores, score_col, k)
