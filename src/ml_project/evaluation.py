"""Top-K metrics, computed in a vectorised way over all users at once."""

import numpy as np
import pandas as pd


def evaluate_recommendations(recs, targets, ks=(5, 10, 20), name=None) -> pd.Series:
    """
    recs:    user_id, product_id, rank (0 = best), unique product per user
    targets: user_id, product_id  (true next basket)
    Users with no recommendations score 0 (the denominator is all target users).
    """
    targets = targets[["user_id", "product_id"]].drop_duplicates()
    target_sizes = targets.groupby("user_id").size()
    users = target_sizes.index
    n_target = target_sizes.to_numpy()

    hits = recs.merge(targets, on=["user_id", "product_id"], how="inner")
    cum_idcg = np.cumsum(1.0 / np.log2(np.arange(max(ks)) + 2))

    out = {}
    for k in ks:
        h = hits[hits["rank"] < k]
        n_hit = h.groupby("user_id").size().reindex(users, fill_value=0).to_numpy()
        gains = 1.0 / np.log2(h["rank"].to_numpy() + 2)
        dcg = (
            pd.Series(gains, index=h["user_id"].to_numpy())
            .groupby(level=0)
            .sum()
            .reindex(users, fill_value=0.0)
            .to_numpy()
        )
        idcg = cum_idcg[np.minimum(n_target, k) - 1]
        out[f"precision@{k}"] = (n_hit / k).mean()
        out[f"recall@{k}"] = (n_hit / n_target).mean()
        out[f"f1@{k}"] = (2 * n_hit / (k + n_target)).mean()
        out[f"ndcg@{k}"] = (dcg / idcg).mean()
        out[f"hitrate@{k}"] = (n_hit > 0).mean()
    return pd.Series(out, name=name)


def basket_f1(recs, targets) -> float:
    """Mean per-user F1 between variable-size recommended baskets and the true baskets."""
    t = targets[["user_id", "product_id"]].drop_duplicates()
    n_true = t.groupby("user_id").size()
    n_rec = recs.groupby("user_id").size().reindex(n_true.index, fill_value=0)
    hits = (
        recs[["user_id", "product_id"]]
        .drop_duplicates()
        .merge(t, on=["user_id", "product_id"])
        .groupby("user_id")
        .size()
        .reindex(n_true.index, fill_value=0)
    )
    return float((2 * hits / (n_rec + n_true)).mean())
