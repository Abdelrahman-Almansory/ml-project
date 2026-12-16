import numpy as np
import pandas as pd
from scipy import sparse


def top_k_per_user(df: pd.DataFrame, score_col: str, k: int) -> pd.DataFrame:
    """Highest-score-first top-k per user; ties broken by product_id."""
    out = (
        df.sort_values(
            ["user_id", score_col, "product_id"], ascending=[True, False, True]
        )
        .groupby("user_id", sort=False)
        .head(k)
        .copy()
    )
    out["rank"] = out.groupby("user_id", sort=False).cumcount()
    return out[["user_id", "product_id", "rank"]]


def add_baseline_scores(history: pd.DataFrame, decay: float = 0.85) -> pd.DataFrame:
    """Add personalised scores built only from the user's pre-target history."""
    cnt = history["purchase_count"].to_numpy().astype("float64")
    osl = history["orders_since_last_purchase"].to_numpy().astype("float64")  # >= 1
    return history.assign(
        score_frequency=cnt - osl / 1000.0,  # frequency, recency breaks ties
        score_recency_weighted=cnt / osl,
        score_exp_decay=cnt * decay**osl,
    )


def popularity_recs(users: np.ndarray, popularity: pd.Series, k: int) -> pd.DataFrame:
    """Same global top-k for every user."""
    top = popularity.nlargest(k).index.to_numpy()
    n = len(users)
    return pd.DataFrame(
        {
            "user_id": np.repeat(users, k),
            "product_id": np.tile(top, n),
            "rank": np.tile(np.arange(k), n),
        }
    )


# ---- ALS + new-item baselines + basket-size cutoffs (add `from scipy import sparse` at the top)


def fit_als(full_history, factors=64, regularization=0.05, iterations=15, seed=42):
    import implicit

    u_codes, u_index = pd.factorize(full_history["user_id"])
    p_codes, p_index = pd.factorize(full_history["product_id"])
    u_index, p_index = np.asarray(u_index), np.asarray(p_index)
    conf = (1 + 10 * np.log1p(full_history["purchase_count"].to_numpy())).astype(
        "float32"
    )
    UI = sparse.csr_matrix(
        (conf, (u_codes, p_codes)), shape=(len(u_index), len(p_index))
    )
    model = implicit.als.AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=seed,
    )
    model.fit(UI)
    return model, UI, u_index, p_index


def als_recommend_unseen(model, UI, u_index, p_index, users, n=50):
    rows = pd.Index(u_index).get_indexer(np.asarray(users))
    if (rows < 0).any():
        raise ValueError("Some users are missing from the ALS fit")
    ids, _ = model.recommend(rows, UI[rows], N=n, filter_already_liked_items=True)
    return pd.DataFrame(
        {
            "user_id": np.repeat(u_index[rows], n),
            "product_id": p_index[ids.ravel()],
            "rank": np.tile(np.arange(n), len(rows)),
        }
    )


def popularity_unseen_recs(users, history, popularity, k=20, pool=200):
    top = popularity.nlargest(pool)
    cand = pd.MultiIndex.from_product(
        [np.asarray(users), top.index.to_numpy()], names=["user_id", "product_id"]
    ).to_frame(index=False)
    seen = history[["user_id", "product_id"]].assign(seen=1)
    cand = cand.merge(seen, on=["user_id", "product_id"], how="left")
    cand = cand[cand["seen"].isna()].drop(columns="seen")
    cand["pop"] = cand["product_id"].map(top)
    return top_k_per_user(cand, "pop", k)


def rank_candidates(df, p_col, max_items=40):
    d = df[["user_id", "product_id", p_col]].sort_values(
        ["user_id", p_col], ascending=[True, False]
    )
    d["rank"] = d.groupby("user_id", sort=False).cumcount()
    return d[d["rank"] < max_items].reset_index(drop=True)


def select_threshold(d, p_col, thr, min_items=1):
    keep = (d[p_col] >= thr) | (d["rank"] < min_items)
    return d.loc[keep, ["user_id", "product_id", "rank"]]


def select_expected_f1(d, p_col, alpha=1.0):
    """Per user, pick the k that maximises 2*sum(p_topk) / (k + alpha*sum(p_all))."""
    tot = d.groupby("user_id")[p_col].transform("sum") * alpha
    tp = d.groupby("user_id")[p_col].cumsum()
    ef1 = 2 * tp / (d["rank"] + 1 + tot)
    best = d.assign(ef1=ef1).groupby("user_id")["ef1"].idxmax()
    k_star = d.loc[best.to_numpy(), ["user_id", "rank"]].rename(
        columns={"rank": "k_star"}
    )
    d2 = d.merge(k_star, on="user_id")
    return d2.loc[d2["rank"] <= d2["k_star"], ["user_id", "product_id", "rank"]]
