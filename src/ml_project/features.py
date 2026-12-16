"""Candidate generation + ranker features for any 'predict order T from orders < T' population.

population: user_id, target_order_id, target_order_number, target_dow, target_hour
history:    user-product table whose reference_order_number == target_order_number
Only orders with order_number < target_order_number are ever used as features.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import load_baskets_long
from .recommender import top_k_per_user

LAGS = {1: 1.0, 2: 0.7, 3: 0.5}
HIST_COLS = [
    "user_id",
    "product_id",
    "purchase_count",
    "reorder_count",
    "orders_since_last_purchase",
    "first_purchase_order_number",
    "last_purchase_order_number",
]
ORDER_DTYPES = {
    "order_id": "int32",
    "user_id": "int32",
    "eval_set": "category",
    "order_number": "int16",
    "order_dow": "int8",
    "order_hour_of_day": "int8",
}


def _read_orders(raw_dir):
    return pd.read_csv(
        Path(raw_dir) / "orders.csv", usecols=list(ORDER_DTYPES), dtype=ORDER_DTYPES
    )


def load_target_meta(raw_dir, eval_set="train") -> pd.DataFrame:
    o = _read_orders(raw_dir)
    t = o.loc[o["eval_set"].eq(eval_set)].rename(
        columns={
            "order_id": "target_order_id",
            "order_number": "target_order_number",
            "order_dow": "target_dow",
            "order_hour_of_day": "target_hour",
        }
    )
    return t[
        [
            "user_id",
            "target_order_id",
            "target_order_number",
            "target_dow",
            "target_hour",
        ]
    ].reset_index(drop=True)


def load_train_labels(raw_dir, population) -> pd.DataFrame:
    lines = pd.read_csv(
        Path(raw_dir) / "order_products__train.csv",
        usecols=["order_id", "product_id"],
        dtype={"order_id": "int32", "product_id": "int32"},
    )
    m = lines.merge(
        population[["user_id", "target_order_id"]],
        left_on="order_id",
        right_on="target_order_id",
        how="inner",
    )
    return m[["user_id", "product_id"]].drop_duplicates(ignore_index=True)


def repurchase_event_features(raw_dir, population) -> pd.DataFrame:
    """orders_last_3/5, same_dow/hour_rate, typical_cart_position from orders BEFORE the target."""
    raw_dir = Path(raw_dir)
    o = _read_orders(raw_dir)
    prior = o.loc[
        o["eval_set"].eq("prior"),
        ["order_id", "user_id", "order_number", "order_dow", "order_hour_of_day"],
    ].merge(
        population[["user_id", "target_order_number", "target_dow", "target_hour"]],
        on="user_id",
        how="inner",
        validate="many_to_one",
    )
    prior = prior.loc[prior["order_number"] < prior["target_order_number"]]
    keep = prior["order_id"].to_numpy()

    parts = []
    for chunk in pd.read_csv(
        raw_dir / "order_products__prior.csv",
        usecols=["order_id", "product_id", "add_to_cart_order"],
        dtype={
            "order_id": "int32",
            "product_id": "int32",
            "add_to_cart_order": "int16",
        },
        chunksize=2_000_000,
    ):
        sel = chunk[chunk["order_id"].isin(keep)]
        if len(sel):
            parts.append(sel)
    ev = pd.concat(parts, ignore_index=True).merge(
        prior, on="order_id", how="inner", validate="many_to_one"
    )
    gap = (
        ev["target_order_number"] - ev["order_number"]
    )  # 1 = order right before target
    ev["in3"] = (gap <= 3).astype("int8")
    ev["in5"] = (gap <= 5).astype("int8")
    ev["same_dow"] = (ev["order_dow"] == ev["target_dow"]).astype("int8")
    ev["same_hour"] = (ev["order_hour_of_day"] == ev["target_hour"]).astype("int8")
    return ev.groupby(["user_id", "product_id"], as_index=False).agg(
        orders_last_3=("in3", "sum"),
        orders_last_5=("in5", "sum"),
        same_dow_rate=("same_dow", "mean"),
        same_hour_rate=("same_hour", "mean"),
        typical_cart_position=("add_to_cart_order", "median"),
    )


def association_scores(
    processed_dir,
    rules,
    population,
    lags=LAGS,
    per_antecedent=30,
    shrink=20,
    batch=10_000,
) -> pd.DataFrame:
    """Weighted, shrunk-lift score from the user's last orders -> user_id, product_id, assoc_score."""
    r = rules[["antecedent_id", "consequent_id", "pair_count", "lift"]].copy()
    r["shrunk_lift"] = r["pair_count"] / (r["pair_count"] / r["lift"] + shrink)
    top = (
        r.sort_values(["antecedent_id", "shrunk_lift"], ascending=[True, False])
        .groupby("antecedent_id", sort=False)
        .head(per_antecedent)[["antecedent_id", "consequent_id", "shrunk_lift"]]
    )
    keys = population[["user_id", "target_order_number"]]
    wanted = pd.concat(
        [
            keys.assign(order_number=keys["target_order_number"] - lag, w=wt).drop(
                columns="target_order_number"
            )
            for lag, wt in lags.items()
        ]
    )
    wanted = wanted[wanted["order_number"] >= 1]
    b = load_baskets_long(processed_dir, wanted)
    ante = b.groupby(["user_id", "product_id"], as_index=False)["w"].max()

    users = ante["user_id"].unique()
    outs = []
    for s in range(0, len(users), batch):
        sub = ante[ante["user_id"].isin(users[s : s + batch])]
        m = sub.merge(top, left_on="product_id", right_on="antecedent_id")
        m["s"] = m["w"] * m["shrunk_lift"]
        outs.append(m.groupby(["user_id", "consequent_id"], as_index=False)["s"].sum())
    out = pd.concat(outs, ignore_index=True)
    return out.rename(columns={"consequent_id": "product_id", "s": "assoc_score"})


def build_candidates(history, als_recs, assoc, n_rep=100, n_als=50, n_assoc=50):
    """Repurchase top-n_rep (needs score_exp_decay) + ALS top-n_als + unseen association top-n_assoc."""
    rep = top_k_per_user(history, "score_exp_decay", n_rep)[["user_id", "product_id"]]
    als_c = als_recs.loc[als_recs["rank"] < n_als, ["user_id", "product_id"]]
    seen = history[["user_id", "product_id"]].assign(seen=1)
    a = assoc.merge(seen, on=["user_id", "product_id"], how="left")
    a = a.loc[a["seen"].isna()].drop(columns="seen")
    assoc_c = top_k_per_user(a, "assoc_score", n_assoc)[["user_id", "product_id"]]
    return pd.concat([rep, als_c, assoc_c], ignore_index=True).drop_duplicates(
        ignore_index=True
    )


def als_pair_scores(model, u_index, p_index, df, chunk=500_000):
    u = pd.Index(u_index).get_indexer(df["user_id"].to_numpy())
    p = pd.Index(p_index).get_indexer(df["product_id"].to_numpy())
    uf, itf = np.asarray(model.user_factors), np.asarray(model.item_factors)
    out = np.full(len(df), np.nan, dtype="float32")
    ok = np.flatnonzero((u >= 0) & (p >= 0))
    for s in range(0, len(ok), chunk):
        i = ok[s : s + chunk]
        out[i] = np.einsum("ij,ij->i", uf[u[i]], itf[p[i]])
    return out


def _gap_features(history):
    n = history["purchase_count"]
    gap = (
        history["last_purchase_order_number"] - history["first_purchase_order_number"]
    ) / (n - 1).where(n > 1)
    out = history[["user_id", "product_id"]].copy()
    out["avg_purchase_gap"] = gap
    out["due_ratio"] = history["orders_since_last_purchase"] / gap
    return out


def _user_features(history):
    u = history.groupby("user_id").agg(
        user_n_orders=("reference_order_number", "first"),
        user_n_items=("product_id", "size"),
        user_purchases=("purchase_count", "sum"),
        user_reorders=("reorder_count", "sum"),
    )
    u["user_n_orders"] = u["user_n_orders"] - 1
    u["user_reorder_ratio"] = u["user_reorders"] / u["user_purchases"]
    u["user_avg_basket"] = u["user_purchases"] / u["user_n_orders"]
    return u.drop(columns=["user_reorders", "user_purchases"]).reset_index()


def _product_features(full_history):
    p = full_history.groupby("product_id").agg(
        prod_buyers=("user_id", "size"),
        prod_purchases=("purchase_count", "sum"),
        prod_reorders=("reorder_count", "sum"),
    )
    p["prod_reorder_rate"] = p["prod_reorders"] / p["prod_purchases"]
    return p.drop(columns="prod_reorders").reset_index()


def _user_aisle_share(history, products):
    h = history[["user_id", "product_id", "purchase_count"]].merge(
        products[["product_id", "aisle_id"]], on="product_id"
    )
    ua = h.groupby(["user_id", "aisle_id"], as_index=False)["purchase_count"].sum()
    ua["user_aisle_share"] = ua["purchase_count"] / ua.groupby("user_id")[
        "purchase_count"
    ].transform("sum")
    return ua.drop(columns="purchase_count")


def build_feature_table(
    cands,
    history,
    full_history,
    products,
    repurchase,
    als_model,
    u_index,
    p_index,
    assoc,
    labels=None,
) -> pd.DataFrame:
    m2o = "many_to_one"
    c = cands.merge(
        history[HIST_COLS], on=["user_id", "product_id"], how="left", validate=m2o
    )
    c["seen"] = c["purchase_count"].notna().astype("int8")
    c[["purchase_count", "reorder_count"]] = c[
        ["purchase_count", "reorder_count"]
    ].fillna(0)
    c = c.merge(
        _gap_features(history), on=["user_id", "product_id"], how="left", validate=m2o
    )
    c = c.merge(repurchase, on=["user_id", "product_id"], how="left", validate=m2o)
    zero = ["orders_last_3", "orders_last_5", "same_dow_rate", "same_hour_rate"]
    c[zero] = c[zero].fillna(0)

    c = (
        c.merge(_user_features(history), on="user_id", how="left", validate=m2o)
        .merge(
            _product_features(full_history), on="product_id", how="left", validate=m2o
        )
        .merge(
            products[["product_id", "aisle_id", "department_id"]],
            on="product_id",
            how="left",
            validate=m2o,
        )
        .merge(
            _user_aisle_share(history, products),
            on=["user_id", "aisle_id"],
            how="left",
            validate=m2o,
        )
    )
    c["user_aisle_share"] = c["user_aisle_share"].fillna(0)

    c["als_score"] = als_pair_scores(als_model, u_index, p_index, c)
    c = c.merge(assoc, on=["user_id", "product_id"], how="left", validate=m2o)
    c["assoc_score"] = c["assoc_score"].fillna(0)

    if labels is not None:
        c = c.merge(
            labels.assign(label=1),
            on=["user_id", "product_id"],
            how="left",
            validate=m2o,
        )
        c["label"] = c["label"].fillna(0).astype("int8")

    for col in c.select_dtypes("float64").columns:
        c[col] = c[col].astype("float32")
    c["aisle_id"] = c["aisle_id"].astype(
        pd.CategoricalDtype(np.sort(products["aisle_id"].unique()))
    )
    c["department_id"] = c["department_id"].astype(
        pd.CategoricalDtype(np.sort(products["department_id"].unique()))
    )
    return c
