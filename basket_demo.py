from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"

products = pd.read_csv(PROC / "products.csv", usecols=["product_id", "product_name"])
names = products.set_index("product_id")["product_name"]

rules = pd.read_csv(
    PROC / "rules_products_final.csv",
    usecols=["antecedent_id", "consequent_id", "pair_count", "confidence", "lift"],
)
# shrunk lift: stops rare items from looking better than they are
rules["score"] = rules["pair_count"] / (rules["pair_count"] / rules["lift"] + 20)

art = np.load(PROC / "als_items.npz")
factors, als_ids = art["factors"], art["product_ids"]
unit = factors / np.maximum(np.linalg.norm(factors, axis=1, keepdims=True), 1e-9)
position = {int(p): i for i, p in enumerate(als_ids)}


def associate(basket, n=10):
    """People who buy these also buy..."""
    r = rules[
        rules["antecedent_id"].isin(basket) & ~rules["consequent_id"].isin(basket)
    ]
    if r.empty:
        return pd.DataFrame()
    out = (
        r.groupby("consequent_id")
        .agg(score=("score", "sum"), confidence=("confidence", "max"))
        .sort_values("score", ascending=False)
        .head(n)
    )
    out["item"] = out.index.map(names)
    out["chance"] = (out["confidence"] * 100).round(1).astype(str) + "%"
    return out[["item", "chance"]].reset_index(drop=True)


def recommend(basket, n=10):
    """Items most similar in taste to the whole basket (from ALS)."""
    idx = [position[p] for p in basket if p in position]
    if not idx:
        return pd.DataFrame()
    sims = unit @ unit[idx].mean(axis=0)
    sims[idx] = -1
    top = np.argsort(-sims)[:n]
    return pd.DataFrame({"item": [names[int(als_ids[i])] for i in top]})


def search(text, limit=10):
    hits = products[
        products["product_name"].str.contains(text, case=False, regex=False)
    ]
    return hits.assign(L=hits["product_name"].str.len()).sort_values("L").head(limit)


def main():
    basket = []
    print("Type a product to search (e.g. 'banana'). Commands: go, clear, quit")
    while True:
        text = input(
            "\nBasket: " + (", ".join(names[p] for p in basket) or "(empty)") + "\n> "
        ).strip()
        if text == "quit":
            break
        if text == "clear":
            basket = []
            continue
        if text == "go":
            if not basket:
                print("Add something first.")
                continue
            print("\n=== Also bought together (association rules) ===")
            a = associate(basket)
            print(a.to_string() if len(a) else "No rules found for these items.")
            print("\n=== Similar taste (ALS recommendation) ===")
            r = recommend(basket)
            print(r.to_string() if len(r) else "Items not known to the model.")
            continue
        hits = search(text)
        if hits.empty:
            print("Nothing found.")
            continue
        for i, (_, row) in enumerate(hits.iterrows(), 1):
            print(f"  {i}. {row['product_name']}")
        pick = input("Add which number? (Enter to skip) ").strip()
        if pick.isdigit() and 1 <= int(pick) <= len(hits):
            basket.append(int(hits.iloc[int(pick) - 1]["product_id"]))


if __name__ == "__main__":
    main()
