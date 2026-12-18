# Instacart Next-Basket Recommendation: Association Rules + ALS + Ranking

Can we predict what a shopper puts in their next basket? This project combines **association rule mining** ("what goes together") with a **collaborative-filtering recommender** ("what this person likes") and a **LightGBM ranker** that blends both with the customer's own purchase habits.

Dataset: [Instacart Market Basket Analysis](https://www.kaggle.com/c/instacart-market-basket-analysis) (3.2M prior orders, 206k customers, 49k products).

## Key Findings

- **Habit dominates.** 58.5% of the items in a customer's next basket were bought before; 41.5% are new.
- **Recency + frequency is a strong baseline.** An exponential-decay score finds about 34% of the basket in its top 10 (hit rate 86%), versus about 7% for global popularity.
- **Association rules alone are weak predictors.** They mostly rediscover popular items. Their value is interpretability (aisle/department level) and a small feature signal.
- **New items need a recommender.** On unseen items only, recall@10 goes popularity 4.3% → ALS 5.4% → hybrid ranker 6.3%.
- **The hybrid ranker gives a modest, consistent lift.** NDCG@10 0.409 → 0.431, precision@10 28.7% → 30.2%.
- **Negative result:** tripling the number of new-item candidates raised candidate recall from 19.5% to 34% but did not improve top-10 quality. Ranking, not retrieval, is the bottleneck.
- **Biggest practical win: variable basket size.** Choosing the basket size per customer lifts F1 from 0.283 to 0.318 (+12%).

### Final results (held-out real `train` orders)

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 |
|---|---|---|---|---|
| Popularity | 0.072 | 0.070 | 0.098 | 0.459 |
| Exp-decay baseline | 0.287 | 0.341 | 0.409 | 0.862 |
| LightGBM lambdarank | 0.302 | 0.356 | 0.431 | 0.874 |
| LightGBM binary | 0.302 | 0.357 | 0.432 | 0.874 |

New items only (recall@10): popularity 0.043, ALS 0.054, hybrid ranker 0.063.

| Basket selection | F1 |
|---|---|
| Fixed top-10 | 0.283 |
| Global probability threshold (0.15) | 0.309 |
| Expected-F1 selection (alpha 1.5) | 0.318 |

## Methodology

### 1. Data preparation
- Joins orders, order lines, products, aisles and departments with integrity checks (duplicates, missing values, unknown products).
- `transactions`: one row per order with its product list and basket size.
- `user_history`: one row per user and product (purchase count, reorder count, first/last purchase order, orders since last purchase).
- Two history versions to avoid leakage:
  - **Validation:** target = each user's last prior order; history = earlier orders only.
  - **Final:** history = all prior orders; target = the real `train` order.

### 2. Baselines
Popularity, popularity restricted to unseen items, purchase frequency, recency-weighted frequency, and exponential decay (`count × 0.85^(orders since last purchase)`), which was the best.

### 3. Association rules
- Binary order × product matrix; pair counts via sparse `X.T @ X` on the 3,000 most frequent products.
- Filters: at least 200 co-occurrences and lift ≥ 1. Metrics: support, confidence, lift.
- Also mined at aisle and department level for interpretation.
- As a model feature: shrunk lift `pair_count / (expected_count + 20)`, summed over items from the user's last 3 orders (weights 1.0, 0.7, 0.5).

### 4. Recommender (implicit ALS)
- 64 factors, regularization 0.05, 15 iterations.
- Confidence = `1 + 10 × log(1 + purchase count)`.
- Used for unseen-item recommendations and as an `als_score` feature.

### 5. Candidate generation (~137 per customer)
Top 100 by exp-decay + top 50 ALS unseen + top 50 association unseen. Candidate recall: 0.668 overall, 0.196 for new items.

### 6. Features (~25)
- **Habit:** purchase/reorder counts, orders since last purchase, orders in last 3 and 5, average purchase gap, due ratio.
- **Timing/position:** same day-of-week rate, same hour rate, typical cart position.
- **User:** number of orders and items, reorder ratio, average basket size.
- **Product:** buyers, purchases, reorder rate, aisle, department.
- **Taste/association:** user's aisle share, ALS score, association score, seen-before flag.

### 7. Ranker
LightGBM with a lambdarank objective (main model) and a binary classifier (probabilities for basket-size selection). User-level split: 65% train / 10% validation / 25% holdout; early stopping on validation.

### 8. Evaluation
- Top-K (K = 5, 10, 20): precision, recall, F1, NDCG, hit rate.
- New-item evaluation: same metrics on target items the user never bought before.
- Candidate recall as the ranker's ceiling.
- Variable-size basket F1: fixed top-10 vs threshold vs expected-F1, with the setting chosen on validation users and reported on holdout users.

### Leakage controls
- Features only use orders before the target order; the final run asserts history ends exactly one order before the `train` order.
- Window features were recounted by hand for sample users and matched.
- Validation and final results agree, so validation numbers were not overfit.

## Project Structure

```
ml-project/
├── data/
│   ├── raw/instacart/         # original Kaggle CSVs (not tracked)
│   └── processed/             # generated CSVs (not tracked)
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_association_rules.ipynb
│   ├── 04_recommendation_system.ipynb
│   └── 05_evaluation.ipynb
├── src/ml_project/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── association.py
│   ├── recommender.py
│   ├── features.py
│   └── evaluation.py
├── reports/                   # result tables
├── basket_demo.py             # interactive basket demo
└── pyproject.toml / uv.lock   # dependencies (managed with uv)
```

## Getting Started

1. Download the Instacart dataset from Kaggle and place the CSVs in `data/raw/instacart/`.
2. Create an environment and install dependencies:
   ```bash
   uv sync
   ```
3. Run the notebooks in order: `02` → `03` → `04` → `05`. (`01` is optional EDA.)

### Reproducing the results

| Notebook | Reads | Writes |
|---|---|---|
| `02_data_preprocessing` | raw CSVs | `transactions.csv`, `user_history.csv`, `user_history_validation.csv`, `validation_cutoffs.csv`, `products.csv` |
| `03_association_rules` | `transactions.csv`, `products.csv`, `validation_cutoffs.csv` | `rules_products_val.csv`, `rules_aisles_val.csv`, `rules_departments_val.csv` |
| `04_recommendation_system` | processed files + validation rules | `reports/baseline_results.csv`, `new_item_results.csv`, `ranker_results.csv`, `ranker_new_item_results.csv` |
| `05_evaluation` | all prior orders, raw `train` orders | `rules_products_final.csv`, `als_items.npz`, `reports/final_*.csv` |

Memory notes: `05_evaluation` has a `FINAL_FRAC` setting (default 0.4 of the train users) that controls how many users the ranker uses. Lower it (for example 0.25) if you run out of memory. ALS and the rules always use all users. Set `RUN_BASKET_CUTOFF = False` to skip the basket-size experiment.

## Data Dictionary (`data/processed/`)

- **`transactions.csv`**: one row per order. `order_id`, `user_id`, `eval_set` (`prior` or `train`), `order_number`, `order_dow`, `order_hour_of_day`, `days_since_prior_order`, `basket_size`, `product_ids` (space-separated product IDs in cart order).
- **`user_history.csv`**: one row per user and product, built from all prior orders. `purchase_count`, `reorder_count`, `first_purchase_order_number`, `last_purchase_order_number`, `reference_order_number` (the order being predicted), `orders_since_last_purchase` (1 = bought in the order right before the target).
- **`user_history_validation.csv`**: same columns, but only orders before each user's validation target.
- **`validation_cutoffs.csv`**: one row per validation user. `validation_order_id`, `user_id`, `validation_order_number`.
- **`products.csv`**: `product_id`, `product_name`, `aisle_id`, `aisle`, `department_id`, `department`.
- **`rules_*.csv`**: association rules. `antecedent_id`, `consequent_id`, `pair_count`, `support`, `confidence`, `lift`.
- **`als_items.npz`**: ALS item factors and their product IDs (used by the demo).

## Basket Demo

After running `05_evaluation.ipynb` (which saves the rules and ALS item factors), try the interactive demo:

```bash
python basket_demo.py
```

Search for products to build a basket, type `go`, and get two lists: **bought together** (association rules) and **similar taste** (ALS).

## Limitations

- Association rules only cover the 3,000 most frequent products and single-item antecedents (A → B).
- Gains over habit-based baselines are modest; repeat purchases dominate this dataset.
- New-item prediction remains hard: even the hybrid ranker reaches about 6% recall@10 on unseen items.
- The final run used 40% of train users for the ranker (ALS and rules used all users).

## Tech Stack

Python, pandas, NumPy, SciPy (sparse matrices), implicit (ALS), LightGBM.

## Author

Abdelrahman Ayman Al-Mansory