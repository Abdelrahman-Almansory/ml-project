# Project Documentation

Technical documentation for the Instacart next-basket recommendation project. The README gives the overview and results; this file explains how each part works, what every file and column means, and the design decisions behind them.

## 1. Pipeline overview

```
raw CSVs ──► 02 preprocessing ──► processed CSVs
                                   │
                  ┌────────────────┴────────────────┐
                  ▼                                 ▼
        03 association rules               04 recommender + ranker
        (validation rules)                 (baselines, ALS, LightGBM,
                  │                         validation experiments)
                  └────────────────┬────────────────┘
                                   ▼
                          05 final evaluation
              (refit on all prior orders, score real `train` orders,
               basket-size selection, save demo artifacts)
                                   ▼
                            basket_demo.py
```

**Task.** For each customer, predict the products in their next order, using only earlier orders.

**Two evaluation setups** (this is what prevents leakage):

| Setup | Target order | History used | Used in |
|---|---|---|---|
| Validation | each user's last *prior* order | prior orders before it | notebooks 03, 04 |
| Final | the real `train` order | all prior orders | notebook 05 |

The 75,000 `test` users have no labels, so they are never scored.

## 2. Notebooks

| Notebook | Purpose | Main outputs |
|---|---|---|
| `01_data_understanding` | Exploration: file shapes, missing values (only `days_since_prior_order` for first orders), key uniqueness, joins on a 5-order sample, how baskets are built. | none |
| `02_data_preprocessing` | Validated joins, basket table, user-product history (final and validation versions), validation split. | `transactions.csv`, `user_history.csv`, `user_history_validation.csv`, `validation_cutoffs.csv`, `products.csv` |
| `03_association_rules` | Basket matrix from model-fitting orders (validation targets excluded), pair rules at product, aisle and department level. | `rules_products_val.csv`, `rules_aisles_val.csv`, `rules_departments_val.csv` |
| `04_recommendation_system` | Validation experiments: baselines, ceiling analysis, association baselines, ALS for new items, candidate-set diagnostics, LightGBM ranker. Exploratory, so results are reproduced in 05. | `reports/baseline_results.csv`, `new_item_results.csv`, `ranker_results.csv`, `ranker_new_item_results.csv` |
| `05_evaluation` | Final run: refit ALS and rules on all prior orders, build features for the real `train` orders, train the ranker, evaluate, choose basket size, save demo artifacts. | `reports/final_results.csv`, `final_new_item_results.csv`, `final_basket_f1.csv`, `rules_products_final.csv`, `als_items.npz` |

Run order: `02 → 03 → 04 → 05`. Notebook 04 needs the rules file from 03. Notebook 05 only needs the processed files from 02.

## 3. Data dictionary

### Raw (`data/raw/instacart/`)
Original Kaggle files: `orders`, `order_products__prior`, `order_products__train`, `products`, `aisles`, `departments`.

### Processed (`data/processed/`, not tracked by git)

**`transactions.csv`**: one row per order (3,346,083 rows).

| Column | Meaning |
|---|---|
| `order_id`, `user_id` | identifiers |
| `eval_set` | `prior` or `train` |
| `order_number` | the user's nth order (1 = first) |
| `order_dow`, `order_hour_of_day` | day of week (0-6) and hour (0-23) |
| `days_since_prior_order` | gap to the previous order (empty for first orders) |
| `basket_size` | number of products |
| `product_ids` | space-separated product IDs, in the order they were added to the cart |

**`user_history.csv`**: one row per user and product (13.3M rows), from **all** prior orders. Use for the final run only.

| Column | Meaning |
|---|---|
| `purchase_count` | number of orders containing the product |
| `reorder_count` | how many of those purchases were flagged as reorders |
| `first_purchase_order_number`, `last_purchase_order_number` | order numbers of first and last purchase |
| `reference_order_number` | the order being predicted (latest prior + 1) |
| `orders_since_last_purchase` | `reference - last_purchase`; 1 means bought in the order right before the target |

**`user_history_validation.csv`**: same columns (7.9M rows), but built only from orders **before** each user's validation target, and `reference_order_number` is the validation order number.

**`validation_cutoffs.csv`**: one row per validation user (131,209): `validation_order_id`, `user_id`, `validation_order_number`.

**`products.csv`**: `product_id`, `product_name`, `aisle_id`, `aisle`, `department_id`, `department`.

**`rules_*.csv`**: association rules `A → B`: `antecedent_id`, `consequent_id`, `pair_count`, `support`, `confidence`, `lift` (aisle and department files use aisle or department IDs).

**`als_items.npz`**: `factors` (item embeddings, 64 dimensions) and `product_ids` (matching row order). Used by the demo.

## 4. Module reference (`src/ml_project/`)

### `data_loader.py`
| Function | What it does |
|---|---|
| `load_products(dir)`, `load_cutoffs(dir)` | load the CSVs with compact dtypes |
| `load_user_history(dir, validation=True)` | loads the validation or final history table |
| `sample_users(ids, frac, seed)` | samples by **user**, never by row, so histories stay intact |
| `parse_product_ids(series)` | turns the space-separated strings into one flat integer array |
| `load_baskets_long(dir, wanted)` | reads `transactions.csv` in chunks and returns long-format (order, product) rows for the requested `(user_id, order_number)` pairs; extra columns in `wanted` are kept |

### `association.py`
| Function | What it does |
|---|---|
| `build_basket_matrix(dir, product_ids, eval_sets, exclude_order_ids)` | builds a binary orders × products sparse matrix directly from `transactions.csv` |
| `mine_pair_rules(X, item_ids, n_top, min_count, min_lift)` | pair counts via `XᵀX`, then support, confidence and lift for every directed pair `A → B`. `n_top` limits to the most frequent items; `min_count` is the minimum co-occurrence (a minimum support expressed as a count) |
| `aggregate_to_groups(X, group_of_column)` | collapses product columns to aisles or departments |
| `add_names(rules, id_to_name)` | adds readable names for display |
| `recommend_from_last_basket(last_basket, rules, k, score_col)` | baseline: score = best rule score from any item in the user's last basket |

Formulas, with `N` orders: support = `count(A∧B)/N`; confidence = `count(A∧B)/count(A)`; lift = `confidence / (count(B)/N)`.

### `recommender.py`
| Function | What it does |
|---|---|
| `top_k_per_user(df, score_col, k)` | top-k per user, ties broken by product ID; returns `user_id, product_id, rank` |
| `add_baseline_scores(history, decay)` | adds `score_frequency`, `score_recency_weighted` (`count/orders_since`), `score_exp_decay` (`count × decay^orders_since`) |
| `popularity_recs`, `popularity_unseen_recs` | global popularity, with or without items the user already bought |
| `fit_als(history, ...)` | implicit ALS (64 factors, reg 0.05, 15 iterations); confidence = `1 + 10·log(1+purchase_count)` |
| `als_recommend_unseen(...)` | top-n ALS items the user has not bought |
| `rank_candidates(df, p_col, max_items=40)` | sorts candidates by predicted probability and caps each basket at 40 |
| `select_threshold(d, p_col, thr)` | keep items with probability above a global threshold (always at least 1) |
| `select_expected_f1(d, p_col, alpha)` | per user, pick the basket size `k` that maximises `2·Σp_topk / (k + α·Σp_all)` |

### `features.py`
| Function | What it does |
|---|---|
| `load_target_meta(raw_dir, eval_set)` | the population to predict: target order ID, number, day, hour |
| `load_train_labels(raw_dir, population)` | true next-basket items for the `train` orders |
| `repurchase_event_features(raw_dir, population)` | `orders_last_3/5`, `same_dow_rate`, `same_hour_rate`, `typical_cart_position`, using only orders before the target |
| `association_scores(dir, rules, population)` | weighted shrunk-lift score from the last 3 orders (weights 1.0, 0.7, 0.5; top 30 rules per item; shrinkage 20) |
| `build_candidates(history, als_recs, assoc)` | union of repurchase top 100, ALS top 50 unseen, association top 50 unseen |
| `als_pair_scores(model, ...)` | user-factor · item-factor score for any (user, product) pair |
| `build_feature_table(...)` | joins everything into one row per (user, candidate) with a `label` column |

### `evaluation.py`
| Function | What it does |
|---|---|
| `evaluate_recommendations(recs, targets, ks)` | precision, recall, F1, NDCG and hit rate at each K, averaged over **all** target users (users with no recommendations score 0) |
| `basket_f1(recs, targets)` | mean per-user F1 for variable-size baskets |

`preprocessing.py` and `__init__.py` are currently empty. The preprocessing logic lives in notebook 02.

## 5. Feature dictionary (ranker input)

| Group | Features |
|---|---|
| Habit | `purchase_count`, `reorder_count`, `orders_since_last_purchase`, `first_purchase_order_number`, `last_purchase_order_number`, `orders_last_3`, `orders_last_5`, `avg_purchase_gap`, `due_ratio` (orders since last ÷ average gap) |
| Timing and position | `same_dow_rate`, `same_hour_rate` (share of past purchases on the same weekday or hour as the target order), `typical_cart_position` |
| User | `user_n_orders`, `user_n_items`, `user_reorder_ratio`, `user_avg_basket` |
| Product | `prod_buyers`, `prod_purchases`, `prod_reorder_rate`, `aisle_id`, `department_id` |
| Taste and association | `user_aisle_share`, `als_score`, `assoc_score`, `seen` (bought before) |

Items the user never bought have empty history features (0 for counts; empty for gaps, handled natively by LightGBM).

## 6. Models and settings

| Component | Settings |
|---|---|
| Association rules | top 3,000 products, `min_count=200`, `min_lift=1.0` |
| ALS | 64 factors, regularization 0.05, 15 iterations, seed 42 |
| Ranker | LightGBM `LGBMRanker` (lambdarank), 63 leaves, learning rate 0.05, up to 1000 trees, early stopping 50 on validation NDCG |
| Probability model | `LGBMClassifier`, same settings, early stopping on AUC |
| Split | by user: 65% train, 10% validation, 25% holdout (seed 42) |
| Final run size | `FINAL_FRAC = 0.4` of the 131,209 train users for the ranker; ALS and rules use all users |

## 7. Evaluation methodology

- **Metrics:** precision, recall, F1, NDCG, hit rate at K = 5, 10, 20. NDCG's ideal ranking uses `min(basket size, K)`, so recall@10 cannot reach 1 for baskets above 10 items.
- **New-item evaluation:** the same metrics restricted to target items the user never bought before, and only unseen items are recommended.
- **Candidate recall:** share of target items that appear in the candidate set, which is the ranker's ceiling (0.668 overall, 0.196 for new items).
- **Basket size:** fixed top-10 vs a global probability threshold vs expected-F1 selection. The setting is chosen on the validation users and reported on the holdout users.
- **Leakage controls:** (1) validation history stops before the target; (2) the final run asserts that history ends exactly one order before the `train` order; (3) window features were recounted by hand for sample users and matched; (4) validation results and final results agree.

## 8. Design decisions

- **Direct pair counting instead of Apriori/FP-Growth.** `XᵀX` on a sparse matrix gives the same support, confidence and lift for pairs and scales to 3.2M orders. Only pair rules (`A → B`) are produced.
- **No minimum-confidence filter.** Rules are used as scores, and confidence favours popular items. The support-type filters are `n_top`, `min_count` and `min_lift`.
- **Shrunk lift** (`pair_count / (expected_count + 20)`) keeps rare pairs from dominating.
- **Candidate generation before ranking** keeps the ranker's table to about 137 rows per user.
- **Repurchase candidates dominate on purpose:** 58.5% of target items were bought before.
- **300 ALS candidates were tested and rejected:** candidate recall for new items rose from 0.195 to about 0.34 but top-10 quality did not improve.

## 9. Known limitations and notes from the code review

- Association rules cover only the 3,000 most frequent products and single-item antecedents.
- ALS is fit on all users, including the holdout users' pre-target history. This is consistent between training and holdout rows, but `als_score` may be slightly optimistic.
- Notebook 04 is exploratory. It contains diagnostics (candidate-depth experiments) and one cell with the previous binary-model numbers hardcoded for comparison. The final numbers come from notebook 05.
- `als_score` is defined in notebook 04 and again as `als_pair_scores` in `features.py`. Notebook 05 uses the module version.
- `recommender.py` still has a leftover comment (`add from scipy import sparse at the top`); the import is already there, so the comment can be deleted.
- `rank_candidates` caps baskets at 40 items.
- No test submission for the 75k `test` users is generated.
- There are no automated tests, and `tests/` does not exist.
- Dependencies are pinned through `uv.lock` (`uv sync`).

## 10. Reproducing the demo

1. Run notebook 05 end to end. It writes `rules_products_final.csv` and `als_items.npz`.
2. From the project root, run `python basket_demo.py`, or `uv run python basket_demo.py`.
3. Search for a product, pick a number, repeat, then type `go` to see "bought together" (rules) and "similar taste" (ALS).