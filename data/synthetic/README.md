# Synthetic CLV dataset (fashion e-commerce)

This folder contains a generator for a **synthetic** US fashion e-commerce dataset intended for **Customer Lifetime Value (CLV)** work: probabilistic (recency, frequency, monetary) and future machine learning (engagement, discounts, channel, time features).

## Run the generator

From the project root, after installing dependencies (`pip install -r requirements.txt`):

```bash
python data/synthetic/generate_dataset.py \
  --n-customers 2000 \
  --seed 7 \
  --out-dir data/synthetic/raw \
  --as-of 2026-01-15
```

- `--n-customers` — number of customers to simulate.
- `--seed` — single source of randomness (NumPy `Generator`); same args → same outputs.
- `--out-dir` — directory for the four CSVs (created if missing). For the default layout, use `data/synthetic/raw`.
- `--as-of` — optional **observation end** date `YYYY-MM-DD` (censoring / “today” for the study). If omitted, the script uses the current calendar date.

## Outputs (in `--out-dir`)

| File | Role |
|------|------|
| `customers.csv` | One row per customer: segment, signup, geo, acquisition, device. |
| `orders.csv` | One row per order: value, discount, channel, order date. |
| `order_items.csv` | Line items: product, category, brand, price, quantity. |
| `clickstream.csv` | Events: `view` / `cart` / `purchase` with timestamp, session, device, channel. |

## Key behavioral assumptions

- **Segments** — `high`, `medium`, and `low` with different purchase rates, spend levels, discount sensitivity, and browsing intensity.
- **High** — higher repeat order rate, higher spend, **low** discount usage; moderate pre-purchase browse.
- **Medium** — moderate purchase rate, **higher** discount usage, and **stronger** clickstream (more views/carts in the path to purchase, plus extra non-purchase sessions).
- **Low** — at most **1–2** orders, lower spend, low extra browsing; many customers are “one-and-done” or very light.
- **Referential integrity** — `order_id` and `customer_id` keys are consistent across `orders`, `order_items`, and the clickstream. For each order, there is a `purchase` event whose `product_id` appears on that order’s line items; non-purchase events in that session occur **before** the purchase timestamp.
- **Money** — Line totals sum to the **list (gross)** amount; `order_value + discount` matches that gross sum (within rounding). `order_value` is the paid amount after discount dollars.
- **Probabilistic CLV readiness** — Signup staggered before `--as-of`, varying frequency, gaps between orders, implicit churn (customers stop ordering), recency patterns, and observation-window length differences across customers.
- **ML-ready signals** — Channels, discounts, engagement from clickstream, device, geography, acquisition, segment label, and calendar/timestamp structure for feature engineering.

Modeling code (BG/NBD, Gamma-Gamma, churn/spend ML) belongs outside this generator; this package only builds the synthetic **data layer**.
