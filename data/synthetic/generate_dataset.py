#!/usr/bin/env python3
"""
Synthetic US fashion e-commerce dataset for Customer Lifetime Value (CLV) experiments.

Produces customers, orders, order_items, and clickstream CSVs with referential integrity.
Uses a single NumPy Generator for reproducibility (no parallel RNG streams).
"""

from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Segment = Literal["high", "medium", "low"]

US_REGIONS = (
    "Northeast",
    "Midwest",
    "South",
    "West",
)

ACQUISITION_CHANNELS = (
    "paid_search",
    "organic_search",
    "social",
    "referral",
    "email",
    "affiliate",
)

DEVICE_PREFS = ("desktop", "mobile_web", "mobile_app")

ORDER_CHANNELS = ("web", "mobile_app", "mobile_web")

FASHION_CATEGORIES = (
    "dresses",
    "tops",
    "bottoms",
    "outerwear",
    "shoes",
    "accessories",
    "bags",
    "activewear",
)

BRANDS = (
    "Northline",
    "Urban Thread",
    "Velvet Lane",
    "Stride & Co",
    "Canvas Daily",
    "Pulse Athletic",
)


@dataclass(frozen=True)
class SegmentProfile:
    """Behavioral knobs per segment (relative scales; validated in simulation)."""

    segment: Segment
    signup_window_days_min: int
    signup_window_days_max: int
    order_rate_per_year: float  # latent intensity for renewing / repeat orders
    churn_between_orders: float  # probability of implicit churn after an order (non-low)
    max_orders_cap: int | None  # None = no hard cap besides time
    base_order_value: float  # dollar scale for lognormal mean
    order_value_sigma: float
    discount_rate_beta_a: float  # Beta params for fraction of gross line total discounted
    discount_rate_beta_b: float
    browsing_sessions_per_month: float  # Poisson-ish scale for extra non-purchase sessions
    views_per_consideration: tuple[int, int]  # inclusive range
    carts_per_consideration: tuple[int, int]


def segment_profiles(rng: np.random.Generator) -> dict[Segment, SegmentProfile]:
    """Define segment behavior; tweak here to reshape CLV-relevant variation."""
    return {
        "high": SegmentProfile(
            segment="high",
            signup_window_days_min=400,
            signup_window_days_max=850,
            order_rate_per_year=rng.uniform(6.0, 10.0),
            churn_between_orders=rng.uniform(0.02, 0.06),
            max_orders_cap=None,
            base_order_value=rng.uniform(165.0, 225.0),
            order_value_sigma=0.42,
            discount_rate_beta_a=1.8,
            discount_rate_beta_b=28.0,
            browsing_sessions_per_month=rng.uniform(1.5, 4.0),
            views_per_consideration=(3, 14),
            carts_per_consideration=(0, 3),
        ),
        "medium": SegmentProfile(
            segment="medium",
            signup_window_days_min=280,
            signup_window_days_max=760,
            order_rate_per_year=rng.uniform(2.5, 5.5),
            churn_between_orders=rng.uniform(0.07, 0.18),
            max_orders_cap=None,
            base_order_value=rng.uniform(95.0, 145.0),
            order_value_sigma=0.48,
            discount_rate_beta_a=5.5,
            discount_rate_beta_b=16.0,
            browsing_sessions_per_month=rng.uniform(6.0, 14.0),
            views_per_consideration=(8, 28),
            carts_per_consideration=(1, 7),
        ),
        "low": SegmentProfile(
            segment="low",
            signup_window_days_min=120,
            signup_window_days_max=720,
            order_rate_per_year=0.0,
            churn_between_orders=0.0,
            max_orders_cap=2,
            base_order_value=rng.uniform(45.0, 95.0),
            order_value_sigma=0.55,
            discount_rate_beta_a=2.2,
            discount_rate_beta_b=22.0,
            browsing_sessions_per_month=rng.uniform(0.2, 2.0),
            views_per_consideration=(1, 8),
            carts_per_consideration=(0, 2),
        ),
    }


def parse_as_of(value: str | None) -> date:
    if value is None:
        return date.today()
    return datetime.strptime(value, "%Y-%m-%d").date()


def allocate_line_totals(rng: np.random.Generator, gross: float, n_lines: int) -> np.ndarray:
    """ nonnegative line totals summing exactly to gross (rounded to cents)."""
    if n_lines < 1:
        raise ValueError("n_lines must be >= 1")
    raw = rng.dirichlet(np.ones(n_lines))
    cents = np.round(raw * gross * 100).astype(np.int64)
    diff = int(round(gross * 100)) - int(cents.sum())
    cents[rng.integers(0, n_lines)] += diff  # adjust last rounding drift
    cents = np.maximum(cents, 1)
    adj = int(round(gross * 100)) - int(cents.sum())
    cents[rng.integers(0, n_lines)] += adj
    return cents.astype(np.float64) / 100.0


def simulate_orders_for_customer(
    rng: np.random.Generator,
    customer_id: int,
    segment: Segment,
    signup_date: date,
    as_of: date,
    profile: SegmentProfile,
) -> list[dict]:
    """Generate orders with implicit churn and segment caps (low: 1–2 orders)."""
    orders: list[dict] = []
    if signup_date >= as_of:
        return orders

    order_id_counter_local = 0
    t = signup_date

    # First purchase tends to occur shortly after signup (consideration delay)
    delay_days = int(rng.integers(1, max(2, (as_of - signup_date).days + 1)))
    next_order_date = signup_date + timedelta(days=min(delay_days, (as_of - signup_date).days))

    orders_placed = 0
    while next_order_date <= as_of and next_order_date >= signup_date:
        if profile.max_orders_cap is not None and orders_placed >= profile.max_orders_cap:
            break

        channel = rng.choice(ORDER_CHANNELS, p=[0.42, 0.35, 0.23])

        gross = float(
            rng.lognormal(mean=np.log(profile.base_order_value), sigma=profile.order_value_sigma)
        )
        gross = max(25.0, min(gross, 5000.0))

        discount_frac = float(
            rng.beta(profile.discount_rate_beta_a, profile.discount_rate_beta_b)
        )
        discount_dollars = round(gross * discount_frac, 2)
        order_value = round(max(gross - discount_dollars, 9.99), 2)

        orders.append(
            {
                "customer_id": customer_id,
                "order_date": next_order_date,
                "order_value": order_value,
                "discount": discount_dollars,
                "channel": channel,
                "_gross_for_items": gross,
            }
        )
        orders_placed += 1
        order_id_counter_local += 1

        if profile.max_orders_cap is not None and orders_placed >= profile.max_orders_cap:
            break

        remaining_days = max(0, (as_of - next_order_date).days)
        if remaining_days <= 0:
            break

        # Implicit churn for high/medium; low segment uses a capped repeat path below
        if profile.segment != "low" and rng.random() < profile.churn_between_orders:
            break

        if profile.segment == "low":
            if orders_placed >= 2:
                break
            if rng.random() > 0.48:
                break
            gap_days = int(rng.integers(60, min(241, max(remaining_days + 1, 61))))
            gap_days = max(30, min(gap_days, remaining_days))
            next_order_date = next_order_date + timedelta(days=gap_days)
            if next_order_date > as_of:
                break
            continue

        if remaining_days <= 0:
            break

        lam = profile.order_rate_per_year / 365.25
        gap = int(rng.exponential(1.0 / max(lam, 1e-6)))
        gap = max(10, min(gap, remaining_days))
        next_order_date = next_order_date + timedelta(days=gap)

    return orders


def build_order_items(
    rng: np.random.Generator,
    orders_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Line items whose (price * quantity) sums exactly to gross (pre-discount list total).

    order_value + discount equals that gross sum (within a few cents after rounding).
    """
    rows: list[dict] = []
    order_item_id = 1

    for _, o in orders_df.iterrows():
        gross = float(o["_gross_for_items"])
        n_lines = int(rng.integers(1, 6))  # 1–5 SKUs
        line_totals = allocate_line_totals(rng, gross, n_lines)

        for lt in line_totals:
            cents_line = int(round(lt * 100))
            qty = int(rng.integers(1, 4))
            qty = max(1, min(qty, cents_line))
            if cents_line % qty != 0:
                qty = 1
            unit = round(cents_line / (qty * 100), 2)
            category = rng.choice(FASHION_CATEGORIES)
            brand = rng.choice(BRANDS)
            pid = int(rng.integers(10000, 999999))
            rows.append(
                {
                    "order_item_id": order_item_id,
                    "order_id": int(o["order_id"]),
                    "product_id": pid,
                    "category": category,
                    "brand": brand,
                    "price": unit,
                    "quantity": qty,
                }
            )
            order_item_id += 1

    items = pd.DataFrame(rows)
    # Strong referential tie: force product/category/brand on one line to match purchase event later
    return items


def attach_order_ids(orders_rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(orders_rows)
    df.insert(0, "order_id", np.arange(1, len(df) + 1, dtype=np.int64))
    return df


def generate_customers(
    rng: np.random.Generator,
    n_customers: int,
    as_of: date,
    profiles: dict[Segment, SegmentProfile],
) -> pd.DataFrame:
    seg_choices = np.array(["high", "medium", "low"])
    seg_probs = np.array([0.12, 0.48, 0.40])
    segments = rng.choice(seg_choices, size=n_customers, p=seg_probs)

    rows: list[dict] = []
    for i in range(n_customers):
        seg = segments[i]
        prof = profiles[seg]  # type: ignore[index]
        window = rng.integers(prof.signup_window_days_min, prof.signup_window_days_max + 1)
        signup = as_of - timedelta(days=int(window))
        # ensure at least a short active window before as_of
        if signup >= as_of:
            signup = as_of - timedelta(days=14)

        rows.append(
            {
                "customer_id": i + 1,
                "signup_date": signup,
                "segment": seg,
                "geography": rng.choice(US_REGIONS),
                "acquisition_channel": rng.choice(ACQUISITION_CHANNELS),
                "device_preference": rng.choice(DEVICE_PREFS),
            }
        )
    return pd.DataFrame(rows)


def generate_clickstream(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    orders_df: pd.DataFrame,
    order_items_df: pd.DataFrame,
    as_of: date,
    profiles: dict[Segment, SegmentProfile],
) -> pd.DataFrame:
    """
    Clickstream rules:
    - Non-purchase events for a buy happen strictly before the order timestamp that day.
    - Each order has exactly one purchase event; product_id is chosen from that order's line items.
    - Extra browsing sessions (esp. medium) occur without purchase.
    """
    items_by_order = order_items_df.groupby("order_id")

    events: list[dict] = []
    event_id = 1

    def session_id_str() -> str:
        hi = int(rng.integers(0, 2**64, dtype=np.uint64))
        lo = int(rng.integers(0, 2**64, dtype=np.uint64))
        return str(uuid.UUID(int=(hi << 64 | lo) % (2**128)))

    orders_sorted = orders_df.sort_values(["customer_id", "order_date", "order_id"])

    for _, ord_ in orders_sorted.iterrows():
        cid = int(ord_["customer_id"])
        oid = int(ord_["order_id"])
        day = ord_["order_date"]
        if not isinstance(day, date):
            day = pd.to_datetime(day).date()

        cust = customers.loc[customers["customer_id"] == cid].iloc[0]
        seg = cust["segment"]
        prof = profiles[seg]  # type: ignore[index]

        purchase_ts = datetime.combine(day, datetime.min.time()) + timedelta(
            hours=int(rng.integers(10, 21)),
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )

        sess = session_id_str()
        device = str(cust["device_preference"])
        channel = str(ord_["channel"])

        v_lo, v_hi = prof.views_per_consideration
        c_lo, c_hi = prof.carts_per_consideration
        n_views = int(rng.integers(v_lo, v_hi + 1))
        n_carts = int(rng.integers(c_lo, c_hi + 1))

        # Spread pre-purchase events across the prior 6h–72h window, all before purchase_ts
        horizon_hours = int(rng.integers(6, 73))
        start = purchase_ts - timedelta(hours=horizon_hours)

        # Pull candidate products from this order for realistic views/carts leading to purchase
        o_items = items_by_order.get_group(oid)
        candidate_pids = o_items["product_id"].astype(int).tolist()

        pre_events: list[tuple[datetime, str, int]] = []

        latest_pre = purchase_ts.timestamp() - 1.0
        for _ in range(n_views):
            pid = int(rng.choice(candidate_pids))
            ts = rng.uniform(start.timestamp(), latest_pre)
            pre_events.append((datetime.fromtimestamp(ts), "view", pid))

        for _ in range(n_carts):
            pid = int(rng.choice(candidate_pids))
            ts = rng.uniform(start.timestamp(), latest_pre)
            pre_events.append((datetime.fromtimestamp(ts), "cart", pid))

        pre_events.sort(key=lambda x: x[0])

        for ts, etype, pid in pre_events:
            events.append(
                {
                    "event_id": event_id,
                    "customer_id": cid,
                    "event_type": etype,
                    "product_id": pid,
                    "timestamp": ts,
                    "session_id": sess,
                    "device": device,
                    "channel": channel,
                    "_order_id": oid,
                }
            )
            event_id += 1

        purchase_pid = int(rng.choice(candidate_pids))
        events.append(
            {
                "event_id": event_id,
                "customer_id": cid,
                "event_type": "purchase",
                "product_id": purchase_pid,
                "timestamp": purchase_ts,
                "session_id": sess,
                "device": device,
                "channel": channel,
                "_order_id": oid,
            }
        )
        event_id += 1

    # Organic browsing sessions without purchases (engagement signal)
    for _, cust in customers.iterrows():
        cid = int(cust["customer_id"])
        seg = cust["segment"]
        prof = profiles[seg]  # type: ignore[index]

        tenure_days = max(1, (as_of - cust["signup_date"]).days)
        lam = prof.browsing_sessions_per_month * (tenure_days / 30.0)
        n_extra = rng.poisson(max(lam, 0.0))

        device = str(cust["device_preference"])

        for _ in range(int(n_extra)):
            day_offset = int(rng.integers(0, tenure_days))
            browse_day = cust["signup_date"] + timedelta(days=day_offset)
            if browse_day > as_of:
                browse_day = as_of

            browse_ts = datetime.combine(browse_day, datetime.min.time()) + timedelta(
                hours=int(rng.integers(9, 22)),
                minutes=int(rng.integers(0, 60)),
            )

            sess = session_id_str()
            channel = rng.choice(["organic_search", "social", "email", "paid_search"])

            n_events = int(rng.integers(2, 9))
            for _e in range(n_events):
                etype = rng.choice(["view", "view", "view", "cart"], p=[0.55, 0.25, 0.12, 0.08])
                pid = int(rng.integers(10000, 999999))
                jitter = timedelta(minutes=int(rng.integers(0, 120)))
                ts = browse_ts + jitter
                if ts > datetime.combine(as_of, datetime.max.time()):
                    continue

                events.append(
                    {
                        "event_id": event_id,
                        "customer_id": cid,
                        "event_type": etype,
                        "product_id": pid,
                        "timestamp": ts,
                        "session_id": sess,
                        "device": device,
                        "channel": channel,
                        "_order_id": None,
                    }
                )
                event_id += 1

    cdf = pd.DataFrame(events).sort_values("timestamp").reset_index(drop=True)
    cdf["event_id"] = np.arange(1, len(cdf) + 1, dtype=np.int64)
    return cdf


def reconcile_purchase_products(
    rng: np.random.Generator,
    order_items_df: pd.DataFrame,
    click_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Force each purchase event's product_id to appear on that order's line items."""
    if "_order_id" not in click_df.columns:
        return order_items_df, click_df

    mask = click_df["event_type"] == "purchase"
    for idx in click_df.index[mask]:
        oid = click_df.at[idx, "_order_id"]
        if oid is None or (isinstance(oid, float) and np.isnan(oid)):
            continue
        oid = int(oid)
        allowed = order_items_df.loc[order_items_df["order_id"] == oid, "product_id"].tolist()
        if allowed:
            click_df.at[idx, "product_id"] = int(rng.choice(allowed))
    return order_items_df, click_df


def finalize_orders_for_output(orders_df: pd.DataFrame) -> pd.DataFrame:
    out = orders_df.drop(columns=["_gross_for_items"], errors="ignore")
    return out[
        ["order_id", "customer_id", "order_date", "order_value", "discount", "channel"]
    ]


def finalize_clickstream(click_df: pd.DataFrame) -> pd.DataFrame:
    out = click_df.drop(columns=["_order_id"], errors="ignore")
    return out[
        [
            "event_id",
            "customer_id",
            "event_type",
            "product_id",
            "timestamp",
            "session_id",
            "device",
            "channel",
        ]
    ]


def validate_dataset(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    clickstream: pd.DataFrame,
) -> None:
    """Sanity checks for referential integrity and ordering rules."""

    cust_ids = set(customers["customer_id"].tolist())
    assert orders["customer_id"].isin(cust_ids).all()

    order_ids = set(orders["order_id"].tolist())
    assert order_items["order_id"].isin(order_ids).all()

    assert clickstream["customer_id"].isin(cust_ids).all()

    line_totals = order_items.assign(
        line_total=order_items["price"].astype(np.float64) * order_items["quantity"].astype(np.float64)
    ).groupby("order_id")["line_total"].sum()

    for _, o in orders.iterrows():
        oid = int(o["order_id"])
        total = float(line_totals.loc[oid])
        gross = float(o["order_value"]) + float(o["discount"])
        assert abs(total - gross) < 0.06

    purch = clickstream[clickstream["event_type"] == "purchase"].copy()
    if "_order_id" in clickstream.columns:
        for oid in orders["order_id"].astype(int).tolist():
            rows = purch[purch["_order_id"] == oid]
            assert len(rows) == 1, f"purchase click mismatch for order_id={oid}"
            pid = int(rows.iloc[0]["product_id"])
            allowed = order_items.loc[order_items["order_id"] == oid, "product_id"].astype(int)
            assert pid in set(allowed.tolist())
    else:
        purch["day"] = pd.to_datetime(purch["timestamp"]).dt.date
        for _, o in orders.iterrows():
            oid = int(o["order_id"])
            cid = int(o["customer_id"])
            day = o["order_date"]
            if not isinstance(day, date):
                day = pd.to_datetime(day).date()
            o_pids = set(order_items.loc[order_items["order_id"] == oid, "product_id"].astype(int))
            match = purch[(purch["customer_id"] == cid) & (purch["day"] == day)]
            assert not match.empty, "Missing purchase click event for an order."
            assert int(match.iloc[0]["product_id"]) in o_pids

    for (cid, sess), grp in clickstream.groupby(["customer_id", "session_id"]):
        grp = grp.sort_values("timestamp")
        if (grp["event_type"] == "purchase").any():
            purch_ts = grp.loc[grp["event_type"] == "purchase", "timestamp"].max()
            pre = grp[grp["event_type"] != "purchase"]
            if not pre.empty:
                assert pre["timestamp"].max() <= purch_ts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CLV ecommerce dataset CSVs.")
    parser.add_argument("--n-customers", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--as-of", type=str, default=None, help="Observation end date YYYY-MM-DD.")

    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    as_of = parse_as_of(args.as_of)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles = segment_profiles(rng)

    customers = generate_customers(rng, args.n_customers, as_of, profiles)

    order_rows: list[dict] = []
    for _, c in customers.iterrows():
        cid = int(c["customer_id"])
        seg = c["segment"]
        prof = profiles[seg]  # type: ignore[index]
        oh = simulate_orders_for_customer(
            rng,
            cid,
            seg,
            c["signup_date"],
            as_of,
            prof,
        )
        order_rows.extend(oh)

    orders_df = attach_order_ids(order_rows)
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"]).dt.date

    order_items_df = build_order_items(rng, orders_df)

    click_df = generate_clickstream(rng, customers, orders_df, order_items_df, as_of, profiles)

    order_items_df, click_df = reconcile_purchase_products(rng, order_items_df, click_df)

    validate_dataset(customers, orders_df, order_items_df, click_df)

    customers_out = customers.copy()
    customers_out.to_csv(out_dir / "customers.csv", index=False)

    finalize_orders_for_output(orders_df).to_csv(out_dir / "orders.csv", index=False)

    order_items_df.to_csv(out_dir / "order_items.csv", index=False)

    finalize_clickstream(click_df).to_csv(out_dir / "clickstream.csv", index=False)


if __name__ == "__main__":
    main()
