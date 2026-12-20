"""Data cleaning and feature engineering for the freight-rate model."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
T0 = pd.Timestamp("2025-01-01")
MIN_DISTANCE = 70.0  # distances are floored at 70 mi in the raw data


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def add_daily_signals(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Per-date mean market_index / quote_signal across ALL loads (labels never used).

    market_index and quote_signal are noisy at row level; the date mean is a cleaner
    market-level signal and is available for any date that has loads in the feed.
    """
    allf = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    daily = allf.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))
    daily["mi_day_7"] = daily["mi_day"].rolling(7, center=True, min_periods=1).mean()
    return daily


def build_features(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    out = pd.DataFrame(index=d.index)

    # --- cleaning ---------------------------------------------------------
    # weight: 'negative' values are sign errors (|w| matches the positive distribution
    # and rate-per-mile is unchanged) -> take abs; missing -> median + indicator.
    out["weight_neg_flag"] = (d["weight"] < 0).astype(int)
    out["weight_missing"] = d["weight"].isna().astype(int)
    w = d["weight"].abs()
    out["weight"] = w.fillna(31_000.0)
    out["weight_capped"] = (w >= 47_500).astype(int)

    # market_index: missing -> that day's mean (fallback: global)
    j = d[["date"]].join(daily, on="date")
    mi = d["market_index"].fillna(j["mi_day"]).fillna(daily["mi_day"].mean())
    out["market_index"] = mi
    out["mi_day"] = j["mi_day"].fillna(daily["mi_day"].mean())
    out["mi_day_7"] = j["mi_day_7"].fillna(daily["mi_day"].mean())
    out["quote_signal"] = d["quote_signal"]
    out["qs_day"] = j["qs_day"].fillna(daily["qs_day"].mean())

    # --- geometry (no city ids -> generalises to unseen cities) ---------------
    hav = haversine(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon).clip(lower=1.0)
    out["distance"] = d["distance"]
    out["log_distance"] = np.log(d["distance"])
    out["haversine"] = hav
    out["circuity"] = (d["distance"] / hav).clip(upper=3.0)
    out["distance_floored"] = (d["distance"] <= MIN_DISTANCE).astype(int)
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        out[c] = d[c]
    out["dlat"] = d.delivery_lat - d.pickup_lat
    out["dlon"] = d.delivery_lon - d.pickup_lon

    for e in EQUIPMENT:
        out[f"eq_{e.replace(' ', '_')}"] = (d["equipment"] == e).astype(int)

    # --- time trend (days since 2025-01-01). Used ONLY inside the linear market-level term,
    # never by the tree model, so it extrapolates linearly instead of flat-lining.
    out["t"] = (d["date"] - T0).dt.days
    return out
