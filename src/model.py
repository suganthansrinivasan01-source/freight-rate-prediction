"""Two-stage freight-rate model.

log(rate / mile) = g(lane geometry, equipment, weight, quote_signal)   # gradient-boosted trees
                 + b1 * market_index(day) + b2 * t                    # linear market level + trend

Why two stages: the market level (driven by the daily market index and a slow drift) moves over time
and must be EXTRAPOLATED to unseen dates; trees cannot extrapolate, a linear term can. Everything that
is a property of the load (distance, geometry, equipment...) is learned by the trees. The two parts are
fitted by backfitting so each is estimated net of the other.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor

STATIC = ["log_distance", "haversine", "circuity", "distance_floored",
          "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon",
          "eq_Dry_Van", "eq_Flatbed", "eq_Reefer", "weight", "weight_capped", "quote_signal"]
LEVEL = ["mi_day", "t"]


def make_gbm(seed=42, it=400):
    # absolute-error loss on the log scale = robust to the ~1% extreme-rate rows
    return HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=it,
                                         max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                                         early_stopping=False, random_state=seed)


class TwoStageRate:
    def __init__(self, static=STATIC, level=LEVEL, rounds=3, seed=42):
        self.static, self.level, self.rounds, self.seed = list(static), list(level), rounds, seed

    def fit(self, X, rate_per_mile):
        y = np.log(np.asarray(rate_per_mile, dtype=float))
        L = np.zeros(len(y))
        for _ in range(self.rounds):
            self.g_ = make_gbm(self.seed).fit(X[self.static], y - L)
            r = y - self.g_.predict(X[self.static])
            self.l_ = HuberRegressor(alpha=1e-6, max_iter=500).fit(X[self.level], r)
            L = self.l_.predict(X[self.level])
        return self

    def predict_log_rpm(self, X):
        return self.g_.predict(X[self.static]) + self.l_.predict(X[self.level])

    def predict_rate(self, X, distance):
        return np.exp(self.predict_log_rpm(X)) * np.asarray(distance, dtype=float)
