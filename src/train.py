"""Validate candidate models with forward-in-time splits, fit the final model, write predictions.

    python src/train.py            # full validation + final fit + predictions
    python src/train.py --skip-cv  # final fit + predictions only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import add_daily_signals, build_features
from model import STATIC, TwoStageRate, make_gbm

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
RPM_LO, RPM_HI = 0.8, 6.0  # $/mile outside this band = bad quote (1.1% of rows), dropped from TRAINING only

FOLDS = {  # forward-in-time: always train on the past, score the following months
    "A: train Jan-Jun -> test Jul-Aug": ("2025-07-01", "2025-09-01"),
    "B: train Jan-Jul -> test Aug-Oct": ("2025-08-01", "2025-11-01"),
    "C: train Jan-Aug -> test Sep-Oct": ("2025-09-01", "2025-11-01"),
}


def metrics(y, p):
    ape = np.abs(p - y) / y
    return {"MAE": float(np.mean(np.abs(p - y))), "RMSE": float(np.sqrt(np.mean((p - y) ** 2))),
            "MAPE%": float(100 * ape.mean()), "MedAPE%": float(100 * np.median(ape))}


def baseline_predict(tr, te):
    """Naive benchmark: median $/mile by equipment x distance band."""
    bins = [0, 200, 400, 800, 1500, 2500, 1e9]
    f = lambda d: d.assign(b=pd.cut(d["distance"], bins, labels=False))
    tr, te = f(tr), f(te)
    med = tr.assign(rpm=tr.posted_rate / tr.distance).groupby(["equipment", "b"]).rpm.median()
    return np.array([med[k] for k in zip(te.equipment, te.b)]) * te.distance.values


CANDIDATES = {
    "baseline (median $/mi by equip x distance band)": None,
    "ridge (all features)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "gbm, all features, no market structure": lambda: HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=SEED),
    "two-stage (final)": lambda: TwoStageRate(rounds=2),
}


def run_candidate(name, mk, Xtr, rpm_tr, Xte, dist_te, tr_df, te_df):
    if mk is None:
        return baseline_predict(tr_df, te_df)
    m = mk()
    if isinstance(m, TwoStageRate):
        return m.fit(Xtr, rpm_tr).predict_rate(Xte, dist_te)
    cols = [c for c in Xtr.columns if c != "t"]
    m.fit(Xtr[cols], np.log(rpm_tr))
    return np.exp(m.predict(Xte[cols])) * dist_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--skip-cv", action="store_true")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)

    tt = pd.read_csv(data / "train_test.csv", parse_dates=["date"])
    va = pd.read_csv(data / "validation.csv", parse_dates=["date"])
    dec = pd.read_csv(data / "december_chart_inputs.csv", parse_dates=["date"])

    daily = add_daily_signals([tt, va])  # feature-only aggregates, no labels involved
    X = build_features(tt, daily)
    rpm = (tt.posted_rate / tt.distance).values
    keep = (rpm > RPM_LO) & (rpm < RPM_HI)
    print(f"label outliers dropped from training: {(~keep).sum()} ({100 * (~keep).mean():.2f}%)")

    results = {"label_outliers_dropped": int((~keep).sum())}
    if not a.skip_cv:
        for fname, (s, e) in FOLDS.items():
            tr = (tt.date < s).values & keep
            te = ((tt.date >= s) & (tt.date < e)).values
            y = tt.posted_rate[te].values
            clean = keep[te]
            res = {}
            for cname, mk in CANDIDATES.items():
                p = run_candidate(cname, mk, X[tr], rpm[tr], X[te], tt.distance[te].values, tt[tr], tt[te])
                res[cname] = {"all_rows": metrics(y, p), "excl_outlier_rows": metrics(y[clean], p[clean])}
            results[fname] = res
            print(fname, {k: round(v["all_rows"]["MedAPE%"], 2) for k, v in res.items()})

        # Unseen-city check: train Jan-Aug on lanes that avoid 8 cities, test Sep-Oct on lanes touching them
        rng = np.random.default_rng(SEED)
        cities = np.array(sorted(set(tt.pickup) | set(tt.delivery)))
        held = set(rng.choice(cities, 8, replace=False))
        touches = (tt.pickup.isin(held) | tt.delivery.isin(held)).values
        tr = (tt.date < "2025-09-01").values & keep & ~touches
        te = ((tt.date >= "2025-09-01") & (tt.date < "2025-11-01")).values & touches
        y = tt.posted_rate[te].values
        res = {}
        for cname in ("gbm, all features, no market structure", "two-stage (final)"):
            p = run_candidate(cname, CANDIDATES[cname], X[tr], rpm[tr], X[te], tt.distance[te].values, tt[tr], tt[te])
            res[cname] = metrics(y, p)
        results["unseen_city_forward"] = {"held_out_cities": sorted(held), "rows": int(te.sum()), **res}
        print("unseen city:", {k: round(v["MedAPE%"], 2) for k, v in res.items() if isinstance(v, dict)})
        (out / "validation_results.json").write_text(json.dumps(results, indent=1))

    # ---- final fit on ALL cleaned labelled data (Jan-Oct), small seed ensemble --------------------
    models = [TwoStageRate(rounds=3, seed=s).fit(X[keep], rpm[keep]) for s in range(5)]

    def predict(F, dist):
        return np.mean([m.predict_rate(F, dist) for m in models], axis=0)

    pred = pd.DataFrame({"load_id": va.load_id, "predicted_rate": predict(build_features(va, daily), va.distance).round(2)})
    tmpl = pd.read_csv(data / "validation_predictions_template.csv")
    pred = tmpl[["load_id"]].merge(pred, on="load_id", how="left")
    assert len(pred) == 12000 and pred.predicted_rate.notna().all() and (pred.predicted_rate > 0).all()
    pred.to_csv(out / "validation_predictions.csv", index=False)

    # ---- December chart: lane/equipment/weight fixed, only the date changes -----------------------
    # market_index / quote_signal are not in the chart file, so use each day's cross-load mean from
    # validation.csv (a feature, never a label). Coordinates come from the known city coordinates.
    coords = pd.concat([tt, va])
    pk = coords.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().loc["Lexington"]
    dl = coords.groupby("delivery")[["delivery_lat", "delivery_lon"]].first().loc["Fort Wayne"]
    d2 = dec.copy()
    j = d2[["date"]].join(daily, on="date")
    d2["market_index"], d2["quote_signal"] = j["mi_day"].values, j["qs_day"].values
    for c, v in {**pk.to_dict(), **dl.to_dict()}.items():
        d2[c] = v
    dec_out = dec.copy()
    dec_out["predicted_rate"] = predict(build_features(d2, daily), d2.distance).round(2)
    dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
    dec_out.to_csv(out / "december_predictions.csv", index=False)
    # also fill in the supplied file in place, exactly as the README asks (data/december_chart_inputs.csv)
    target = data / "december_chart_inputs.csv"
    target.chmod(0o644)
    dec_out.to_csv(target, index=False)
    print(dec_out.predicted_rate.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
