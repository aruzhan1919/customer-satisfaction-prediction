"""Compare feature availability under a common, customer-level split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from .model import FIELDS, TARGET, estimator, inputs, select, split


def metrics(y, p):
    error = np.asarray(p) - np.asarray(y)
    return dict(n=len(y), mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error**2)),
                bias=error.mean(), within_10=np.mean(abs(error) <= 10))


def paired_gain(y, reference, combined, cfg):
    """Percentile interval for paired MAE reduction, conditional on fitted models."""
    delta = np.abs(y - reference) - np.abs(y - combined)
    rng = np.random.default_rng(cfg["seed"])
    samples = [rng.choice(delta, len(delta), replace=True).mean()
               for _ in range(cfg["bootstrap_samples"])]
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(mae_reduction=delta.mean(), low_95=lo, high_95=hi)


def run(data, cfg, out):
    train, test = split(data, cfg)
    rankings = {s: select(train, s, cfg) for s in FIELDS}
    y = test[TARGET].to_numpy()
    scores, bands, gains, importance = [], [], [], []
    predictions = {"mean": np.full(len(test), train[TARGET].mean())}
    names = {"mean": "mean"}
    for scenario, cv in rankings.items():
        name = names[scenario] = cv.model.iloc[0]
        model = estimator(name, cfg["seed"]).fit(inputs(train, scenario), train[TARGET])
        x = inputs(test, scenario)
        predictions[scenario] = model.predict(x)
        if scenario == "combined":
            change = permutation_importance(
                model, x, y, scoring="neg_mean_absolute_error",
                n_repeats=cfg["permutation_repeats"], random_state=cfg["seed"])
            importance = pd.DataFrame(dict(feature=x.columns, mae_increase=change.importances_mean,
                                           repeat_sd=change.importances_std)).sort_values(
                                               "mae_increase", ascending=False)
    groups = {"under_60": y < 60, "60_to_under_80": (y >= 60) & (y < 80),
              "80_to_under_100": (y >= 80) & (y < 100), "100": y == 100}
    for scenario, p in predictions.items():
        scores.append(dict(scenario=scenario, model=names[scenario],
                           r2=r2_score(y, p), **metrics(y, p)))
        for band, mask in groups.items():
            if mask.any():
                bands.append(dict(scenario=scenario, actual_band=band, **metrics(y[mask], p[mask])))
        if scenario != "combined":
            gains.append(dict(reference=scenario, **paired_gain(y, p, predictions["combined"], cfg)))
    out.mkdir(exist_ok=True, parents=True)
    tables = {"validation": pd.concat(rankings.values()), "overall": pd.DataFrame(scores),
              "by_score": pd.DataFrame(bands), "importance": importance,
              "paired_gain": pd.DataFrame(gains)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
        print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(pd.read_csv("satisfaction.csv"),
            json.loads(Path("configs/benchmark.json").read_text()), args.out)
