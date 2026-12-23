"""Refit the validation winner locally. No serialized estimator is required."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .model import FIELDS, TARGET, estimator, inputs, split


def batch(rows, scenario):
    cfg = json.loads(Path("configs/benchmark.json").read_text())
    train, _ = split(pd.read_csv("satisfaction.csv"), cfg)
    cv = pd.read_csv("reports/validation.csv")
    winner = cv.loc[cv.scenario == scenario].sort_values("cv_rmse").iloc[0].model
    model = estimator(winner, cfg["seed"])
    with threadpool_limits(limits=2):
        model.fit(inputs(train, scenario), train[TARGET])
        estimates = model.predict(inputs(rows, scenario))
    return rows.assign(raw_score=estimates, predicted_score=estimates.clip(0, 100))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--scenario", choices=FIELDS, default="combined")
    args = parser.parse_args()
    print(batch(pd.read_csv(args.csv), args.scenario).to_csv(
        index=False, float_format="%.2f"), end="")
