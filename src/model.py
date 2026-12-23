"""Model definitions and the input contract shared by training and inference."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "SatisfactionScore"
RATINGS = ["ProductQuality", "ServiceQuality"]
PROFILE = ["Age", "Income", "PurchaseFrequency"]
FIELDS = {"profile": PROFILE, "ratings": RATINGS, "combined": PROFILE + RATINGS}


def inputs(data, scenario):
    features = data[FIELDS[scenario]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Predictors must be finite")
    for field in set(RATINGS).intersection(features.columns):
        if not features[field].between(1, 10).all():
            raise ValueError(f"{field} must lie between 1 and 10")
    return features


def split(data, cfg):
    if not data.CustomerID.is_unique or data.CustomerID.isna().any():
        raise ValueError("Expected one row per customer")
    if not data[TARGET].between(0, 100).all():
        raise ValueError("Expected scores from 0 to 100")
    return train_test_split(data, test_size=cfg["test_fraction"], random_state=cfg["seed"])


def estimator(name, seed):
    return {
        "mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "forest": RandomForestRegressor(n_estimators=60, min_samples_leaf=25,
                                        random_state=seed, n_jobs=2),
        "boosting": HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=100, max_leaf_nodes=15,
            early_stopping=False, random_state=seed),
    }[name]


def select(train, scenario, cfg):
    x = inputs(train, scenario)
    folds = KFold(cfg["folds"], shuffle=True, random_state=cfg["seed"])
    results = []
    for name in ("mean", "ridge", "forest", "boosting"):
        scores = -cross_val_score(estimator(name, cfg["seed"]), x, train[TARGET],
                                  scoring="neg_root_mean_squared_error", cv=folds,
                                  error_score="raise")
        results.append(dict(scenario=scenario, model=name, cv_rmse=scores.mean(),
                            fold_sd=scores.std(ddof=1)))
    return pd.DataFrame(results).sort_values("cv_rmse").reset_index(drop=True)
