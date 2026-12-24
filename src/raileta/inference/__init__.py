"""Shared local inference for the dashboard and HTTP service."""

import json
import lightgbm as lgb
import numpy as np
from raileta import MODELS


def load_models():
    meta = json.loads((MODELS / "metadata.json").read_text())
    models = [
        lgb.Booster(model_file=str(MODELS / (name + ".txt")))
        for name in ("point", "lower", "upper")
    ]
    if any(m.feature_name() != meta["features"] for m in models):
        raise ValueError("Model feature order differs from metadata")
    return models, meta


def active_pairs(df, moment):
    """Most recent departure in each run, before the train reaches its terminus."""
    mask = (df.depart <= moment) & (moment < df.groupby("run").actual.transform("last"))
    active = df.loc[mask].drop_duplicates("run", keep="last")
    n = (active.length - active.pos - 1).to_numpy()
    i = np.repeat(active.index.to_numpy(), n)
    j = i + 1 + np.arange(len(i)) - np.repeat(n.cumsum() - n, n)
    return i, j
