"""Fit delay changes. Validation chooses model settings, calibration sets window width."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from raileta import CONFIG, DATA, MODELS, record
from raileta.features import Matrix, SEED, pairs

C = CONFIG["model"]
PARAMS = dict(
    objective="regression_l1",
    metric="mae",
    verbosity=-1,
    num_threads=C["threads"],
    seed=SEED,
    deterministic=True,
    force_col_wise=True,
    max_bin=127,
)


def sample(df, part, size):
    i, j = pairs(df, part, sample=part == "train")
    idx = np.random.default_rng(SEED).choice(len(i), min(size, len(i)), replace=False)
    i, j = i[idx], j[idx]
    X = Matrix(df).make(i, j)
    y = df.delay.to_numpy()[j] - df.delay.to_numpy()[i]
    return X, y


def fit(X, y, params, rounds):
    categories = [name for name in ["zone", "kind"] if name in X]
    train = lgb.Dataset(X, label=y, categorical_feature=categories)
    return lgb.train(PARAMS | params, train, num_boost_round=rounds)


def predict(model, X):
    return model.predict(X, num_threads=C["threads"])


def values(models, X):
    """Use a physical lower bound for all three delay predictions."""
    delay = X.current.to_numpy()
    floor = np.maximum(0, delay - X.minutes.to_numpy())
    preds = [np.maximum(floor, delay + predict(m, X)) for m in models]
    return preds[0], np.minimum(*preds[1:]), np.maximum(*preds[1:])


def padding(lo, hi, y, alpha):
    scores = np.maximum(lo - y, y - hi)
    rank = min(len(y), int(np.ceil((len(y) + 1) * (1 - alpha))))
    return max(0.0, float(np.partition(scores, rank - 1)[rank - 1]))


def bounds(X, lo, hi, pad):
    return np.maximum.reduce(
        [np.zeros(len(X)), X.current.to_numpy() - X.minutes.to_numpy(), lo - pad]
    ), hi + pad


def track(name, params, metrics):
    import mlflow

    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("RailETA")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def run():
    MODELS.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "state.parquet")
    X, y = sample(df, "train", C["fit_rows"])
    V, v = sample(df, "validation", C["tuning_rows"])
    n = C["tuning_rows"]
    print(f"Training pairs {len(X):,}, tuning {len(X[:n]):,}, validation {len(V):,}", flush=True)

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.04, 0.18, log=True),
            num_leaves=trial.suggest_int("num_leaves", 12, 48),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 25, 170),
            feature_fraction=trial.suggest_float("feature_fraction", 0.72, 1.0),
        )
        model = fit(X[:n], y[:n], params, 65)
        return float(np.abs(predict(model, V) - v).mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=C["trials"])
    study.trials_dataframe().to_csv("reports/tuning.csv", index=False)
    print("Best validation trial", study.best_value, study.best_params, flush=True)
    params = study.best_params
    models = []
    meta = dict(
        features=list(X),
        training_start=CONFIG["data"]["start"],
        training_end_exclusive=CONFIG["data"]["validation"],
        training_pairs=len(X),
        trials=len(study.trials),
        validation_pairs=len(V),
        best_params=params,
        tuning_mae=study.best_value,
        rounds=110,
        validation={},
    )
    for name, extra in [
        ("point", {}),
        ("lower", dict(objective="quantile", alpha=0.1)),
        ("upper", dict(objective="quantile", alpha=0.9)),
    ]:
        model = fit(X, y, params | extra, meta["rounds"])
        model.save_model(str(MODELS / (name + ".txt")))
        residual = v - predict(model, V)
        q = extra.get("alpha", 0.5)
        meta["validation"][name] = {
            "mae": float(np.mean(abs(residual))),
            "pinball": float(np.mean(np.maximum(q * residual, (q - 1) * residual))),
        }
        print(name, meta["validation"][name], flush=True)
        models.append(model)
    i, j = pairs(df, "calibration")
    features = Matrix(df).make(i, j)
    point, lo, hi = values(models, features)
    truth = df.delay.to_numpy()[j]
    meta["padding"] = padding(lo, hi, truth, C["alpha"])
    meta["calibration_pairs"] = len(i)
    meta["target_coverage"] = 1 - C["alpha"]
    # Store sorted errors only, grouped by horizon, for the empirical arrival CDF.
    from raileta.features import bands

    labels = bands(j - i)
    np.savez_compressed(
        MODELS / "errors.npz",
        **{str(k): np.sort((truth - point)[labels == k]).astype("float32") for k in range(5)},
    )
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    record(training=meta)
    track(
        "LightGBM",
        params | {"rows": len(X), "trials": len(study.trials)},
        dict(validation_mae=meta["validation"]["point"]["mae"], padding=meta["padding"]),
    )
