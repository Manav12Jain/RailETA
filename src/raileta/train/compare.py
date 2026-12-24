"""Rebuild comparison models on identical pairs, leaving the production models unchanged."""

import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from raileta import DATA, MODELS, read_metrics, record
from raileta.features import Matrix, pairs, HISTORY, NETWORK, scores, SEED
from . import C, sample, fit, predict, track


def mlp(X, y):
    torch.manual_seed(SEED)
    torch.set_num_threads(C["threads"])
    mean = X.mean().to_numpy()
    std = X.std().clip(lower=1e-5).to_numpy()

    def transform(frame):
        return torch.tensor(
            np.nan_to_num((frame.to_numpy() - mean) / std).clip(-10, 10), dtype=torch.float32
        )

    features = transform(X)
    target = torch.tensor(y / 30, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(10):
        for idx in torch.randperm(len(X)).split(4096):
            loss = (net(features[idx]).flatten() - target[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    torch.save(
        {
            "weights": net.state_dict(),
            "mean": torch.tensor(mean),
            "std": torch.tensor(std),
            "scale": 30,
            "features": list(X),
        },
        MODELS / "mlp.pt",
    )

    def estimate(frame):
        with torch.no_grad():
            return net(transform(frame)).flatten().numpy() * 30

    return estimate


def run():
    meta = read_metrics()["training"]
    df = pd.read_parquet(DATA / "state.parquet")
    X, y = sample(df, "train", C["fit_rows"])
    i, j = pairs(df, "test")
    matrix = Matrix(df)
    result = {}
    for name, exclude in [
        ("MLP", []),
        ("No history", HISTORY),
        ("No network", NETWORK),
        ("Neither", HISTORY + NETWORK),
    ]:
        print("Fitting", name, flush=True)
        train = X.drop(columns=exclude)
        if name == "MLP":
            estimate = mlp(train, y)
        else:
            model = fit(train, y, meta["best_params"], meta["rounds"])
            model.save_model(str(MODELS / (name.replace(" ", "_") + ".txt")))

            def estimate(batch):
                return predict(model, batch)

        predictions = []
        for start in range(0, len(i), 125000):
            part = slice(start, start + 125000)
            frame = matrix.make(i[part], j[part]).drop(columns=exclude)
            delay = frame.current.to_numpy()
            predictions.append(
                np.maximum.reduce(
                    [np.zeros(len(frame)), delay - frame.minutes, delay + estimate(frame)]
                )
            )
        score = scores(np.concatenate(predictions) - df.delay.to_numpy()[j])
        result[name] = dict(
            features=list(train),
            training_start=meta["training_start"],
            training_end_exclusive=meta["training_end_exclusive"],
            **score,
        )
        print(name, score, flush=True)
        track(name, {"training_rows": len(X), "feature_count": len(train.columns)}, score)
        (MODELS / "comparisons.json").write_text(json.dumps(result, indent=2))
    record(comparison=result)
