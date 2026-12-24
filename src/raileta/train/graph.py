"""CPU graph comparison. Combine station graph embeddings with the same tabular features."""

import json
import torch
from torch import nn
import pandas as pd
import numpy as np
from raileta import DATA, MODELS, read_metrics, record
from raileta.features import pairs, Matrix, scores, SEED
from . import C, track


def adjacency(stations, edges):
    index = {s: k for k, s in enumerate(stations)}
    links = {(k, k) for k in range(len(index))}
    for a, b in edges[["from", "to"]].values:
        if a in index and b in index:
            links.update([(index[a], index[b]), (index[b], index[a])])
    ids = torch.tensor(sorted(links)).T
    weights = 1 / torch.bincount(ids[0])[ids[0]].float()
    return torch.sparse_coo_tensor(ids, weights, (len(index), len(index))).coalesce()


class GraphModel(nn.Module):
    def __init__(self, graph, features):
        super().__init__()
        self.register_buffer("graph", graph)
        self.nodes = nn.Parameter(torch.randn(graph.shape[0], 8) * 0.05)
        self.layer = nn.Linear(16, 8)
        self.head = nn.Sequential(
            nn.Linear(features + 16, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1)
        )

    def forward(self, x, src, dst):
        messages = torch.sparse.mm(self.graph, self.nodes)
        code = torch.tanh(self.layer(torch.cat([self.nodes, messages], dim=1)))
        # Repeated station IDs need a stable gradient sum on multithreaded CPUs.
        origin = code.index_select(0, src)
        target = code.index_select(0, dst)
        return self.head(torch.cat([x, origin, target], dim=1)).flatten()


def run():
    torch.set_num_threads(C["threads"])
    torch.manual_seed(SEED)
    meta = read_metrics()["training"]
    df = pd.read_parquet(DATA / "state.parquet")
    matrix = Matrix(df)
    codes, names = pd.factorize(df.station, sort=True)
    codes = torch.from_numpy(codes)
    graph = adjacency(names, pd.read_parquet(DATA / "edges.parquet"))
    i, j = pairs(df, "train", sample=True)
    idx = np.random.default_rng(SEED).choice(len(i), min(C["fit_rows"], len(i)), replace=False)
    i, j = i[idx], j[idx]
    X = matrix.make(i, j)
    mean = X.mean().to_numpy()
    std = X.std().clip(lower=1e-5).to_numpy()

    def scale(x):
        return torch.tensor(
            np.nan_to_num((x.to_numpy() - mean) / std).clip(-10, 10), dtype=torch.float32
        )

    x = scale(X)
    delay = df.delay.to_numpy()
    src, dst = codes[i], codes[j]
    target = torch.tensor((delay[j] - delay[i]) / 30, dtype=torch.float32)
    net = GraphModel(graph, x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(10):
        for b in torch.randperm(len(i)).split(4096):
            loss = abs(net(x[b], src[b], dst[b]) - target[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    torch.save(
        dict(
            weights=net.state_dict(),
            mean=torch.tensor(mean),
            std=torch.tensor(std),
            scale=30,
            stations=list(names),
        ),
        MODELS / "graph.pt",
    )
    i, j = pairs(df, "test")
    errors = []
    with torch.no_grad():
        for start in range(0, len(i), 100000):
            sel = slice(start, start + 100000)
            a, b = i[sel], j[sel]
            frame = matrix.make(a, b)
            delta = 30 * net(scale(frame), codes[a], codes[b]).numpy()
            point = np.maximum.reduce(
                [np.zeros(len(a)), delay[a] - frame.minutes, delay[a] + delta]
            )
            errors.extend(point - delay[b])
    score = scores(errors)
    info = dict(
        features=list(X) + ["departure_node", "target_node"],
        training_start=meta["training_start"],
        training_end_exclusive=meta["training_end_exclusive"],
        stations=len(names),
        **score,
    )
    (MODELS / "graph.json").write_text(json.dumps(info, indent=2))
    record(graph=info)
    track("Station graph", {"stations": len(names)}, score)


if __name__ == "__main__":
    run()
