"""Test the HTTP and departure adapters without any raw files or trained artifacts."""

from fastapi.testclient import TestClient
import numpy as np
from test_features import sample
from raileta.features import build
from raileta.api import app, service
from raileta.inference.service import Service
from raileta.replay import replay


class SyntheticTree:
    def predict(self, X, pred_contrib=False, **kwargs):
        return np.zeros((len(X), len(X.columns) + 1)) if pred_contrib else np.zeros(len(X))


def test_replay_and_endpoints():
    df, edges = sample()
    engine = Service(build(df, edges), ([SyntheticTree()] * 3, {"padding": 1}))
    engine.errors = {"0": np.array([-2, 0, 2])}
    app.dependency_overrides[service] = lambda: engine
    try:
        client = TestClient(app)
        assert client.get("/health").is_success
        assert client.get("/trains?q=Example").json()
        assert len(client.get("/trains/11/route").json()) == 4
        assert client.get("/trains/99/runs").status_code == 422
        body = dict(train=11, date="2024-09-26", station="A")
        result = client.post("/predict", json=body).json()
        assert len(result) == 3 and len(result[0]["factors"]) == 3
        seen = []
        replay(
            engine.journey(11, body["date"]),
            df.depart.iloc[12],
            lambda event: seen.append(engine.on_departure(event)),
        )
        assert seen == [result]
        for case in [dict(station="Z"), dict(date="2024-09-16"), dict(delay=-5)]:
            assert client.post("/predict", json=body | case).status_code == 422
        assert client.post("/predict", json=body | {"station": "D"}).json() == []
        at = "2024-09-26T09:20"
        assert client.get("/control-room", params=dict(at=at)).json()[0]["target"] == "D"
        assert client.get("/stations/B/board", params=dict(at=at)).json()
        assert client.get("/analytics/hotspots?by=zone").is_success
        assert (
            client.get(
                "/connection-risk", params=body | dict(target="B", deadline="2024-09-26T09:48")
            ).json()["probability"]
            == 2 / 3
        )
    finally:
        app.dependency_overrides.clear()
