"""Synthetic route, grouping and scoring checks without local model files."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from raileta import data
from raileta.data import FILES, ROOT, complete_routes, order_violations
from raileta.evaluate.sensitivity import evaluate
from raileta.replay import events as departures
from test_features import sample


class ConstantChange:
    def __init__(self, change):
        self.change = change

    def predict(self, frame, **kwargs):
        return np.full(len(frame), self.change)


def test_incomplete_and_unmatched_routes_stay_excluded(tmp_path, monkeypatch):
    routes = (
        "trainNumber,station_code,stnSerialNumber,station_name,trainName,distance,arrivalTime,departureTime\n"
        "1,A,1,Alpha,Example,0,08:00 AM,08:00 AM\n"
        "1,B,2,Beta,Example,20,08:20 AM,08:20 AM\n"
    )
    delays = (
        "train,date,station,sch_arr,act_arr,arr_delay,sch_dep,act_dep,dep_delay\n"
        "1,2024-09-26,A,08:00 AM,08:30 AM,30,08:00 AM,08:30 AM,30\n"
        "1,2024-09-26,B,08:20 AM,08:20 AM,0,08:20 AM,08:20 AM,0\n"
        "1,2024-09-27,A,08:00 AM,08:00 AM,0,08:00 AM,08:00 AM,0\n"
        "1,2024-09-28,A,08:00 AM,08:00 AM,0,08:00 AM,08:00 AM,0\n"
        "1,2024-09-28,C,08:20 AM,08:20 AM,0,08:20 AM,08:20 AM,0\n"
    )
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, text in zip(FILES, [routes, "from,to,ntrains\nA,B,1\n", delays, "{}"]):
            z.writestr(f"{ROOT}/{name}", text)
    with zipfile.ZipFile(path) as z:
        events, edges, info = complete_routes(zipfile.Path(z) / ROOT)
    assert events.date.tolist() == ["2024-09-26"] * 2
    assert order_violations(events).all()
    monkeypatch.setattr(data, "extract", lambda: tmp_path)
    monkeypatch.setattr(data, "complete_routes", lambda _: (events, edges, info))
    monkeypatch.setattr(data, "DATA", tmp_path)
    monkeypatch.setattr(data, "REPORTS", tmp_path)
    monkeypatch.setattr(data, "record", lambda **kwargs: None)
    data.run()
    retained = pd.read_parquet(tmp_path / "events.parquet")
    assert info["kept_runs"] == info["invalid_order_runs"] == 1
    assert retained.order_flag.tolist() == [True, True]
    assert [e.station for e in departures(retained, route_order=True)] == ["A", "B"]


def test_order_check_flags_whole_runs_and_resets_at_boundaries():
    events, _ = sample()
    events.loc[2, "actual"] = events.loc[1, "depart"] - pd.Timedelta(minutes=1)
    events.loc[6, "distance"] = 0
    events.loc[10, "scheduled"] = events.loc[9, "leave"]
    assert order_violations(events).tolist() == [True] * 12 + [False] * 4


def test_pair_weighting_and_frozen_padding():
    events, edges = sample()
    events = events.drop(index=[10, 11])
    events.loc[events.run == 2, "date"] = "2024-09-27"
    for col in ("scheduled", "leave", "actual", "depart"):
        events.loc[events.run == 2, col] += pd.Timedelta(days=8)
    events.loc[9, "distance"] = -1
    events.loc[9, "delay"] = 6
    for col in ("actual", "depart"):
        events.loc[9, col] += pd.Timedelta(minutes=3)
    models = [ConstantChange(k) for k in (1, -1, 1)]
    result = evaluate(events, edges, models, padding=1, batch_size=2)
    groups = result["test"]
    assert result["all_dates"]["combined"]["journeys"] == 4
    assert groups["unflagged"]["pairs"] == 6
    assert groups["flagged"]["pairs"] == 1
    assert groups["unflagged"]["model_mae"] == pytest.approx(4 / 6)
    assert groups["flagged"]["model_mae"] == 3
    assert groups["combined"]["model_mae"] == 1
    assert groups["combined"]["persistence_mae"] == 2
    assert groups["combined"]["coverage"] == pytest.approx(5 / 7)
    assert groups["combined"]["mean_stops"] == 3
    assert groups["combined"]["mean_journey_delay_min"] == pytest.approx((4 + 4.5) / 2)
    assert groups["combined"]["mean_stop_delay_min"] == pytest.approx(26 / 6)
