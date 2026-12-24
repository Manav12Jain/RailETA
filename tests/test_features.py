"""Synthetic two-train fixture with repeated services."""

import numpy as np
import pandas as pd
from raileta.features import CHANGE_BASELINE, Matrix, baselines, build, pairs, split


def sample():
    rows = []
    for run, day, start in [(0, 18, 8), (1, 19, 8), (2, 19, 9), (3, 26, 9)]:
        for k, station in enumerate("ABCD"):
            sch = pd.Timestamp(2024, 9, day, start) + pd.Timedelta(minutes=k * 45)
            delay = run + k
            actual = sch + pd.Timedelta(minutes=delay)
            rows.append(
                dict(
                    train=11 if run != 1 else 12,
                    run=run,
                    date=str(sch.date()),
                    seq=k + 1,
                    scheduled=sch,
                    leave=sch,
                    actual=actual,
                    depart=actual,
                    station=station,
                    delay=delay,
                    name=station,
                    service="Example Express",
                    zone="X",
                    distance=k * 30,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(
        {"from": ["A", "B", "C"], "to": ["B", "C", "D"], "ntrains": [5] * 3}
    )


def test_future_observations_including_other_trains_cannot_change_features():
    df, e = sample()
    before = build(df, e)
    cut = df.depart[9]
    mask = df.actual > cut
    df.loc[mask, "delay"] += 730
    for c in ["actual", "depart"]:
        df.loc[mask, c] += pd.Timedelta(minutes=730)
    after = build(df, e)

    def features(frame):
        return Matrix(frame).make(np.array([9, 9]), np.array([10, 11]))

    pd.testing.assert_frame_equal(features(before), features(after))
    assert features(before).usual_change.tolist() == [1, 2]
    assert features(before).recent_count.min() > 0


def test_pairs_and_boundary():
    df, e = sample()
    state = build(df, e)
    i, j = pairs(state, "test")
    assert list(zip(i, j)) == [(12, 13), (12, 14), (12, 15), (13, 14), (13, 15), (14, 15)]
    df.loc[3, "depart"] = pd.Timestamp("2024-09-21")
    assert (split(df)[:4] == "drop").all()


def test_traffic_uses_the_same_link_in_both_directions():
    events, edges = sample()
    edges["ntrains"] = [2, 7, 13]
    events.loc[4:7, "station"] = list("DCBA")
    state = build(events, edges)
    np.testing.assert_equal(state.traffic[:8].to_numpy(), [2, 7, 13, np.nan, 13, 7, 2, np.nan])
    assert state.traffic[state.pos == state.length - 1].isna().all()


def test_usual_change_adds_to_current_delay_with_floor_and_history_fallback():
    frame = pd.DataFrame({"delay": [3, 8, 1, 4], "usual": [5.0, 12.0, 1.0, np.nan]})
    i, j = np.array([0, 0, 1, 2, 3]), np.array([1, 2, 0, 3, 1])
    result = baselines(frame, i, j)
    np.testing.assert_equal(result[CHANGE_BASELINE], [10, 0, 1, 1, 4])
    np.testing.assert_equal(result["Persistence"], [3, 3, 8, 1, 4])


def test_backward_clock_does_not_reveal_a_later_stop_to_its_own_forecast():
    events, edges = sample()
    events = events.iloc[:4].copy()
    events.loc[0, "delay"] = 100
    events.loc[0, ["actual", "depart"]] += pd.Timedelta(minutes=100)
    state = build(events, edges)
    assert state.actual[1] < state.depart[0]
    assert state.recent_count[0] == 0
    assert np.isnan(state.last_section[0])
    assert state.delay.tolist() == events.delay.tolist()

    # Change a later stop while its clock still precedes the first departure.
    events.loc[1, "delay"] += 10
    events.loc[1, ["actual", "depart"]] += pd.Timedelta(minutes=10)
    changed = build(events, edges)
    i, j = np.array([0, 0, 0]), np.array([1, 2, 3])
    pd.testing.assert_frame_equal(Matrix(state).make(i, j), Matrix(changed).make(i, j))
