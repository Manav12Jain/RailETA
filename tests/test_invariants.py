"""Synthetic assertions for time cutoffs and no-history behavior."""

import numpy as np
from test_features import sample
from raileta.features import windows, build, baselines, Matrix


def test_network_window_excludes_equal_time_and_other_stations():
    group = np.array([1, 1, 1, 2])
    when = np.array([10, 20, 30, 21])
    values = np.array([8, 2, 7, 100])
    mean, count, last = windows(group, when, values, np.array([1]), np.array([30]), 20)
    assert mean[0] == 5 and count[0] == 2 and last[0] == 2


def test_no_history_falls_back_and_override_is_local():
    events, edges = sample()
    df = build(events, edges)
    i = np.array([1])
    j = np.array([3])
    assert baselines(df, i, j)["Station history"][0] == 1
    X = Matrix(df).make(i, j, 20)
    assert X.peak[0] == 20 and X.trend[0] == 20 and X.current[0] == 20
    assert df.delay[1] == 1 and np.isnan(X.usual_target[0])
