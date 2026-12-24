"""Synthetic clocks only. No data download needed."""

import pandas as pd
from raileta.data import clock_audit, clock_table, timestamps


def test_clock_offsets_wrap_at_midnight_and_preserve_direction():
    sample = pd.DataFrame(
        dict(
            actual=pd.to_datetime(["2024-09-01 23:59", "2024-09-02 00:00", "2024-09-02 12:00"]),
            depart=pd.to_datetime(["2024-09-02 00:00", "2024-09-02 00:01", "2024-09-02 12:05"]),
            act_arr=["12:00 AM", "11:59 PM", "12:00 PM"],
            act_dep=["12:00 AM", "11:59 PM", "12:05 PM"],
            arr_delay=[0, 3, 0],
            dep_delay=[0, 3, 0],
        )
    )
    result = clock_audit(sample)
    assert result["arrival_mismatches"] == 2
    assert result["departure_mismatches"] == 1
    offsets = result["clock_offsets"]
    assert offsets["arrival"]["signed_minutes"] == {"-1": 1, "0": 1, "1": 1}
    assert offsets["departure"]["signed_minutes"] == {"-2": 1, "0": 2}
    assert offsets["arrival"]["midnight_wraps"] == 2
    assert offsets["departure"]["midnight_wraps"] == 1
    assert offsets["both_mismatch"] == 1
    assert offsets["both_mismatch_zero_delay"] == 0
    assert "| -2 | 0 | 1 |" in clock_table(offsets)
    assert "| +1 | 1 | 0 |" in clock_table(offsets)


def test_audit_keeps_zero_delay_timestamps_when_both_clocks_are_later():
    sample = pd.DataFrame(
        dict(
            train=[1],
            date=["2024-09-01"],
            run=[0],
            seq=[1],
            sch_arr=["11:58 PM"],
            sch_dep=["11:59 PM"],
            act_arr=["11:59 PM"],
            act_dep=["12:00 AM"],
            arr_delay=[0],
            dep_delay=[0],
        )
    )
    events = timestamps(sample)
    stats = clock_audit(events)["clock_offsets"]
    assert stats["arrival"]["signed_minutes"] == stats["departure"]["signed_minutes"] == {"1": 1}
    assert stats["both_mismatch"] == stats["both_mismatch_zero_delay"] == 1
    assert events.actual[0] == pd.Timestamp("2024-09-01 23:58")
    assert events.depart[0] == pd.Timestamp("2024-09-01 23:59")


def test_rollovers():
    sample = pd.DataFrame(
        dict(
            train=[1] * 3,
            date=["2024-09-01"] * 3,
            run=[0] * 3,
            seq=[2, 1, 3],
            sch_arr=["11:55 PM", "11:45 PM", "12:30 AM"],
            sch_dep=["12:05 AM", "11:45 PM", "12:32 AM"],
            arr_delay=[20, 3, 5],
            dep_delay=[20, 3, 5],
        )
    )
    result = timestamps(sample)
    assert result.actual[1] == pd.Timestamp("2024-09-02 00:15")
    assert result.depart[1] == pd.Timestamp("2024-09-02 00:25")
    assert result.scheduled[2] == pd.Timestamp("2024-09-02 00:30")


def test_multi_day_and_reset():
    sample = pd.DataFrame(
        dict(
            train=[1] * 5,
            date=["2024-09-01"] * 4 + ["2024-09-02"],
            run=[0] * 4 + [1],
            seq=[1, 2, 3, 4, 1],
            arr_delay=[0] * 5,
            dep_delay=[0] * 5,
        )
    )
    sample["sch_arr"] = sample["sch_dep"] = [
        "11:40 PM",
        "01:30 AM",
        "11:55 PM",
        "12:00 AM",
        "12:00 AM",
    ]
    result = timestamps(sample)
    assert result.actual.dt.day.tolist() == [1, 2, 2, 3, 2]
