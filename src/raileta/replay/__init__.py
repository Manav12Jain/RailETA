"""A feed adapter emits one immutable departure at a time in railway local time."""

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class Departure:
    train: int
    date: str
    station: str
    when: pd.Timestamp
    delay: int


def events(frame, *, route_order=False):
    """For a single journey, keep route positions aligned even if clocks go backwards."""
    key = "seq" if route_order else "depart"
    for row in frame.sort_values(key, kind="stable").itertuples():
        yield Departure(int(row.train), row.date, row.station, row.depart, int(row.delay))


def replay(frame, until, receive):
    for event in events(frame):
        if event.when > until:
            break
        receive(event)
