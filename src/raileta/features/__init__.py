"""Build reusable stop-level state once. Expand to (departure, target) pairs on demand."""

import numpy as np
import pandas as pd
from raileta import CONFIG, DATA, REPORTS, record

TYPES = [
    "Rajdhani",
    "Shatabdi",
    "Vande Bharat",
    "Duronto",
    "Superfast",
    "Express",
    "Special",
    "Other",
]
NETWORK = ["last_section", "recent_mean", "recent_count", "traffic", "zone"]
HISTORY = ["usual_change", "usual_target", "usual_section"]
CHANGE_BASELINE = "Current delay + usual_change"
SEED = CONFIG["model"]["seed"]


def split(df):
    """Assign by service date and remove whole runs that cross into a later period."""
    cfg = CONFIG["data"]
    finish = df.groupby("run").depart.transform("max")
    label = pd.Series("drop", index=df.index)
    for start, end, name in zip(
        ["start", "validation", "calibration", "test"],
        ["validation", "calibration", "test", "end"],
        ["train", "validation", "calibration", "test"],
    ):
        belongs = (df.date >= cfg[start]) & (df.date < cfg[end])
        label.loc[belongs & ((finish < pd.Timestamp(cfg[end])) | (name == "test"))] = name
    return label


def minutes(series):
    return series.to_numpy(dtype="datetime64[m]").astype("int64")


def windows(group, times, values, query, when, width=None):
    """Binary search within an integer key. Both end points use left search to exclude ties at T."""
    stride = 10**7
    key = group.astype(np.int64) * stride + times
    order = key.argsort(kind="stable")
    sorted_keys = key[order]
    end = query.astype(np.int64) * stride + when
    hi = np.searchsorted(sorted_keys, end)
    lo = np.searchsorted(
        sorted_keys, end - width if width else query.astype(np.int64) * stride + times.min() - 1
    )
    prefix = np.r_[0.0, values[order].astype(float).cumsum()]
    count = hi - lo
    mean = np.divide(prefix[hi] - prefix[lo], count, out=np.full(len(hi), np.nan), where=count > 0)
    last = np.where(count > 0, values[order[hi - 1]], np.nan)
    return mean, count, last


def build(events, edges):
    df = events.reset_index(drop=True).copy()
    g = df.groupby("run", sort=False)
    idx = np.arange(len(df))
    df["split"] = split(df)
    df["pos"] = g.cumcount().astype("int32")
    df["length"] = g.delay.transform("size").astype("int32")
    end = idx - df.pos.to_numpy() + df.length.to_numpy() - 1
    valid = idx < end
    station = pd.factorize(df.station)[0]
    base = station.max() + 1
    section = station * base + station[np.minimum(idx + 1, end)]
    start = minutes(pd.to_datetime(df.date))
    origin = start.min()
    # Fixed calendar origin keeps every grouped key inside its own time interval.
    t = minutes(df.depart) - origin
    # An out-of-order clock must not make a later stop visible to its own train.
    # Keep the original labels. Only delay when the network can use an observation.
    latest = minutes(g.depart.cummax()) - origin
    arrival = minutes(df.actual) - origin
    available = np.where(df.pos.to_numpy() == 0, arrival, np.maximum(arrival, np.roll(latest, 1)))
    delay = df.delay.to_numpy()
    key = pd.factorize(pd.MultiIndex.from_frame(df[["train", "station"]]))[0]
    # Freeze history at the service midnight, using only fully finished journeys.
    df["usual"] = windows(key, latest[end], delay, key, start - origin)[0].astype("float32")
    df["peak_before"] = df.delay.groupby(df.run).cummax().groupby(df.run).shift().astype("float32")
    df["halts"] = (
        ((df.leave - df.scheduled).dt.total_seconds() / 60)
        .groupby(df.run)
        .cumsum()
        .astype("float32")
    )
    df["last_section"] = windows(
        section[valid], available[idx[valid] + 1], delay[idx[valid] + 1], section, t
    )[2].astype("float32")
    total = np.zeros(len(df))
    counts = np.zeros(len(df), dtype="int32")
    for k in (1, 2, 3):
        targets = idx + k
        ok = targets <= end
        mean, count, _ = windows(station, available, delay, station[targets[ok]], t[ok], 120)
        total[ok] += np.nan_to_num(mean) * count
        counts[ok] += count.astype("int32")
    df["recent_mean"] = np.divide(
        total, counts, out=np.full(len(df), np.nan), where=counts > 0
    ).astype("float32")
    df["recent_count"] = counts
    lookup = edges.groupby(["from", "to"]).ntrains.max()
    # IRN_edges stores an undirected link once, with the lower station code first.
    current, following = df.station, g.station.shift(-1)
    reverse = current.gt(following.fillna(""))
    links = pd.MultiIndex.from_arrays(
        [current.mask(reverse, following), following.mask(reverse, current)]
    )
    df["traffic"] = lookup.reindex(links).to_numpy(dtype="float32")
    names = df.service.str.lower()
    patterns = [
        "rajdhani",
        "shatabdi",
        "vande bharat",
        "duronto",
        r"superfast|super fast|\bsf\b",
        r"express|\bexp\b",
        r"special|\bspl\b",
    ]
    df["kind"] = np.select(
        [names.str.contains(p) for p in patterns], range(len(patterns)), default=len(patterns)
    ).astype("int8")
    df["zone_id"] = pd.factorize(df.zone, sort=True)[0].astype("int16")
    return df


def pairs(df, split_name, sample=False):
    rows = np.flatnonzero((df.split == split_name) & (df.pos + 1 < df.length))
    remaining = (df.length - df.pos - 1).to_numpy()[rows]
    if sample:
        rng = np.random.default_rng(SEED)
        steps = np.column_stack(
            [np.full(len(rows), n) for n in (1, 3, 5)]
            + [remaining]
            + [rng.integers(1, remaining + 1) for _ in range(2)]
        )
        steps.sort(axis=1)
        where, col = np.where(
            (steps <= remaining[:, None]) & (np.diff(steps, axis=1, prepend=0) > 0)
        )
        return rows[where], rows[where] + steps[where, col]
    i = np.repeat(rows, remaining)
    offsets = np.arange(len(i)) - np.repeat(remaining.cumsum() - remaining, remaining)
    return i, i + 1 + offsets


class Matrix:
    def __init__(self, df):
        self.df = df
        self.a = {
            col: df[col].to_numpy()
            for col in [
                "pos",
                "length",
                "delay",
                "distance",
                "peak_before",
                "usual",
                "halts",
                "kind",
                "zone_id",
                *NETWORK[:-1],
            ]
        }
        self.sch = minutes(df.scheduled)
        self.dep = minutes(df.leave)

    def make(self, i, j, override=None):
        a = self.a

        def lag(k):
            return np.where(a["pos"][i] >= k, a["delay"][np.maximum(0, i - k)], np.nan)

        current = a["delay"][i] if override is None else np.full(len(i), override)
        t = self.dep[i] + current
        km = a["distance"][j] - a["distance"][i]
        duration = self.sch[j] - self.dep[i]
        previous = lag(1)
        values = dict(
            current=current,
            prev1=previous,
            prev2=lag(2),
            prev3=lag(3),
            trend=current - previous,
            origin=np.where(a["pos"][i] == 0, current, a["delay"][i - a["pos"][i]]),
            peak=np.fmax(current, a["peak_before"][i]),
            stops=j - i,
            km=km,
            minutes=duration,
            speed=60 * km / np.maximum(duration, 1),
            halt_minutes=a["halts"][j - 1] - a["halts"][i],
            progress=a["pos"][i] / (a["length"][i] - 1),
            kind=a["kind"][i],
            hour=t // 60 % 24,
            weekday=(t // 1440 + 3) % 7,
            usual_change=a["usual"][j] - a["usual"][i],
            usual_target=a["usual"][j],
            usual_section=a["usual"][i + 1] - a["usual"][i],
            last_section=a["last_section"][i],
            recent_mean=a["recent_mean"][i],
            recent_count=a["recent_count"][i],
            traffic=a["traffic"][i],
            zone=a["zone_id"][i],
        )
        return pd.DataFrame(values, dtype="float32")


def baselines(df, i, j):
    current = df.delay.to_numpy()[i]
    usual = df.usual.to_numpy()
    history = usual[j]
    change = history - usual[i]
    return {
        "Timetable": np.zeros(len(i)),
        "Persistence": current,
        "Station history": np.where(np.isnan(history), current, history),
        CHANGE_BASELINE: np.maximum(0, current + np.nan_to_num(change, nan=0.0)),
    }


def scores(errors):
    err = np.abs(np.asarray(errors, dtype=float))
    return dict(
        mae=round(err.mean(), 4),
        rmse=round(np.sqrt(np.mean(err**2)), 4),
        **{f"within_{k}": round(float(np.mean(err <= k)), 5) for k in (5, 10, 15)},
    )


def run():
    df = build(pd.read_parquet(DATA / "events.parquet"), pd.read_parquet(DATA / "edges.parquet"))
    df.to_parquet(DATA / "state.parquet", index=False)
    i, j = pairs(df, "test")
    results = {k: scores(v - df.delay.to_numpy()[j]) for k, v in baselines(df, i, j).items()}
    backwards = df.actual < df.groupby("run").depart.shift()
    record(
        split_runs=df.groupby("split").run.nunique().to_dict(),
        test_pairs=len(i),
        baselines=results,
        traffic_lookup={
            "sections": int((df.pos + 1 < df.length).sum()),
            "matched": int(df.traffic.notna().sum()),
        },
        backwards_arrivals={
            "all_dates": int(backwards.sum()),
            "test": int((backwards & df.split.eq("test")).sum()),
        },
    )
    pd.DataFrame(results).T.to_csv(REPORTS / "baselines.csv")


BANDS = ["1", "2–3", "4–6", "7–10", "11+"]


def bands(stops):
    return np.searchsorted([1, 3, 6, 10], stops)
