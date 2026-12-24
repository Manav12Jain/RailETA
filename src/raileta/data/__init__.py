"""Audit the archive and build an event table in timetable stop order."""

import json
import zipfile
from pathlib import Path


import pandas as pd
from raileta import CONFIG, DATA, REPORTS, record

KEY = ["train", "date"]
ROOT = "Indian-Railway-Network-and-Delays"
FILES = [
    "train_routes_Sep2024.csv",
    "IRN_edges.csv",
    "train_routes_delays_Sep2024.csv",
    "stations_zones_mapping.json",
    "train_delays_Sep2024.json",
]


def extract():
    raw = Path("data/raw")
    folder = raw / ROOT
    folder.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(raw / CONFIG["data"]["archive"]) as archive:
        for name in FILES:
            archive.extract(f"{ROOT}/{name}", raw)
    return folder


def clock(values):
    # Parse each distinct 12-hour clock once. Preserve station codes such as NA elsewhere.
    clocks = pd.Series(values.unique())
    minutes = pd.to_datetime(clocks, format="%I:%M %p")
    return values.map(dict(zip(clocks, minutes.dt.hour * 60 + minutes.dt.minute))).astype("int32")


def clock_audit(df):
    """Compare recorded and reconstructed clocks before the journey order check."""
    offsets = {}
    stats = {}
    for name, recorded, timestamp in (
        ("arrival", df.act_arr, df.actual),
        ("departure", df.act_dep, df.depart),
    ):
        difference = clock(recorded) - (timestamp.dt.hour * 60 + timestamp.dt.minute)
        # The source has no clock dates. Take the shortest signed gap across midnight.
        gap = (difference + 720) % 1440 - 720
        offsets[name] = gap
        stats[name] = {
            "signed_minutes": {
                str(minutes): int(count)
                for minutes, count in gap.value_counts().sort_index().items()
            },
            "midnight_wraps": int(gap.ne(difference).sum()),
        }
    arrival = offsets["arrival"].ne(0)
    departure = offsets["departure"].ne(0)
    both = arrival & departure
    stats["both_mismatch"] = int(both.sum())
    stats["both_mismatch_zero_delay"] = int((both & df.arr_delay.eq(0) & df.dep_delay.eq(0)).sum())
    return {
        "arrival_mismatches": int(arrival.sum()),
        "departure_mismatches": int(departure.sum()),
        "clock_offsets": stats,
    }


def clock_table(stats):
    arrivals = stats["arrival"]["signed_minutes"]
    departures = stats["departure"]["signed_minutes"]
    rows = [
        "| Recorded minus reconstructed (min) | Arrival rows | Departure rows |",
        "|---:|---:|---:|",
    ]
    for key in sorted(arrivals.keys() | departures.keys(), key=int):
        label = f"{int(key):+d}" if int(key) else "0"
        rows.append(f"| {label} | {arrivals.get(key, 0):,} | {departures.get(key, 0):,} |")
    return "\n".join(rows)


def timestamps(frame):
    df = frame.sort_values(KEY + ["seq"]).reset_index(drop=True)
    a, b = clock(df.sch_arr), clock(df.sch_dep)
    same = df.run.eq(df.run.shift())
    overnight_halt = (b < a).astype(int)
    rollover = (same & (a < b.shift())).astype(int)
    day = (rollover + overnight_halt).groupby(df.run).cumsum()
    midnight = pd.to_datetime(df.date) + pd.to_timedelta(day, unit="D")
    df["scheduled"] = midnight + pd.to_timedelta(a - 1440 * overnight_halt, unit="m")
    df["leave"] = midnight + pd.to_timedelta(b, unit="m")
    df["actual"] = df.scheduled + pd.to_timedelta(df.arr_delay, unit="m")
    df["depart"] = df.leave + pd.to_timedelta(df.dep_delay, unit="m")
    return df


def complete_routes(root):
    """Read complete, unambiguous routes from a directory or a read-only ZIP path."""

    def load(i):
        with (root / FILES[i]).open("rb") as source:
            return pd.read_csv(source, keep_default_na=False)

    r, e, d = load(0), load(1), load(2)
    zones = json.loads((root / FILES[3]).read_text(encoding="utf-8"))
    if not d.arr_delay.equals(d.dep_delay):
        raise ValueError("Different arrival and departure delay fields. Revisit delay definition.")
    limit = CONFIG["data"]["extreme_minutes"]
    info = dict(
        rows=len(d),
        trains=d.train.nunique(),
        stations=d.station.nunique(),
        journeys=d.groupby(KEY).ngroups,
        route_rows=len(r),
        edges=len(e),
        zone_codes=len(zones),
        first=d.date.min(),
        last=d.date.max(),
        duplicate_rows=d.duplicated().sum(),
        duplicate_keys=d.duplicated(KEY + ["station"]).sum(),
        duplicate_routes=r.duplicated().sum(),
        missing={
            name: {c: int(n) for c, n in (table == "").sum().items() if n}
            for name, table in [("delays", d), ("routes", r), ("edges", e)]
        },
        unequal_delays=(d.arr_delay != d.dep_delay).sum(),
        minimum=int(d.arr_delay.min()),
        maximum=int(d.arr_delay.max()),
        extreme_minutes=limit,
        extreme=(d.arr_delay >= limit).sum(),
    )
    r = r.rename(
        columns={
            "trainNumber": "train",
            "station_code": "station",
            "stnSerialNumber": "seq",
            "station_name": "name",
            "trainName": "service",
        }
    )
    keys = ["train", "station"]
    ambiguous = r.duplicated(keys, False) | r.duplicated(["train", "seq"], False)
    df = d.merge(r.drop_duplicates(keys), how="left", on=keys, validate="many_to_one")
    del d
    info.update(
        ambiguous_trains=r.loc[ambiguous, "train"].nunique(),
        unmatched=df.seq.isna().sum(),
        schedule_differences=(
            (df.sch_arr.ne(df.arrivalTime) | df.sch_dep.ne(df.departureTime)) & df.seq.notna()
        ).sum(),
    )
    df["run"] = df.groupby(KEY).ngroup().astype("int32")
    invalid = (
        df.seq.isna() | df.train.isin(r.train[ambiguous]) | df.duplicated(KEY + ["station"], False)
    )
    incomplete = df.groupby("run").train.transform("size") != df.train.map(
        r.groupby("train").size()
    )
    df = timestamps(df[~(invalid | incomplete).groupby(df.run).transform("any")])

    info.update(
        matched_checked=len(df),
        **clock_audit(df),
        overnight_journeys=(df.leave.dt.normalize() > pd.to_datetime(df.date))
        .groupby(df.run)
        .any()
        .sum(),
    )
    df["zone"] = df.station.map(zones).fillna("Unknown")
    df["name"] = df.name.where(df.name != "", df.station)
    df["seq"] = df.seq.astype("int16")
    df["delay"] = df.dep_delay.astype("int32")
    df["distance"] = df.distance.astype("float32")
    keep = KEY + [
        "station",
        "name",
        "service",
        "seq",
        "run",
        "distance",
        "zone",
        "delay",
        "scheduled",
        "leave",
        "actual",
        "depart",
    ]
    return df[keep], e, info


def order_violations(df):
    """Flag the entire journey if any consecutive stops fail the audit's order check."""
    backwards = df.run.eq(df.run.shift()) & (
        (df.actual < df.depart.shift())
        | (df.distance < df.distance.shift())
        | (df.scheduled <= df.leave.shift())
    )
    return df.run.isin(df.run[backwards])


def run():
    df, e, info = complete_routes(extract())
    df["order_flag"] = order_violations(df)
    info["invalid_order_runs"] = df.run[df.order_flag].nunique()
    info.update(
        kept_rows=len(df), kept_runs=df.run.nunique(), missing_zone=(df.zone == "Unknown").sum()
    )
    DATA.mkdir(exist_ok=True, parents=True)
    df.to_parquet(DATA / "events.parquet", index=False)
    e.to_parquet(DATA / "edges.parquet", index=False)
    record(audit=info)
    (REPORTS / "data_audit.md").write_text(
        """# RailETA data audit

Source period {first} to {last}. The delay CSV contains {rows:,} observations across {journeys:,} train/date journeys, {trains:,} trains and {stations:,} station codes. The timetable contains {route_rows:,} rows. The graph has {edges:,} edges and the mapping has {zone_codes:,} codes. The nested delay JSON is excluded.

## Integrity

* Blank cells by file and column (empty mappings mean none) — `{missing}`. Empty display names fall back to station codes. Unknown zones among retained rows total {missing_zone:,}.
* Exact duplicates — {duplicate_rows:,} delay rows and {duplicate_routes:,} route rows. Duplicate train/date/station keys — {duplicate_keys:,}.
* {unmatched:,} observations have no matching train/station. {ambiguous_trains:,} trains repeat station codes or serial numbers. Exclude those trains and journeys with unmatched, duplicate or incomplete routes.
* {schedule_differences:,} matched rows differ from the generic schedule in at least one clock field. Use the journey's scheduled times and the route's serial order.
* Delay ranges from {minimum} to {maximum:,} minutes, including {extreme:,} observations at or above {extreme_minutes} minutes. No automatic clipping. Arrival and departure delays differ on {unequal_delays:,} rows. Discard within-stop delay change.

## Clock reconstruction

{overnight_journeys:,} journeys cross a scheduled midnight under a single date key. Interpret date as the service start date. Walk scheduled arrivals and departures in serial order, including overnight halts. Add the reported delay to each scheduled timestamp in local railway time.

Before applying the order check, the audit compared {matched_checked:,} complete, unambiguous observations. It found {arrival_mismatches:,} arrival mismatches and {departure_mismatches:,} departure mismatches.

{offset_table}

Positive values mean the recorded clock is later. The audit uses the shortest signed clock difference because the raw clocks omit calendar dates. This accounts for {clock_offsets[arrival][midnight_wraps]:,} arrival and {clock_offsets[departure][midnight_wraps]:,} departure comparisons across midnight.

Both clocks differ from the reconstruction on {clock_offsets[both_mismatch]:,} of the same rows. On {clock_offsets[both_mismatch_zero_delay]:,} of those rows, both delay fields report zero. The data do not establish why the fields disagree or which is more accurate. The replay keeps scheduled time plus reported delay.

## Journey order

Keep all {kept_runs:,} complete, unambiguous journeys ({kept_rows:,} observations) before time splitting. The audit flags {invalid_order_runs:,} journeys with backwards movement in time or distance or nonpositive scheduled section duration. They remain in timetable stop order, with the reconstructed timestamps unchanged. The flag is for analysis only.
""".format(offset_table=clock_table(info["clock_offsets"]), **info),
        encoding="utf-8",
    )
