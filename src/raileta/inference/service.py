"""Serve the same trained models from either FastAPI or Streamlit."""

from functools import lru_cache
import numpy as np
import pandas as pd
from raileta import DATA, MODELS
from raileta.features import Matrix, bands
from raileta.train import values, bounds, predict
from . import load_models, active_pairs

LABELS = dict(
    current="Current delay",
    prev1="Delay one stop back",
    prev2="Delay two stops back",
    prev3="Delay three stops back",
    trend="Recent change in delay",
    origin="Starting delay",
    peak="Largest delay so far",
    stops="Stops remaining to target",
    km="Distance to target",
    minutes="Scheduled time to target",
    speed="Scheduled speed",
    halt_minutes="Scheduled halt time",
    progress="Route progress",
    kind="Service type",
    hour="Hour of departure",
    weekday="Day of week",
    usual_change="Past delay change on this stretch",
    usual_target="Typical delay at target",
    usual_section="Past change on next section",
    last_section="Last train on next section",
    recent_mean="Recent delays ahead",
    recent_count="Recent arrivals ahead",
    traffic="Section train count",
    zone="Railway zone",
)


def factors(model, X):
    contributions = model.predict(X, pred_contrib=True, num_threads=2)[:, :-1]
    return [
        [f"{LABELS[X.columns[k]]} {row[k]:+.1f} min" for k in abs(row).argsort()[::-1][:3]]
        for row in contributions
    ]


def stamp(timestamp):
    return pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M")


class Service:
    def __init__(self, frame=None, artifacts=None):
        if frame is None:
            frame = pd.read_parquet(DATA / "state.parquet", filters=[("split", "=", "test")])
        self.df = frame.reset_index(drop=True)
        self.matrix = Matrix(self.df)
        self.models, self.meta = artifacts or load_models()
        self.catalog = self.df[["train", "service"]].drop_duplicates("train").sort_values("train")
        self.idx = self.df.groupby(["train", "date"]).indices
        self.codes = set(self.df.station)
        self.errors = None

    def search(self, q=""):
        match = self.catalog.train.astype(str).str.contains(
            q, regex=False
        ) | self.catalog.service.str.contains(q, case=False, regex=False)
        return self.catalog[match].head(100).to_dict("records")

    def runs(self, train):
        dates = sorted(date for number, date in self.idx if number == train)
        if not dates:
            raise ValueError("Unknown train in the test replay")
        return dates

    def journey(self, train, date=None):
        if date is None:
            date = self.runs(train)[0]
        rows = self.idx.get((train, date))
        if rows is None:
            raise ValueError("Train and service date unavailable in this replay")
        return self.df.iloc[rows]

    def route(self, train, date=None):
        frame = self.journey(train, date)
        return [
            dict(
                station=r.station,
                name=r.name,
                scheduled=stamp(r.scheduled),
                leave=stamp(r.leave),
                km=r.distance,
            )
            for r in frame.itertuples()
        ]

    def on_departure(self, event):
        return self.forecast(event.train, event.date, event.station, event.delay)

    def forecast(self, train, date, station, delay=None):
        trip = self.journey(train, date)
        index = trip.index[trip.station == station.upper()]
        if not len(index):
            raise ValueError("Station does not belong to this train")
        row = index[0]
        j = np.arange(row + 1, trip.index[-1] + 1)
        if not len(j):
            return []
        X = self.matrix.make(np.full(len(j), row), j, delay)
        point, low, high = values(self.models, X)
        low, high = bounds(X, low, high, self.meta["padding"])
        reasons = factors(self.models[0], X)
        output = []
        for n, r in enumerate(self.df.iloc[j].itertuples()):

            def at(minutes):
                return stamp(r.scheduled + pd.Timedelta(minutes=round(minutes)))

            output.append(
                dict(
                    station=r.station,
                    name=r.name,
                    scheduled=stamp(r.scheduled),
                    eta=at(point[n]),
                    earliest=at(low[n]),
                    latest=at(high[n]),
                    delay=round(float(point[n]), 2),
                    stops=n + 1,
                    factors=reasons[n],
                )
            )
        return output

    def chance(self, prediction, deadline):
        if self.errors is None:
            with np.load(MODELS / "errors.npz") as files:
                self.errors = {name: files[name] for name in files.files}
        group = str(bands(prediction["stops"]))
        errors = self.errors[group]
        slack = (
            pd.Timestamp(deadline) - pd.Timestamp(prediction["scheduled"])
        ).total_seconds() / 60
        chance = np.searchsorted(errors, slack - prediction["delay"], side="right") / len(errors)
        return dict(
            probability=float(chance) if slack >= 0 else 0.0,
            calibration_rows=len(errors),
            station=prediction["station"],
            eta=prediction["eta"],
        )

    def risk(self, train, date, station, target, deadline, delay=None):
        forecasts = self.forecast(train, date, station, delay)
        for p in forecasts:
            if p["station"] == target.upper():
                return self.chance(p, deadline)
        raise ValueError("Choose a target after the current station")

    def point(self, i, j):
        if not len(i):
            return np.array([])
        X = self.matrix.make(i, j)
        return np.maximum.reduce(
            [np.zeros(len(i)), X.current - X.minutes, X.current + predict(self.models[0], X)]
        )

    def overview(self, at, code=None):
        if code and code.upper() not in self.codes:
            raise ValueError("Unknown station code")
        moment = pd.Timestamp(at)
        if moment.tzinfo is not None:
            raise ValueError("Use local railway time without a UTC offset")
        df = self.df
        i, j = active_pairs(df, moment)
        ok = df.actual.to_numpy()[j] > moment.to_datetime64()
        if code:
            ok &= df.station.to_numpy()[j] == code.upper()
        i, j = i[ok], j[ok]
        if not len(i):
            return []
        point = self.point(i, j)
        has_prior = df.pos.to_numpy()[i] > 0
        change = np.full(len(i), np.nan)
        change[has_prior] = point[has_prior] - self.point(i[has_prior] - 1, j[has_prior])
        rows = pd.DataFrame(
            dict(
                train=df.train.to_numpy()[i],
                date=df.date.to_numpy()[i],
                current=df.station.to_numpy()[i],
                target=df.station.to_numpy()[j],
                scheduled=df.scheduled.to_numpy()[j],
                delay=point.round(1),
                change=change.round(1),
                moved=abs(change) > 15,
            )
        )
        rows["eta"] = (rows.scheduled + pd.to_timedelta(point.round(), unit="m")).dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        rows["scheduled"] = rows.scheduled.dt.strftime("%Y-%m-%d %H:%M")
        if code:
            rows = rows.sort_values("eta")
        else:
            # Show the destination, but flag a move at any still-unreached target.
            rows["moved"] = rows.groupby(["train", "date"]).moved.transform("max")
            rows = rows.drop_duplicates(["train", "date"], keep="last").sort_values(
                "delay", ascending=False
            )
        return rows.astype(object).where(rows.notna(), None).to_dict("records")

    def hotspots(self, by="station"):
        if by not in ("station", "zone", "hour"):
            raise ValueError("Group by station, zone or hour")
        key = self.df.scheduled.dt.hour.rename("hour") if by == "hour" else self.df[by]
        result = self.df.groupby(key).delay.agg(["mean", "size"]).reset_index().round(2)
        return result.sort_values(by if by == "hour" else "mean", ascending=by == "hour").to_dict(
            "records"
        )


@lru_cache(maxsize=1)
def service():
    return Service()
