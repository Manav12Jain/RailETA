"""Optional public coordinates, drift summary and a validation-only weather experiment."""

from pathlib import Path
import json
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
from raileta import DATA, REPORTS, MODELS, CONFIG, read_metrics, record
from raileta.features import Matrix, pairs, SEED
from raileta.train import fit, predict


def locations():
    path = Path("data/raw/stations.json")
    if not path.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/datameet/railways/master/stations.json", path
        )
    records = []
    for feature in json.loads(path.read_text(encoding="utf-8"))["features"]:
        if feature["geometry"]:
            lon, lat = feature["geometry"]["coordinates"][:2]
            if 6 < lat < 38 and 66 < lon < 99:
                records.append((feature["properties"]["code"], lon, lat))
    coords = pd.DataFrame(records, columns=["station", "longitude", "latitude"]).drop_duplicates(
        "station"
    )
    coords.to_parquet(DATA / "coordinates.parquet", index=False)
    return coords


def subset(df, part, n):
    i, j = pairs(df, part, part == "train")
    select = np.random.default_rng(SEED).choice(len(i), min(n, len(i)), replace=False)
    a, b = i[select], j[select]
    return Matrix(df).make(a, b), df.delay.to_numpy()[b] - df.delay.to_numpy()[a], df.iloc[a]


def drift(df):
    # Same all-horizon sampling policy in both periods.
    frames = []
    for name in ("train", "test"):
        i, j = pairs(df, name)
        sub = np.random.default_rng(SEED).choice(len(i), 100000, replace=False)
        frame = Matrix(df).make(i[sub], j[sub])
        frames.append(frame)
        del i, j
    train, test = frames
    diff = pd.DataFrame(
        {
            "train_mean": train.mean(),
            "test_mean": test.mean(),
            "train_missing": train.isna().mean(),
            "test_missing": test.isna().mean(),
            "standardized_gap": (
                (test.mean() - train.mean()) / train.std().replace(0, np.nan)
            ).abs(),
        }
    )
    diff = diff.drop(index=["zone", "kind"]).sort_values("standardized_gap", ascending=False)
    diff.to_csv(REPORTS / "drift.csv")
    info = {
        "rows_per_split": len(train),
        "largest_shift": diff.index[0],
        "gap": float(diff.standardized_gap.iloc[0]),
    }
    (REPORTS / "drift.md").write_text(f"""# Feature drift

Compare {len(train):,} uniformly sampled departure and target pairs from each of training and test. The largest absolute gap in means is {info["gap"]:.3f} training standard deviations for {diff.index[0]}. See [all continuous features](drift.csv). Missing rates use all sampled pairs. Category IDs have no meaningful average and are omitted. A small shift in means cannot rule out changing tails or changes in the relationship to delay.
""")
    return info


def weather(df, coords):
    """Compare prior-hour weather against matched rows at the busiest training stations."""
    cache = Path("data/raw/meteo.json")
    popular = df.loc[df.split == "train", "station"].value_counts().head(12)
    sites = coords.set_index("station").reindex(popular.index).dropna()
    # The busiest stations can change when the eligible journeys change.
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    if set(cached) != set(sites.index):
        params = dict(
            latitude=",".join(str(round(x, 3)) for x in sites.latitude),
            longitude=",".join(str(round(x, 3)) for x in sites.longitude),
            start_date=CONFIG["data"]["start"],
            end_date=CONFIG["data"]["calibration"],
            timezone="Asia/Kolkata",
            hourly="temperature_2m,precipitation",
        )
        url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=40) as r:
            raw = json.load(r)
        cached = dict(zip(sites.index, raw, strict=True))
        cache.write_text(json.dumps(cached))
    frames = []
    for station, location in cached.items():
        h = pd.DataFrame(location["hourly"])
        h["station"] = station
        h["time"] = pd.to_datetime(h.time)
        frames.append(h)
    weather = pd.concat(frames).set_index(["station", "time"])

    def samples(part):
        x, y, events = subset(df, part, 350000)
        query = pd.MultiIndex.from_arrays(
            [events.station, events.depart.dt.floor("h") - pd.Timedelta(hours=1)]
        )
        extra = weather.reindex(query).reset_index(drop=True)
        keep = extra.notna().all(axis=1)
        return pd.concat([x, extra], axis=1)[keep], y[keep]

    X, y = samples("train")
    V, v = samples("validation")
    meta = read_metrics()["training"]
    results = {}
    for name, features in [("control", meta["features"]), ("weather", list(X))]:
        model = fit(X[features], y, meta["best_params"], meta["rounds"])
        delta = predict(model, V[features])
        point = np.maximum.reduce([delta, -V.current.to_numpy(), -V.minutes.to_numpy()])
        results[name] = float(abs(v - point).mean())
    info = dict(
        stations=len(sites),
        train_pairs=len(y),
        validation_pairs=len(v),
        mae=results,
        improved=results["weather"] < results["control"],
        features=list(X),
        training_start=meta["training_start"],
        training_end_exclusive=meta["training_end_exclusive"],
    )
    if info["improved"]:
        model.save_model(str(MODELS / "weather.txt"))
        (MODELS / "weather.json").write_text(json.dumps(info, indent=2))
    return info


def run():
    df = pd.read_parquet(DATA / "state.parquet")
    coords = locations()
    mapped = df.station[df.split == "test"].isin(coords.station)
    record(drift=drift(df), map=dict(test_fraction=float(mapped.mean()), codes=len(coords)))
    record(weather=weather(df, coords))


if __name__ == "__main__":
    run()
