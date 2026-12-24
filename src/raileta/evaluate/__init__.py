"""Report results for every eligible test pair without holding a full test matrix."""

import time
import numpy as np
import pandas as pd
from raileta import CONFIG, DATA, REPORTS, record, read_metrics
from raileta.features import Matrix, pairs, baselines, bands, BANDS, TYPES, scores
from raileta.train import values, bounds, track
from raileta.inference import load_models, active_pairs


def demo_results():
    """Compare the dashboard's rounded forecasts with reconstructed arrivals."""
    from raileta.inference.service import Service, stamp

    service = Service()
    train, date, station = 12303, "2024-09-27", "DGR"
    if (train, date) not in service.idx:
        return {}
    trip = service.journey(train, date).set_index("station")

    def at_stop(code):
        forecasts = service.forecast(train, date, code)
        for prediction in (forecasts[0], forecasts[-1]):
            actual = trip.loc[prediction["station"], "actual"]
            prediction["actual"] = stamp(actual)
            delta = pd.Timestamp(prediction["eta"]) - actual
            prediction["signed_error_min"] = int(delta.total_seconds() / 60)
        return {
            "station": code,
            "departure": stamp(trip.loc[code, "depart"]),
            "delay": int(trip.loc[code, "delay"]),
            "targets": len(forecasts),
            "next": forecasts[0],
            "destination": forecasts[-1],
        }

    first = at_stop(station)
    second = at_stop(first["next"]["station"])
    return {"train": train, "date": date, "stops": len(trip), "departures": [first, second]}


def plots(summary, groups, importance):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#142d44",
            "axes.titleweight": "bold",
        }
    )
    horizon = pd.DataFrame(groups["stops"]).T
    for name, title, series, unit in [
        (
            "baselines",
            "Mean absolute error",
            pd.Series({k: v["mae"] for k, v in summary.items()}),
            "Minutes",
        ),
        ("horizon", "Error by stops ahead", horizon.mae, "Minutes"),
        (
            "coverage",
            "Interval coverage by stops ahead",
            horizon.coverage * 100,
            "Share inside window (%)",
        ),
        (
            "importance",
            "Largest average model contributions",
            pd.Series(importance).head(7),
            "Mean absolute SHAP (minutes)",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(7.6, 4.15), layout="constrained")
        bars = ax.barh(series.index, series.values, color="#137e79")
        ax.invert_yaxis()
        ax.set_xlim(0, max(series.max() * 1.22, 1))
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_title(title, loc="left", pad=16)
        ax.set_xlabel(unit)
        if name == "coverage":
            ax.axvline(
                (1 - CONFIG["model"]["alpha"]) * 100,
                linestyle="--",
                color="#db702a",
                label="Target",
            )
            ax.legend(loc="lower left")
        fig.savefig(REPORTS / f"{name}.png", dpi=150)
        plt.close(fig)


def run():
    df = pd.read_parquet(DATA / "state.parquet")
    matrix = Matrix(df)
    models, meta = load_models()
    i, j = pairs(df, "test")
    y = df.delay.to_numpy()[j]
    results = []
    for start in range(0, len(i), 150000):
        chunk = slice(start, start + 150000)
        X = matrix.make(i[chunk], j[chunk])
        p, raw_low, h = values(models, X)
        low, high = bounds(X, raw_low, h, meta["padding"])
        results.append(np.column_stack([p, low, high, (y[chunk] >= raw_low) & (y[chunk] <= h)]))
    p, lo, hi, raw = np.vstack(results).T
    covered = (y >= lo) & (y <= hi)
    errors = {k: v - y for k, v in baselines(df, i, j).items()}
    summary = {k: scores(v) for k, v in errors.items()}
    assert summary == read_metrics()["baselines"]
    summary["LightGBM"] = scores(p - y)
    mae = summary["LightGBM"]["mae"]
    improvement = {k: round(100 * (1 - mae / summary[k]["mae"]), 3) for k in errors}
    groups = {}
    for label, ids, names in [
        ("stops", bands(j - i), BANDS),
        (
            "delay",
            np.searchsorted([0, 15, 60, 120], df.delay.to_numpy()[i]),
            ["0", "1–15", "16–60", "61–120", "121+"],
        ),
        ("type", df.kind.to_numpy()[i], TYPES),
        ("zone", df.zone_id.to_numpy()[i], sorted(df.zone.unique())),
    ]:
        groups[label] = {}
        for code, name in enumerate(names):
            mask = ids == code
            if not mask.any():
                continue
            res = scores((p - y)[mask])
            comparisons = {k: round(abs(v[mask]).mean(), 4) for k, v in errors.items()}
            groups[label][name] = dict(
                **res,
                n=int(mask.sum()),
                coverage=round(covered[mask].mean(), 5),
                baseline_mae=comparisons,
                lost_to=[k for k, v in comparisons.items() if v < res["mae"]],
            )
    idx = np.random.default_rng(CONFIG["model"]["seed"]).choice(
        len(i), min(len(i), 3000), replace=False
    )
    X = matrix.make(i[idx], j[idx])
    shap = models[0].predict(X, pred_contrib=True, num_threads=4)[:, :-1]
    importance = dict(sorted(zip(X.columns, np.mean(abs(shap), axis=0)), key=lambda x: -x[1]))
    moment = pd.Timestamp(CONFIG["data"]["test"]) + pd.Timedelta(hours=12)
    start = time.perf_counter()
    a, b = active_pairs(df, moment)
    values(models, matrix.make(a, b))
    timing = dict(
        at=str(moment),
        trains=len(np.unique(a)),
        targets=len(b),
        seconds=round(time.perf_counter() - start, 4),
    )
    metrics = dict(
        scores=summary,
        improvement_pct=improvement,
        coverage=covered.mean(),
        raw_coverage=raw.mean(),
        mean_width=float((hi - lo).mean()),
        timing=timing,
        importance=importance,
        shap_rows=len(idx),
        groups=groups,
    )
    record(evaluation=metrics, demo=demo_results())
    plots(summary, groups, importance)
    track("Test", {"pairs": len(i)}, dict(mae=mae, coverage=covered.mean()))
    print("Scored", len(i), "pairs. Wrote plot files to", REPORTS)
