"""Run with python -m raileta sensitivity after the main evaluation. No training or data writes."""

import zipfile
from pathlib import Path

import numpy as np

from raileta import CONFIG, REPORTS, read_metrics, record
from raileta.data import ROOT, complete_routes, order_violations
from raileta.features import CHANGE_BASELINE, Matrix, baselines, build, pairs
from raileta.inference import load_models
from raileta.train import bounds, values


def journey_profile(rows):
    """Average within a journey before averaging journeys so long routes get equal weight."""
    runs = rows.groupby("run").delay.agg(["size", "mean", "last"])
    return {
        "journeys": len(runs),
        "mean_stops": float(runs["size"].mean()),
        "mean_journey_delay_min": float(runs["mean"].mean()),
        "mean_destination_delay_min": float(runs["last"].mean()),
        "mean_stop_delay_min": float(rows.delay.mean()),
    }


def evaluate(events, edges, models, padding, batch_size=150_000):
    flagged = order_violations(events).to_numpy()
    # Rebuild once across all service dates. Splitting groups first would change the inputs.
    state = build(events, edges)
    matrix = Matrix(state)
    i, j = pairs(state, "test")
    delays = state.delay.to_numpy()
    truth = delays[j]
    errors = np.empty(len(i))
    covered = np.empty(len(i), dtype=bool)
    for start in range(0, len(i), batch_size):
        part = slice(start, start + batch_size)
        X = matrix.make(i[part], j[part])
        point, low, high = values(models, X)
        low, high = bounds(X, low, high, padding)
        errors[part] = np.abs(point - truth[part])
        covered[part] = (low <= truth[part]) & (truth[part] <= high)

    persistence = np.abs(delays[i] - truth)
    change = np.abs(baselines(state, i, j)[CHANGE_BASELINE] - truth)
    test = state.split.eq("test").to_numpy()
    result = {"all_dates": {}, "test": {}}
    for name, mask in (
        ("unflagged", ~flagged),
        ("flagged", flagged),
        ("combined", np.ones_like(test)),
    ):
        selected = mask[i]
        result["all_dates"][name] = journey_profile(state.loc[mask])
        result["test"][name] = {
            **journey_profile(state.loc[test & mask]),
            "pairs": int(selected.sum()),
            "model_mae": float(errors[selected].mean()),
            "persistence_mae": float(persistence[selected].mean()),
            "change_mae": float(change[selected].mean()),
            "coverage": float(covered[selected].mean()),
        }
    return result


def report(result):
    rows = [
        "# All complete journeys by order flag",
        "",
        "Run `python -m raileta sensitivity` from the project root with the original archive "
        "and the frozen point and interval models. The command reuses the saved calibration "
        "padding and the main test dates.",
        "",
        "The order flag identifies backward timestamps or distance, or nonpositive scheduled "
        "section duration. The main model uses both groups. The flag only separates results "
        "after prediction. The change baseline adds the usual delay change to the current "
        "delay and floors the result at zero. All MAEs are in minutes.",
        "",
        "## Test forecasts",
        "",
        "| Group | Journeys | Pairs | LightGBM MAE | Change MAE | Persistence MAE | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in result["test"].items():
        rows.append(
            f"| {name.title()} | {r['journeys']:,} | {r['pairs']:,} | {r['model_mae']:.2f} "
            f"| {r['change_mae']:.2f} | {r['persistence_mae']:.2f} | {r['coverage']:.2%} |"
        )
    rows += [
        "",
        "The combined row is the headline evaluation. Every departure–target pair has equal "
        "weight. The unflagged row uses the current model, trained on all complete journeys. "
        "The older cleaned subset experiment used different training data and features.",
        "",
        "## Journey characteristics",
        "",
        "| Period | Group | Journeys | Mean stops | Mean journey delay (min) | "
        "Mean destination delay (min) | Mean stop delay (min) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for scope, label in (("test", "Test"), ("all_dates", "All dates")):
        for name, r in result[scope].items():
            rows.append(
                f"| {label} | {name.title()} | {r['journeys']:,} | {r['mean_stops']:.2f} "
                f"| {r['mean_journey_delay_min']:.2f} | {r['mean_destination_delay_min']:.2f} "
                f"| {r['mean_stop_delay_min']:.2f} |"
            )
    rows += [
        "",
        "Length counts stops including both endpoints. Mean journey delay gives each trip "
        "equal weight after averaging its stop delays. Mean stop delay weights each stop "
        "equally. The all-dates rows cover every complete route before temporal splitting.",
        "",
        "Some reconstructed timestamps conflict with route order. The replay cannot establish "
        "accuracy on a live feed.",
    ]
    return "\n".join(rows) + "\n"


def run():
    main = read_metrics()
    models, meta = load_models()
    if main.get("training") != meta or main.get("periods") != CONFIG["data"]:
        raise ValueError("Use the same frozen models and data settings as the main evaluation.")
    with zipfile.ZipFile(Path("data/raw") / CONFIG["data"]["archive"]) as archive:
        events, edges, audit = complete_routes(zipfile.Path(archive) / ROOT)
    if any(main["audit"][key] != value for key, value in audit.items()):
        raise ValueError("The source archive differs from the main audit.")
    print("Rebuilding features across all complete journeys and scoring frozen models.", flush=True)
    result = evaluate(events, edges, models, meta["padding"])
    combined = result["test"]["combined"]
    if (
        result["all_dates"]["flagged"]["journeys"] != main["audit"]["invalid_order_runs"]
        or combined["journeys"] != main["split_runs"]["test"]
        or combined["pairs"] != main["test_pairs"]
        or round(combined["persistence_mae"], 4) != main["baselines"]["Persistence"]["mae"]
        or round(combined["change_mae"], 4) != main["baselines"][CHANGE_BASELINE]["mae"]
        or round(combined["model_mae"], 4) != main["evaluation"]["scores"]["LightGBM"]["mae"]
        or combined["coverage"] != main["evaluation"]["coverage"]
    ):
        raise ValueError("The combined groups do not reproduce the full evaluation.")
    summary = report(result)
    record(sensitivity=result)
    (REPORTS / "filter_sensitivity.md").write_text(summary, encoding="utf-8")
    print(summary)
