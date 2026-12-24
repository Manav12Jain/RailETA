# RailETA

[![RailETA checks](https://github.com/Manav12Jain/RailETA/actions/workflows/check.yml/badge.svg)](https://github.com/Manav12Jain/RailETA/actions/workflows/check.yml)

**How much of a train’s current delay will remain at your stop?** RailETA uses each departure to update arrival estimates for all later stations. It provides an interval and explains which inputs most influenced each forecast. This is a replay of September 2024 records with no live feed.

**On Windows**, after setup, double-click [Start RailETA.cmd](Start%20RailETA.cmd). It uses only this project's `.venv`. Keep the console open while using the [local dashboard](http://127.0.0.1:8501). Stop it with Ctrl+C. If you move the project, recreate the environment in the new location. If you already started Docker Compose, open the dashboard directly.

[Model card](docs/MODEL_CARD.md) · [Evaluation results](reports/metrics.json) · [Verification](docs/CHECKS.md) · [Docker setup](docs/DEPLOY.md)

![A departure on the Poorva Express and its updated arrival times](docs/images/replay.png)

## Rebuild from the source archive

This repository contains source code, tests and evaluation summaries. Download the railway archive separately and train the models locally to use the dashboard. You can run the synthetic tests without the archive or trained models.

Start in the repository root. Check that `python --version` reports Python 3.11. Create the environment with `python -m venv .venv` (or `py -3.11 -m venv .venv` on Windows). Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. If activation is disabled, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below.

Install the dependencies and run the tests. Pytest skips the dashboard integration test until you build the replay data, station map and models.

```sh
python -m pip install -r requirements.txt -e .
python -m pytest -q
```

For the full replay, create `data/raw/` in the project root. Place `Indian-Railway-Network-and-Delays.zip` from [RSTGCN](https://github.com/KoyenaChowdhury/RSTGCN) there without extracting or renaming it. Run these commands in order.

```sh
python -m raileta audit
python -m raileta features
python -m raileta train
python -m raileta evaluate
python -m raileta sensitivity
python -m raileta app
```

Open [the dashboard](http://127.0.0.1:8501) and stop the server with Ctrl+C when finished. To exercise the station map and run the full dashboard test, run `python -m raileta.features.extra` after evaluation, then `python -m pytest -v tests/test_dashboard.py`. Check that `test_pages` passes. The [optional experiments](#optional-experiments) explain the external data downloads.

Run the optional HTTP service with `python -m raileta serve` in another terminal. Use [interactive API docs](http://127.0.0.1:8000/docs) to find a train and its service dates, then send the train number, date, current station code and optional delay in minutes to `POST /predict`. Use local Indian time. The API and dashboard show eligible test services. The station board only considers trains that have departed and have yet to arrive. The deadline estimate uses calibration errors at a similar horizon and excludes transfer time.

See [Docker Compose setup](docs/DEPLOY.md) to run both services locally. The [GitHub Actions workflow](.github/workflows/check.yml) checks formatting, lint, synthetic tests, Compose configuration and the Docker build. The [local verification record](docs/CHECKS.md) also covers the dashboard and API with trained models.

## How the pieces fit

```mermaid
flowchart LR
    A[Local RSTGCN archive] --> B[Route and clock audit]
    B --> C[Parquet events]
    C --> D[History and traffic at departure]
    D --> E[LightGBM training and validation]
    E --> F[Calibrated arrival windows]
    F --> G[Shared inference service]
    D --> G
    C --> H[Departure replay]
    H --> G
    G --> I[Streamlit dashboard]
    G --> J[FastAPI]
    E --> K[Local MLflow runs]
    F --> L[Test metrics and plots]
```

Configuration lives in `configs/rail.toml`. The source package is under `src/raileta`. The model predicts the delay change to each target. We add that change to the observed departure delay and add the result to the target schedule. Models use a floor of zero delay and cannot predict an arrival before the departure. LightGBM’s native TreeSHAP contributions explain the raw change. A what-if override keeps network conditions at the original observation.

## Held-out results

Across **3,315,430 forecasts** on all **9,699 complete test journeys**, LightGBM averaged **22.33 minutes** of absolute error. Current delay + usual_change averaged **25.37 minutes** and persistence averaged **27.96 minutes**. Arrival windows covered **82.36%** of outcomes.

The [evaluation record](reports/metrics.json) gives each departure–target pair equal weight. We trained on September 1–20, validated on 21–23, calibrated on 24–25 and tested on 26–30 of 2024. Earlier journeys that crossed a split boundary were excluded.

| Method | MAE, min | RMSE, min | Within 5 min | Within 10 min | Within 15 min |
|---|---:|---:|---:|---:|---:|
| Timetable | 36.71 | 91.71 | 45.3% | 52.3% | 58.6% |
| Persistence | 27.96 | 63.85 | 34.8% | 47.7% | 57.5% |
| Station history | 36.15 | 76.13 | 26.3% | 40.8% | 51.4% |
| Current delay + usual_change | 25.37 | 59.61 | 36.1% | 50.9% | 61.0% |
| LightGBM | 22.33 | 57.62 | 43.6% | 58.5% | 67.5% |
| Neural network (MLP) | 22.50 | 58.25 | 45.9% | 59.1% | 67.7% |
| Station graph model | 22.84 | 59.43 | 45.8% | 59.1% | 67.7% |

The change baseline predicts `max(0, current delay + usual_change)`. Here `usual_change` is the historical mean delay at the target minus the historical mean at the current stop, using completed runs of the same train. If either mean is missing, it carries the current delay forward.

LightGBM reduced mean absolute error (MAE) by **11.99%** versus the change baseline and **20.15%** versus persistence. MAE rose from 7.18 minutes at the next stop to 29.55 at 11+ stops ahead. On 1,420 Duronto pairs, the change baseline did slightly better at 39.86 minutes versus 40.29 for LightGBM.

Windows averaged 68.25 minutes wide. Calibration padding was 0 minutes, so the quantile models alone achieved 82.36% coverage against a target of 80%.

Removing network inputs raised MAE from 22.33 to 22.41 minutes. Removing history raised it to 25.44. LightGBM scored slightly better than the MLP (22.50 minutes) and the station graph model (22.84). These differences describe this test period. Removing both feature groups gave 25.63 minutes MAE.

![Test results on all complete journeys, including the change baseline](docs/images/performance.png)

### What does the order flag tell us?

The [audit](reports/data_audit.md) kept 57,347 complete, unambiguous journeys before splitting, including 15,748 with conflicting times, distances or scheduled section lengths. The flag describes a journey and never enters the model. The [group breakdown](reports/filter_sensitivity.md) scores the same frozen model on each group.

| Test group | Journeys | Forecast pairs | Model MAE | Change MAE | Persistence MAE | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Unflagged | 7,106 | 1,868,644 | 18.31 | 21.52 | 22.74 | 84.48% |
| Flagged | 2,593 | 1,446,786 | 27.51 | 30.34 | 34.71 | 79.61% |
| Combined | 9,699 | 3,315,430 | 22.33 | 25.37 | 27.96 | 82.36% |

All errors are in minutes. Flagged test journeys averaged 29.55 stops and 44.18 minutes of delay per journey. Unflagged journeys averaged 19.52 stops and 20.83 minutes. Long routes contribute more forecast pairs. Excluding the flagged group would favor easier trips.

The **earlier cleaned subset** experiment scored 17.85 minutes MAE on 1,868,644 pairs. It excluded flagged journeys from training and used the earlier feature code. The current model scores 18.31 minutes on those same unflagged pairs.

4,867 test arrivals have a reconstructed time before the preceding departure. To keep a later stop from leaking into its own forecast, traffic features use an arrival only after both its timestamp and all preceding departures have passed. The original timestamps and labels stay unchanged. Before the timing safeguard, the same complete-journey experiment measured 22.35 minutes MAE. The guarded run measured 22.33. Both use the same test pairs.

The railway network stores each link once. Looking up the station codes in sorted order matched 1,221,219 of 1,221,219 consecutive stop pairs in either direction.

### Replay speed

With the models loaded, forecasting 15,640 arrivals for 1,081 active trains took 0.2014 seconds at 12:00 IST on 26 September. This local benchmark excludes explanations and includes trains that started before the dashboard’s test dates.

## Optional experiments

```sh
python -m raileta.features.extra
python -m pip install -r requirements-compare.txt
python -m raileta compare
python -m raileta.train.graph
```

The first command builds the [drift report](reports/drift.md) and station coordinates. It fetches public coordinates and prior-hour weather on first use, caching them locally. Coordinates cover 96.44% of eligible test observations. On 8,927 validation pairs at 11 matched stations, adding prior-hour weather raised MAE from 27.24 to 27.45 minutes. The replay excludes weather.

The comparison requirements target CPU training on Windows or Linux. The graph model aggregates neighboring station embeddings over the supplied rail edges. After completing the experiments, run `python -m pytest -v -ra` with the local artifacts present.

## Limits and credit

The audit retained 1,278,566 of 1,282,325 stop records before splitting. Arrival and departure delays were identical throughout. We reconstruct timestamps from the schedule plus the reported delay.

On 59,147 of 1,278,566 checked rows, both recorded clocks were exactly +1 minute later than the reconstructed arrival and departure times. All affected rows reported zero delay. The cause is not established. We left the timestamps unchanged.

The static graph can reflect aggregate traffic for the study period. One month of long-distance services cannot establish performance through fog, festivals or disruptions. A future operational trial needs an authorized live event feed and new months for evaluation. See the [model card](docs/MODEL_CARD.md).

Railway data and research credit go to Koyena Chowdhury, Paramita Koley, Abhijnan Chakraborty and Saptarshi Ghosh for [RSTGCN](https://github.com/KoyenaChowdhury/RSTGCN), their railway delay prediction study in IEEE Transactions on Intelligent Transportation Systems. The archive, local features and trained files stay outside Git. Do not redistribute the full dataset. Station coordinates come from [DataMeet Railways](https://github.com/datameet/railways). The exploratory weather comparison uses [Open-Meteo Historical Weather](https://open-meteo.com/en/docs/historical-weather-api).
