# Local verification record

**17 tests passed, 0 skipped, 0 failed** with the rebuilt artifacts. Pytest reported 14 dependency deprecation warnings. The [measurement record](../reports/metrics.json) stores these checks under `verification`.

| Check | Verified outcome |
|---|---|
| Python environment | Python 3.11.9 in the project’s `.venv`. Package checks, Ruff lint and formatting passed. The Windows launcher returned `ok` at the dashboard health endpoint. |
| Pipeline | Ran `audit`, `features`, `train`, `evaluate`, `compare`, `graph`, `extra`, `sensitivity`. The group counts reconcile to 3,315,430 pairs across all 9,699 complete test journeys. |
| Railway links | 1,221,219 of 1,221,219 consecutive sections matched traffic counts. Regression tests cover reversed links, missing history, the delay floor and backwards clocks. |
| Test artifacts | `tests/test_dashboard.py::test_pages` passed with the real models, processed stops and station map. |
| Docker Compose | Built the shared image with Engine 29.9.3 and Compose 5.7.1. Both services reported healthy on loopback. All 7 views opened, including the map. The next-stop action worked with read-only mounts. |
| Native and container APIs | The complete responses matched for all 22 remaining stops of 12303 from DGR on 2024-09-27. Next ETA was 2024-09-27 10:37 at ASN. Destination ETA was 2024-09-28 06:51. Actual arrival was 2024-09-28 06:05. |

## Reading the results

Across **3,315,430 forecasts** on all **9,699 complete test journeys**, LightGBM averaged **22.33 minutes** of absolute error. Current delay + usual_change averaged **25.37 minutes** and persistence averaged **27.96 minutes**. Arrival windows covered **82.36%** of outcomes.

4,867 test arrivals have a reconstructed time before the preceding departure. To keep a later stop from leaking into its own forecast, traffic features use an arrival only after both its timestamp and all preceding departures have passed. The original timestamps and labels stay unchanged. Before the timing safeguard, the same complete-journey experiment measured 22.35 minutes MAE. The guarded run measured 22.33. Both use the same test pairs. The [order analysis](../reports/filter_sensitivity.md) uses the guarded model. The `clock_sensitivity` and `cleaned_subset` entries preserve the earlier experiments. The current rebuild used an isolated working directory and the project environment. Fresh-clone and repeated graph-weight checks from the earlier experiment do not verify these new model files.

## Repeat the checks

Follow the [README setup](../README.md#rebuild-from-the-source-archive) in a separate clone to keep the original models intact. Run `python -m raileta.features.extra` after evaluation for the station map. Then run the following from the project root with the virtual environment active.

```sh
python -m pip check
ruff check app src tests
ruff format --check app src tests
python -m pytest -v -ra
```

Confirm that `tests/test_dashboard.py::test_pages` says `PASSED`. A skip leaves the dashboard untested. To repeat the remaining comparisons, follow the [optional experiments](../README.md#optional-experiments) and run `python -m raileta sensitivity`.

To check graph repeatability, run `python -m raileta.train.graph` twice in the clone. After each run, use `Get-FileHash models/graph.pt, models/graph.json` in PowerShell. Compare each file’s hash across runs. Each run replaces the clone’s graph checkpoint and updates its `graph` metrics.

For the [Docker checks](DEPLOY.md#run-both-services-with-docker-compose), stop native servers first. Start Compose, inspect both health checks and submit this request to `POST /predict` in the [local API docs](http://127.0.0.1:8000/docs).

```json
{"train": 12303, "date": "2024-09-27", "station": "DGR"}
```

These results describe a local run with the dataset and trained models. The [GitHub Actions workflow](../.github/workflows/check.yml) uses synthetic fixtures and builds the image. It skips the dashboard integration test because the replay files stay local.
