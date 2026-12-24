# RailETA model card

## Intended use
Estimate minutes late at every later scheduled stop following an observed departure. Use for historical replay and teaching. Do not use this prototype for dispatch, travel guarantees or safety decisions. All clocks are local to India.

## Data and design
Source — the [RSTGCN railway dataset](https://github.com/KoyenaChowdhury/RSTGCN) from Chowdhury, Koley, Chakraborty and Ghosh. The [audit](../reports/data_audit.md) documents timetable reconstruction and exclusions. Eligibility requires a complete, unambiguous route. This retrospective requirement can still favor journeys with better records. We keep journeys with backwards sections in timetable order. On 59,147 of 1,278,566 checked rows, both recorded clocks were exactly +1 minute later than the reconstructed arrival and departure times. All affected rows reported zero delay. The cause is not established.

We trained on September 1–20, validated on 21–23, calibrated on 24–25 and tested on 26–30 of 2024. Earlier journeys that crossed a split boundary were excluded. Test journeys may finish after midnight. Train history includes only journeys completed before the service date. We sort each link’s station codes to retrieve the static traffic count in either direction. Those counts may summarize the full study period.

4,867 test arrivals have a reconstructed time before the preceding departure. To keep a later stop from leaking into its own forecast, traffic features use an arrival only after both its timestamp and all preceding departures have passed. The original timestamps and labels stay unchanged.

LightGBM estimates change in delay with absolute loss. Train pairs include near stops, destination and random targets before subsampling. Hyperparameters come from Optuna. The two quantile fits use the same inputs. Sort crossing quantiles, enforce nonnegative delays and a time floor at the current departure, and only widen for a positive split-conformal correction. Correlated pairs and temporal drift limit the usual exchangeability assumption.

## Evidence and limitations

Across **3,315,430 forecasts** on all **9,699 complete test journeys**, LightGBM averaged **22.33 minutes** of absolute error. Current delay + usual_change averaged **25.37 minutes** and persistence averaged **27.96 minutes**. Arrival windows covered **82.36%** of outcomes.

The change baseline predicts `max(0, current delay + usual_change)`. Here `usual_change` is the historical mean delay at the target minus the historical mean at the current stop, using completed runs of the same train. If either mean is missing, it carries the current delay forward. LightGBM reduced MAE by 11.99% relative to this baseline. The change baseline scored slightly better on Duronto trains.

The [evaluation](../reports/metrics.json) weights each departure–target pair equally. MAE rose from 7.18 minutes at the next stop to 29.55 at 11+ stops. The windows averaged 68.25 minutes wide against a coverage target of 80%. Calibration added 0 minutes. The quantile models alone achieved the reported coverage.

The [order flag analysis](../reports/filter_sensitivity.md) shows 27.51 minutes MAE for flagged trips and 18.31 for unflagged trips. Flagged test journeys averaged 29.55 stops and 44.18 minutes of delay per journey. Unflagged journeys averaged 19.52 stops and 20.83 minutes. Long routes contribute more forecast pairs.

The **earlier cleaned subset** experiment scored 17.85 minutes MAE on 1,868,644 pairs. It excluded flagged journeys from training and used the earlier feature code. The current model scores 18.31 minutes on those same unflagged pairs.

Removing network inputs raised MAE from 22.33 to 22.41 minutes. Removing history raised it to 25.44. LightGBM scored slightly better than the MLP (22.50 minutes) and the station graph model (22.84). These differences describe this test period. On 8,927 validation pairs at 11 matched stations, adding prior-hour weather raised MAE from 27.24 to 27.45 minutes.

The feed is a replay of long-distance train observations from one month. There is no seasonal validation or live disruption feed. Neither clock reconstruction nor the graph establishes the cause of delay. A SHAP contribution explains the raw prediction before clipping. A deadline probability pools calibration errors in a horizon band and ignores walking time or the departing connection's delay. Re-audit and revalidate against later months and a live event feed before operational use.
