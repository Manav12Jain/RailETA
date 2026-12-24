# RailETA data audit

Source period 2024-09-01 to 2024-09-30. The delay CSV contains 1,282,325 observations across 57,485 train/date journeys, 3,892 trains and 4,736 station codes. The timetable contains 85,055 rows. The graph has 9,336 edges and the mapping has 4,735 codes. The nested delay JSON is excluded.

## Integrity

* Blank cells by file and column (empty mappings mean none) — `{'delays': {}, 'routes': {'station_name': 7}, 'edges': {}}`. Empty display names fall back to station codes. Unknown zones among retained rows total 0.
* Exact duplicates — 0 delay rows and 0 route rows. Duplicate train/date/station keys — 0.
* 62 observations have no matching train/station. 4 trains repeat station codes or serial numbers. Exclude those trains and journeys with unmatched, duplicate or incomplete routes.
* 19,663 matched rows differ from the generic schedule in at least one clock field. Use the journey's scheduled times and the route's serial order.
* Delay ranges from 0 to 4,336 minutes, including 16,888 observations at or above 360 minutes. No automatic clipping. Arrival and departure delays differ on 0 rows. Discard within-stop delay change.

## Clock reconstruction

33,487 journeys cross a scheduled midnight under a single date key. Interpret date as the service start date. Walk scheduled arrivals and departures in serial order, including overnight halts. Add the reported delay to each scheduled timestamp in local railway time.

Before applying the order check, the audit compared 1,278,566 complete, unambiguous observations. It found 59,147 arrival mismatches and 59,147 departure mismatches.

| Recorded minus reconstructed (min) | Arrival rows | Departure rows |
|---:|---:|---:|
| 0 | 1,219,419 | 1,219,419 |
| +1 | 59,147 | 59,147 |

Positive values mean the recorded clock is later. The audit uses the shortest signed clock difference because the raw clocks omit calendar dates. This accounts for 4 arrival and 16 departure comparisons across midnight.

Both clocks differ from the reconstruction on 59,147 of the same rows. On 59,147 of those rows, both delay fields report zero. The data do not establish why the fields disagree or which is more accurate. The replay keeps scheduled time plus reported delay.

## Journey order

Keep all 57,347 complete, unambiguous journeys (1,278,566 observations) before time splitting. The audit flags 15,748 journeys with backwards movement in time or distance or nonpositive scheduled section duration. They remain in timetable stop order, with the reconstructed timestamps unchanged. The flag is for analysis only.
