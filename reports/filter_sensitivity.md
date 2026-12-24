# All complete journeys by order flag

Run `python -m raileta sensitivity` from the project root with the original archive and the frozen point and interval models. The command reuses the saved calibration padding and the main test dates.

The order flag identifies backward timestamps or distance, or nonpositive scheduled section duration. The main model uses both groups. The flag only separates results after prediction. The change baseline adds the usual delay change to the current delay and floors the result at zero. All MAEs are in minutes.

## Test forecasts

| Group | Journeys | Pairs | LightGBM MAE | Change MAE | Persistence MAE | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Unflagged | 7,106 | 1,868,644 | 18.31 | 21.52 | 22.74 | 84.48% |
| Flagged | 2,593 | 1,446,786 | 27.51 | 30.34 | 34.71 | 79.61% |
| Combined | 9,699 | 3,315,430 | 22.33 | 25.37 | 27.96 | 82.36% |

The combined row is the headline evaluation. Every departure–target pair has equal weight. The unflagged row uses the current model, trained on all complete journeys. The older cleaned subset experiment used different training data and features.

## Journey characteristics

| Period | Group | Journeys | Mean stops | Mean journey delay (min) | Mean destination delay (min) | Mean stop delay (min) |
|---|---|---:|---:|---:|---:|---:|
| Test | Unflagged | 7,106 | 19.52 | 20.83 | 21.63 | 23.62 |
| Test | Flagged | 2,593 | 29.55 | 44.18 | 38.94 | 42.51 |
| Test | Combined | 9,699 | 22.20 | 27.07 | 26.26 | 30.35 |
| All dates | Unflagged | 41,599 | 19.41 | 20.75 | 21.39 | 23.63 |
| All dates | Flagged | 15,748 | 29.91 | 47.95 | 38.53 | 48.90 |
| All dates | Combined | 57,347 | 22.30 | 28.22 | 26.09 | 32.94 |

Length counts stops including both endpoints. Mean journey delay gives each trip equal weight after averaging its stop delays. Mean stop delay weights each stop equally. The all-dates rows cover every complete route before temporal splitting.

Some reconstructed timestamps conflict with route order. The replay cannot establish accuracy on a live feed.
