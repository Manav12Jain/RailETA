# Feature drift

Compare 100,000 uniformly sampled departure and target pairs from each of training and test. The largest absolute gap in means is 0.325 training standard deviations for weekday. Running `python -m raileta.features.extra` locally writes the summary for all continuous features to `reports/drift.csv`. Missing rates use all sampled pairs. Category IDs have no meaningful average and are omitted. A small shift in means cannot rule out changing tails or changes in the relationship to delay.
