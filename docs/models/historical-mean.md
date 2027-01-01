# Historical Mean

[HistoricalMean implementation](../../six_nations_fantasy/models/historical_mean.py)

## Fit

Apply the supplied scorer, typically `simple_score()`, to completed player
performances. Give every appearance equal weight. Store the overall and
role-specific means for each player, the pooled role means, and the global mean.

## Predict

Require `player_id` and use the optional `is_substitute` flag to select the
starter or bench estimate. The model reads that flag directly from the fixture
frame. Apply the [shared lineup-role fallbacks](README.md#shared-lineup-role-estimates)
for players with missing history or missing role information.
