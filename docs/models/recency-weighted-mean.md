# Recency-Weighted Mean

[RecencyWeightedMean implementation](../../six_nations_fantasy/models/recency_weighted_mean.py)

## Fit

Apply the supplied scorer to completed player performances and obtain each
appearance date from the historical match table via `match_id`. Give each
appearance weight `0.5 ** (age_days / half_life_days)`, where `age_days` is
measured from the latest training appearance. Use those weights for all player,
role, and global averages. The half-life must be positive and finite and
defaults to 180 days.

## Predict

Require `player_id` and read `is_substitute` when supplied. Apply the
[shared lineup-role fallbacks](README.md#shared-lineup-role-estimates) using
the fitted weighted means. The forecast date is unnecessary because the
weights are set at fit time.
