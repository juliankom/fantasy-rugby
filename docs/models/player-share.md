# Player Share

[PlayerShareModel implementation](../../six_nations_fantasy/models/player_share.py) ·
[Team regression](../../six_nations_fantasy/models/_share_regression.py)

## Fit

Use complete historical team sheets. Warn and skip incomplete sides. For each
scoring stat, sum credited player counts within each side of each match and
fit a penalized Poisson regression. The base rate is the historical mean
team total. Multiply it by fitted effects for competition, home status,
team, and opponent. A log multiplier `b` adds `b² / (2 × scale²)` to the loss.

The scales for competition, home status, and team are 2, 0.5, and 0.5.
The opponent scale `tau` defaults to 0.25, and `tau_by_stat` can override
it for individual stats. Zero omits the opponent effect. Unseen categories
have a multiplier of one.

Fit a recency-weighted player mean for each stat on the same appearances.
The default half-life gives a weekly decay of 0.85. Callers can set
`half_life_days` explicitly. Training stats must be complete integers.
Clip negative carried metres to zero and reject negative event counts.

## Predict

Require nonmissing `match_id`, `team`, `date`, `player_id`, `number`,
`competition`, `opponent`, and `home`. Each supplied match side must have
shirts 1–23 exactly once, including unpriced players. A player can appear
only once within a match. Use `is_substitute` if supplied or infer the role
from the shirt number.

1. Forecast each stat's team total using the fitted team regression.
2. Estimate each player's count with the
   [shared lineup-role fallbacks](README.md#shared-lineup-role-estimates).
   Clip negative estimates to zero and divide by the sum across the side.
   If the sum is zero, assign each player a share of 1/23.
3. Multiply the team total by each player's share and apply the stat's point
   value. Sum across stats for predicted fantasy points. Carried metres
   contribute 0.1 points per predicted metre. The usual evaluator scores
   actual metres in ten-metre blocks.

Use `explain_component()` or the [inspection notebook](../../notebooks/player_share_weights.ipynb)
to inspect team multipliers and player shares. Observed team totals can replace
forecast totals for a [retrospective diagnostic](../methodology.md#retrospective-diagnostics).
