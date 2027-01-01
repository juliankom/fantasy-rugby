# Exploration findings

Record results here when they inform a model or evaluation decision. Include
the question, data window and lineup source, baseline and configuration, metric,
result, limitations, and a notebook or command that can reproduce the comparison.

## Role Events

### Takeaways and open questions

The untuned logistic model is worth investigating further. With interpolation,
it gained 65 realized squad points over Historical Mean across the four
priced 2025 rounds, winning two and losing two. Four paired rounds provide
too little evidence to establish a reliable improvement. The price-free XV
also trailed Historical Mean by 589 points across 12 rounds. The probability
model's regularization and feature set were fixed for the initial comparison.

- **Event probabilities.** Evaluate forecasts for events such as at least one
  try or at least N tackles directly. Compare rolling Brier scores and
  calibration by role against pooled and smoothed player event rates.
  Then test whether improvements carry through to realized squad points.
- **Pre-match features.** Test whether signals such as recent role-specific
  form or opponent tendencies improve event probabilities beyond the current
  team, opponent, home and competition indicators. Better probability
  estimates may help the ILP. Their effect on squad points also depends on
  which events we predict and how we value them.
- **Stats and thresholds.** Compare plausible alternatives by role on
  validation rounds. A useful event needs to be predictable before kickoff
  and valuable for squad selection. The threshold-points variant illustrates
  the distinction. It recorded three more priced hits but earned 123 fewer
  points than interpolation. Keep the 2026 holdout for evaluation after
  choosing features, regularization and criteria.
- **Interpretation of the score.** The value passed to the optimizer is a
  linear interpolation between two historical mean fantasy scores for the
  role, one for hits and one for misses. Logistic regression supplies the
  weight between those means. The historical means set the score range and
  determine how many fantasy points a change in event probability is worth.
  That matters for budget and captaincy trade-offs and makes this a modest
  departure from Historical Mean. Player identity can also encode a player's
  historical event frequency at that position. Compare player-only,
  context-only and full models to measure the contribution of fixture context.

### Threshold-points objective

Does rewarding only the role event improve priced squad selection? Compare
the two logistic Role Events formulas with
`python scripts/backtest.py test --test-year 2025 --role-threshold-points`.
Both use the same fitted probabilities, with the variant multiplying by
the points for reaching the threshold exactly. On the four rounds covered
by the prepared 2025 roster, the variant scored 1,754 points against 1,877
for interpolation and 1,812 for Historical Mean. Its round scores were
497, 313, 438 and 506, versus 511, 361, 503 and 502 for interpolation.
Threshold hits increased from 37/64 to 40/64, while selections of announced
substitutes increased from 4 to 14 across the four squads, including
supersubs. The variant selected Jac Morgan as captain in all four rounds
and earned 132 captain bonus points summed across those rounds, versus 167
from the interpolation captains.

`python scripts/backtest.py validate --role-threshold-points` produced
the same price-free results for both formulas over the 12 available
2023–25 rounds (3,811 XV points, 112 bench points and 91/192 hits).
Both formulas rank by event probability within each position in this
window. The four priced rounds favor interpolation for realized points
and leave the 2026 holdout available.

### Logistic regression

Does scheduled match context improve on the smoothed event rates below?
The [logistic model](../docs/models/role-events.md) supersedes the first
version for `--role-events`. It keeps the same thresholds and conversion
to points. The comparison changes the estimator and inputs together.

- `python scripts/backtest.py validate --role-events` used 12 recorded
  Six Nations rounds in 2023–25, including two weekends in 2024. The XV
  scored 3,811 versus 3,770 previously and the bench scored 112 versus 152.
  Both logistic Role Events and Historical Mean hit 91/192 criteria,
  yet Historical Mean earned 4,400 XV points. A hit count alone misses
  the value of other scoring events and the size of each performance.
- `python scripts/backtest.py test --test-year 2025 --role-events` used
  prepared rosters for rounds 1–4. Logistic Role Events scored 1,877
  (player RMSE 10.72, 37/64 hits), versus 1,799 previously and 1,812
  for Historical Mean (10.52, 33/64). The gain over Historical Mean
  came from two wins and two losses. Whether this improvement generalizes
  remains open given the four priced rounds. The 2026 season is held out.

### Initial smoothed rates

The commands below describe the original run before the logistic update.

Does one event per position improve squad selection? To reproduce the fixed
[criteria](../docs/models/role-events.md#fixed-criteria), use
`load_dataset().matches_before(pd.Timestamp("2023-01-01")).performances`
from the default Parquet dataset (2021–22, all competitions). Group by
`lineup_positions(rows, substitute_status(rows))` and take the 75th percentile
of each listed measure with a minimum of one. Use `simple_score` and its
component weights for points. The smoothing strength of five appearances
was fixed before validation.

Run `python scripts/backtest.py validate --role-events` for the 12 recorded
Six Nations rounds in 2023–25 (only two weekends available in 2024).
Role Events scored 3,770 XV points against Historical Mean's 4,400 and
Position Shrinkage's 4,419 (k=5). Summing actual points from
`price_free_picks` by position for each model and round showed losses
against Historical Mean in every starting group, largest for Back Three
(−169), Back-row (−107) and Centre (−100). The separate bench pick scored
152 against 84 for Historical Mean and 122 for Position Shrinkage.

Run `python scripts/backtest.py test --test-year 2025 --role-events` with
the prepared 2025 roster for a priced validation comparison. Across rounds
1–4, Role Events scored 1,799 (player RMSE 10.78), Historical Mean 1,812
(10.52) and Position Shrinkage 1,789 (10.44). Role Events gained 141 points
over Historical Mean in round 2 and lost 142 in round 3. Four rounds with
such large swings give little evidence for replacing the baseline.
Whether the bench criterion improves supersub selection in a priced squad
remains open. The 2026 holdout was excluded.

## Fixture context and tackle volumes

The [tackle possession notebook](../notebooks/tackle_possession_diagnostics.ipynb)
records a result from the earlier fixture context experiment. For team tackle
totals on held-out Six Nations rounds, it reports MAE of 26.51 for the baseline,
18.85 with observed possession and territory, and 30.50 with forecast context.
These are notebook-reported values. Record the exact round list and settings
when reproducing the run. The observed context comparison is retrospective.
The forecast context comparison did not improve on the baseline in that run.

The [fixture context notebook](../notebooks/match_context_diagnostics.ipynb)
describes the scenario-based comparison. The tackle possession notebook follows
up by testing a simpler pre-match estimate against mean home possession.
Whether this simpler estimate improves tackle forecasts remains open in this log.

## Open comparisons

- Use `python scripts/compare_share_volumes.py YEAR --tau 0.25` to compare
  predicted and observed team totals with the same player shares. Record
  lineup source, round coverage, player RMSE and squad points where available.
- Use the [stat consistency notebook](../notebooks/consistent_stats.ipynb)
  to compare position shrinkage with positional averages by stat. Record
  both the squared-error skill score and the scale of the errors.

## Component Shrinkage (closed)

We evaluated whether separate shrinkage strengths for scoring components would
improve on Position Shrinkage. Component Shrinkage was retired because the
per-stat hyperparameters were difficult to tune and the model showed no tangible
performance gain over Position Shrinkage in our exploration. The
[introducing change](https://github.com/juliankom/fantasy-rugby/pull/10) preserves
the historical `python tests/tune_component_k.py` workflow. Its default
configuration used the 2025 Six Nations and pooled player MSE, with prepared
rosters where available and recorded lineups otherwise. The exact settings and
metric values for the comparison behind retirement were not recorded in this
log. The retirement decision is qualitative.
