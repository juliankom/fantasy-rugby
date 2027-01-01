# Backtesting and validation methodology

The project evaluates player forecasts and squad selection for the Six Nations.
See the [model pages](models/README.md) for prediction logic and fixture input
requirements, and the [README](../README.md) for setup and commands.

## Scoring and chronology

Actual points use the evaluator's scorer, typically
[`simple_score()`](../six_nations_fantasy/score.py). It approximates official
fantasy scoring and floors each player's carried metres into blocks of ten.
Use the same scorer for actual points and for models that fit historical
fantasy points.

Keep all performances from a match in the same time partition. Training can
include club and international matches. Use only inputs available before
kickoff. Recorded lineups can serve as a proxy for announcements in historical
evaluations. Late changes can make the two differ.

## Fixed holdout

Fit once using matches strictly before the first holdout match. Compare models
on the same evaluation fixtures using MAE, RMSE, and signed bias (prediction
minus actual). With `temporal_split()`, validation starts on its cutoff date
and ends before the test cutoff. Test starts on its cutoff.

## Rolling squad backtest

Run `python scripts/backtest.py validate` for price-free validation or
`python scripts/backtest.py test` for priced testing.

Refit before each round using all available matches dated strictly before the
round's first scheduled match. Evaluate only the chosen Six Nations fixtures.
Select hyperparameters on validation seasons and keep them fixed for the test
season.

- **Price-free validation.** Use recorded lineups. Rank players within their
  starting position groups to fill an XV and select a bench player, breaking
  ties by ascending player ID. Report realized XV and bench points separately,
  gains over Historical Mean, and changed picks. The 1,000 reproducible
  player-subset draws keep 75% of each round’s starting candidates per position,
  rounded up with enough players to fill the slots. Percentiles summarize
  sensitivity to candidate availability on the observed fixtures. Wins and
  ties are reported separately. Calibration plots use the selected starters
  from the full candidate pool and show actual versus predicted points by
  position, the identity line, a fitted line where estimable, and means by
  forecast quartile.
- **Priced test.** Use prepared rosters and the squad optimizer, including
  budget, country limits, captain, and supersub. Compare achieved points with
  the sum of round-wise hindsight optima. Player RMSE pools squared errors
  across evaluated fixtures, including unpriced players. Squad points measure
  the value of the selections under the game rules. Report both when comparing
  selection models.

### Selected player thresholds

Both workflows report how many selected players met their
[role threshold](models/role-events.md#fixed-criteria) each round and
aggregate hits and selections by role and model. Count the full-pool XV
and bench pick in validation and the legal XV and supersub in priced testing.
Each selection counts once, before multipliers. Use the lineup shirt and
bench status supplied for prediction, even when the fantasy roster lists a
different position. An announced player without a recorded appearance counts
as a miss. The overall rate divides total hits by total selections.

## Retrospective diagnostics

Replacing forecast team totals with actual totals isolates the Player Share
allocation step. Observed possession and territory can help explain recorded
volumes. Label comparisons that use observed volumes or context as
retrospective and exclude them from pre-match forecast scores.

Run `python scripts/compare_share_volumes.py 2026 --tau 0.25` to compare
forecast and observed team totals using the same fitted player shares.
Add `--round 1` to inspect a single round. The script uses the same round
preparation and training cutoff as the rolling backtest. On incomplete
schedules it uses round labels when available, or numbers observed weekends
chronologically when using recorded lineups. It reports player RMSE and, when
a prepared roster is available, squad points and percentage of the hindsight
optimum. Recorded totals can include late replacements even when the shares
are allocated to an announced lineup.

## TODOs for the backtesting redesign

- Revisit the validation and test windows and round coverage.
- Define the hyperparameter tuning and model selection criteria.
- Decide which metrics, baselines, and diagnostics to report for each workflow.
