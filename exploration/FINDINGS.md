# Exploration findings

Record results here when they inform a model or evaluation decision. Include
the question, data window and lineup source, baseline and configuration, metric,
result, limitations, and a notebook or command that can reproduce the comparison.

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
