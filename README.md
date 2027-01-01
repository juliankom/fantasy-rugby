# Fantasy Rugby Predictor
Forecast player fantasy points and evaluate squad selection for the Six Nations.

Run rolling backtests with [`scripts/backtest.py`](scripts/backtest.py).
See [Backtesting](#backtesting) for setup, validation, and priced squad testing.

See the [model pages](docs/models/README.md) for prediction logic, the
[methodology](docs/methodology.md) for backtesting and validation, the
[findings log](exploration/FINDINGS.md) for experiment evidence, and
[agent guidance](AGENTS.md) for working in the repo.

# Data

## Loading and splitting data

Place your local dataset in `data/default/` or pass its directory to
`load_dataset()`. The loader requires `matches.parquet` and
`player_performances.parquet`. The squad backtest also uses `players.parquet`.
Parquet datasets, archives and fixture manifests are ignored by Git and must
be supplied separately in a fresh checkout.

Install locally from the repository root:

```bash
python -m pip install -e '.[dev]'
```

Load two Parquet tables (`matches.parquet` and `player_performances.parquet`)
with a validated `match_id` relationship, then partition by match date:

```python
from six_nations_fantasy.data import load_dataset, temporal_split

dataset = load_dataset()  # defaults to data/default/ at the repository root
# Or: dataset = load_dataset('/path/to/processed/data')

splits = temporal_split(
    dataset,
    validation_start='2025-01-01',
    test_start='2026-01-01',
)

training_rows = splits.train.player_matches()
validation_rows = splits.validation.player_matches()
test_rows = splits.test.player_matches()

# Evaluate on Six Nations only while retaining all competitions for training:
six_nations_test = splits.test.filter_competitions(['Six Nations'])
```

The default location is resolved from the source package's location, not the
current working directory, so it works from notebooks or scripts in the
repository. When using an installed distribution outside the source checkout,
pass an explicit directory to `load_dataset`.

The windows are **train** (before `validation_start`), **validation** (from
`validation_start` to before `test_start`), and **test** (from `test_start`
onward). Cutoffs are inclusive on the right-hand partition. Every performance
from a match follows that match into the same partition, even when several
players have records for that match. Splits do not shuffle or refit anything;
all three partitions may be empty if the selected dates fall outside the data.
Dates must be timezone-naive; missing or duplicate match IDs, missing dates,
and orphaned performances cause clear errors.

`RugbyDataset` preserves the original performance columns. `player_matches()`
adds match metadata (including dates and competition), ready for modelling.
For evaluation, avoid supplying the model with outcome columns from the match
it is trying to predict; chronological splits alone cannot prevent feature
leakage. For now, `players.parquet` and `team_performances.parquet` are left
out of the dataset abstraction until their intended feature semantics are
specified.

Run the automated test suite with:

```bash
python -m pytest
```

Run `python tests/main.py` from the source checkout to compare the historical
mean and recency-weighted mean on the 2026 Six Nations. The runner loads
`data/default/` by default and prints MAE, RMSE, bias, and the highest-rated players for both models.

## Backtesting

From an editable install, run validation first to compare hyperparameters.
Validation defaults to the 2023, 2024 and 2025 Six Nations. Use
`--validation-years 2024 2025` to select seasons and
`--calibration-plot PATH` to change the plot output from `validation_calibration.png`.
See the [rolling squad methodology](docs/methodology.md#rolling-squad-backtest)
for the lineup source, selection rules, and how to interpret the reports.

```bash
python scripts/backtest.py validate --k 5 15 20
```

To test full squads, prepare the test year's Google Sheets CSV export once.
The generator expects the same columns and position labels as the bundled
2026 CSV. Pass the year and CSV path, for example:

```bash
python scripts/prepare_fixtures.py 2026 tests/six_nations_2026_fantasy_prices.csv
```

Use the same command with 2024 or 2025 and the corresponding export. Supply
whole rounds for comparable squad scores. The generator writes
`data/default/six_nations_<year>_fixtures.parquet` with player IDs, match IDs,
prices, fantasy positions and announced roles. If the export covers only
some rounds, evaluation uses those rounds.

After choosing hyperparameters, run the held-out tournament explicitly:

```bash
python scripts/backtest.py test --k 15
```

Testing defaults to 2026 and requires its prepared roster. Player RMSE pools
squared errors across all player fixtures in each evaluated season, including
unpriced players. Squad totals use priced players, captain and supersub
multipliers, and project-calculated actual points. The percentage compares
total selected points to the sum of the round-by-round hindsight optima.

#### Player-share model

Compare a few opponent settings on validation rounds:

```bash
python scripts/backtest.py validate --share-tau 0 0.125 0.25 0.5 --k 20
```

Each number runs a separate model. Choose scales on validation rounds before
using them for test rounds. See the [Player Share model page](docs/models/player-share.md)
for prediction logic and the [methodology](docs/methodology.md#retrospective-diagnostics)
for the observed-volume diagnostic.

Thanks to Reddit user **u/thekai1992** for creating the per-round fantasy
spreadsheets used in the squad backtest.

## Evaluating models

The evaluation pipeline keeps **historical outcomes** separate from the
**fixture context** passed to a model. It uses the match-safe chronological
splits described above, and reports MAE, RMSE and signed mean error (bias).

A model implements `fit(history)` and `predict(fixtures)`:

- `fit` receives a historical `RugbyDataset`. Models that learn from fantasy
  points calculate them during fitting.
- `predict` receives player and match identifiers, date, and available lineup and
  schedule fields (shirt, bench status, team, opponent, competition and home side).
- `predict` must return one finite numeric `pandas.Series` prediction per input
  row, with the same index. See the [model pages](docs/models/README.md) for how each model handles
  players without history.

For a **single tournament**, choose an evaluation date window, train on
all earlier matches, and compare as many model configurations as you like.
The evaluator fits each model on the supplied historical `RugbyDataset` and
returns predictions and error metrics for the evaluation dataset. It does **not**
select a winning model or automatically trigger a second evaluation.

```python
import pandas as pd

from six_nations_fantasy.data import load_dataset, temporal_split
from six_nations_fantasy.evaluation import evaluate_holdout
from six_nations_fantasy.models import HistoricalMean, RecencyWeightedMean
from six_nations_fantasy.score import simple_score

dataset = load_dataset()
dates = dataset.matches["date"]
ids = dataset.matches["match_id"]
start, end = pd.Timestamp("2026-02-01"), pd.Timestamp("2026-04-01")

training = dataset.select_matches(ids[dates < start])
tournament = dataset.select_matches(ids[(dates >= start) & (dates < end)])
tournament = tournament.filter_competitions(["Six Nations"])

models = {
    "historical_mean": HistoricalMean(scorer=simple_score),
    "weighted_90_days": RecencyWeightedMean(scorer=simple_score, half_life_days=90),
    "weighted_180_days": RecencyWeightedMean(scorer=simple_score, half_life_days=180),
}
for name, model in models.items():
    result = evaluate_holdout(model, training, tournament, scorer=simple_score)
    print(name, result.n, result.mae, result.rmse, result.bias)
```

The date range is **start-inclusive, end-exclusive**. Every model receives the
same training matches and evaluation matches, making their metrics comparable.
The evaluation scorer should use the same rules as any model that trains on
historical fantasy points.

If you want a **train/validation/test** study instead, PR #1's
`temporal_split()` is still available. You decide when to evaluate each period:

```python
splits = temporal_split(dataset, validation_start="2025-01-01", test_start="2026-01-01")
validation_result = evaluate_holdout(
    HistoricalMean(scorer=simple_score), splits.train,
    splits.validation.filter_competitions(["Six Nations"]), scorer=simple_score,
)
# You may later evaluate the final test separately, if your study calls for it.
```

A **holdout** is simply whichever set of completed matches is being used for
an evaluation; it can be a validation set, a test set, or a chosen tournament.
An **empty holdout** has no matches or no player-performance records. A date
window beyond the latest recorded match, or filtering to a competition with
no games in that window, produces an empty holdout. The evaluator raises
`ValueError` instead of returning meaningless MAE/RMSE values. Training must
also contain matches and performances, and every training match must precede
every evaluation match.

**Limitations:** The `simple_score()` function is the project's provisional
fantasy scoring approximation. Its outputs can differ from official fantasy
points.
Use `evaluate_holdout()` for a single fit and the squad backtest above for
round-by-round refits. Keep prediction inputs limited to validated fields that
are available before kickoff.

## Scraping RugbyPass

### RugbyPass terms and liability

Section 9 of the RugbyPass Terms of Use prohibits scraping RugbyPass without
its prior express written permission. Users are responsible for obtaining
that permission and complying with applicable terms and laws.
[RugbyPass Terms of Use](https://www.rugbypass.com/terms-of-use/)

The project authors disclaim responsibility and liability arising from use
of this code to the extent permitted by applicable law.

### Pipeline usage

The Python pipeline reads the fixture lists and the JSON embedded in completed match pages.
The historical notebooks in `notebooks/scraping/` document the previous site format.
The default discovery scope covers Six Nations 2022–2026 and URC, Top 14,
Premiership and Champions Cup 2022/23–2025/26. Each fixture row identifies a
match, season, competition, opponents and final score.

With RugbyPass's permission, run the full pipeline from the repository root:

```bash
python -m six_nations_fantasy.scraping
```

This refreshes `data/scraping/urls.parquet`, prints fixture counts by season
and competition, and scrapes those URLs into a new `data/default/` directory.
To reuse the saved URLs and choose a fresh output directory:

```bash
python -m six_nations_fantasy.scraping --reuse-manifest --output data/scrape_output
```

Use `--manifest PATH` to select another URL table. The command exits with
status 1 if any fixtures were rejected. The batch checks
the match page against the manifest, writes the four dataset Parquets for accepted
matches and records rejected fixtures in `failures.parquet`. Inspect failures before
using the rebuild. If every fixture fails, the output contains only the failure report.

The rebuild uses RugbyPass numeric player IDs and profile slugs. The historical
registry assigned its own integers, so load the rebuilt tables together and use
`player_identifier` when comparing registries. Minutes sum substitution stints
with the historical 80-minute cap. Kicking totals count successful lineup events
and are checked against the team totals. With RugbyPass's permission, run the
single-match regression and display the match details, both teams' statistics
and every player performance with:

```bash
RUGBYPASS_LIVE=1 python -m pytest -s -q tests/unit/test_rugbypass.py -k live_england_wales
```

### Add international tests to a local dataset

With RugbyPass's permission, run the incremental update from the repository root.

```bash
python -m six_nations_fantasy.scraping.international_update
```

By default it checks 2021 through the current year for completed senior men's
tests involving England, France, Ireland, Italy, Scotland or Wales. It checks
the Internationals listing and each side's calendar. When a calendar link is
stale, it looks for a match-centre record with the same date, opponents and score.

It skips fixtures already in `data/default` and writes the new scrape to
`data/international_additions`. See `urls.parquet` for the attempted fixtures,
`unresolved_urls.parquet` for calendar matches without a verified URL and
`failures.parquet` for verified URLs whose stats could not be scraped.
The combined match, team, player and failure tables go to
`data/rebuild_with_internationals`. Use `--years 2024 2025` to limit discovery,
`--base`, `--batch` and `--output` to choose directories, or `--reuse-batch`
to merge a saved batch without fetching again.
