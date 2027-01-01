## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `juliankom/fantasy-rugby`. See `docs/agents/issue-tracker.md`.

### Domain docs

The repo uses a single domain context. See `docs/agents/domain.md`.

## Working in this repo

- Start with [the README](README.md) for setup and commands, [the methodology](docs/methodology.md) for model and evaluation definitions, and [the findings log](exploration/FINDINGS.md) for experiment evidence.
- Keep reusable transformations and model logic in `six_nations_fantasy/`. Use notebooks for exploration and plots, and scripts for repeatable workflows. Import existing scoring, lineup, and evaluation helpers before adding new ones.
- Keep the model interface stable. Fit on a historical `RugbyDataset` and return a finite numeric Series aligned with the fixture index. Document any new required fixture columns.
- Keep match outcomes out of forecast inputs. Fit and tune using the chronology in the methodology. Label comparisons using actual team totals, possession, or territory as retrospective diagnostics.
- The automated suite is `python -m pytest`. Local Parquet inputs and prepared rosters are separate from the checkout. The backtest scripts under `tests/` have additional data requirements.

## Recording changes and findings

- Read the relevant [model page](docs/models/README.md) before changing prediction logic. Update that page in the same change when fitting, prediction, required inputs, or fallbacks change. Update the shared model contract when the change applies across models.
- Update [the methodology](docs/methodology.md) when changing evaluation scoring, backtesting, or validation protocols.
- Update [the findings log](exploration/FINDINGS.md) when an investigation produces evidence that affects a modeling or evaluation decision. Record the question, source or reproduction command, data window, comparison, metric, outcome, and limitations. Add negative results and mark unresolved questions as open.
- Keep numeric claims traceable to a run or source. When evidence changes, add the new comparison and identify which earlier result it supersedes.
