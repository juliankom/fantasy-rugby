"""Prepare and evaluate rolling Six Nations backtests."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from six_nations_fantasy.data import RugbyDataset
from six_nations_fantasy.data.fantasy_fixtures import tournament_rounds
from six_nations_fantasy.data.lineup import lineup_positions, substitute_status
from six_nations_fantasy.evaluation.pipeline import fit_predict
from six_nations_fantasy.evaluation.selection import (
    compare_price_free_picks,
    prediction_lineup,
    price_free_picks,
    scored_player_fixtures,
)
from six_nations_fantasy.evaluation.squads import select_squad, single_player_exclusions
from six_nations_fantasy.evaluation.validation import subset_scores
from six_nations_fantasy.models.role_events import role_events


def _threshold_results(round_data):
    """Apply the forecast lineup's criteria to the corresponding recorded stats."""
    fixtures = round_data.fixtures
    keys = ["match_id", "player_id"]
    stats = round_data.matches.performances.set_index(keys)
    stats = stats.reindex(pd.MultiIndex.from_frame(fixtures[keys]), fill_value=0)
    stats.index = fixtures.index
    positions = lineup_positions(fixtures, substitute_status(fixtures))
    events = role_events(stats, round_data.scored_fixtures["actual"])
    met = pd.Series(False, index=fixtures.index)
    for position, event in events.items():
        met |= positions.eq(position) & event
    return pd.DataFrame({"role": positions.fillna("Unknown"), "met": met})


@dataclass(frozen=True)
class BacktestRound:
    """One round's history, completed matches and aligned player fixtures."""

    year: int
    number: int
    start: pd.Timestamp
    training: RugbyDataset
    matches: RugbyDataset
    fixtures: pd.DataFrame
    scored_fixtures: pd.DataFrame


def backtest_rounds(
    dataset: RugbyDataset,
    year: int,
    roster: pd.DataFrame | None = None,
    *,
    round_number: int | None = None,
) -> Iterator[BacktestRound]:
    """Prepare rounds with history strictly before the first scheduled match."""
    for number, schedule in tournament_rounds(dataset.matches, year, price_free=roster is None):
        if round_number is not None and number != round_number:
            continue
        matches = dataset.select_matches(schedule["match_id"])
        scored = scored_player_fixtures(matches, number, roster)
        if scored.empty:
            continue
        start = schedule["date"].min()
        yield BacktestRound(
            year, number, start, dataset.matches_before(start), matches,
            prediction_lineup(scored), scored,
        )


@dataclass(frozen=True)
class _RoundForecast:
    model: str
    predictions: pd.Series
    squared_error: float

    def summary(self, number, selected_events, *, squad_points=None, optimum=None):
        counts = selected_events.groupby("role")["met"].agg(["sum", "size"])
        return dict(round=number, model=self.model, players=len(self.predictions),
                    thresholds=counts,
                    squared_error=self.squared_error, squad_points=squad_points, optimum=optimum)


def _forecast_round(round_data, models) -> Iterator[_RoundForecast]:
    actual = round_data.scored_fixtures["actual"]
    for label, model in models.items():
        predicted = fit_predict(model, round_data.training, round_data.fixtures)
        yield _RoundForecast(label, predicted, (predicted - actual).pow(2).sum())


@dataclass(frozen=True)
class ValidationRound:
    scores: list[dict]
    comparisons: list[dict]
    subsets: pd.DataFrame
    starters: pd.DataFrame


def validate_round(round_data, models, baseline):
    scored = round_data.scored_fixtures
    forecasts = list(_forecast_round(round_data, models))
    predictions = {forecast.model: forecast.predictions for forecast in forecasts}
    picks = {label: price_free_picks(scored, predicted) for label, predicted in predictions.items()}
    comparisons = [
        dict(year=round_data.year, round=round_data.number, model=label,
             **compare_price_free_picks(selected, picks[baseline]))
        for label, selected in picks.items()
    ]
    starters = pd.concat([
        selected.loc[selected["position"].ne("Bench"), ["position", "predicted", "actual"]]
        .assign(model=label)
        for label, selected in picks.items()
    ])
    rng = np.random.default_rng([round_data.year, round_data.number])
    subsets = subset_scores(scored, predictions, rng)
    events = _threshold_results(round_data)
    return ValidationRound(
        [forecast.summary(round_data.number, events.loc[picks[forecast.model].index])
         for forecast in forecasts],
        comparisons, subsets, starters,
    )


@dataclass(frozen=True)
class PricedRound:
    scores: list[dict]
    best_squad: pd.DataFrame
    squads: dict[str, pd.DataFrame]
    exclusions: pd.DataFrame | None


def evaluate_priced_round(round_data, models, solver, *, single_player_drops=False):
    candidates = round_data.scored_fixtures.dropna(subset=["cost"])
    best = select_squad(candidates, "actual", solver)
    optimum = best["actual_total"].sum()
    exclusions = single_player_exclusions(candidates, best, solver) if single_player_drops else None
    scores, squads = [], {}
    events = _threshold_results(round_data)
    for forecast in _forecast_round(round_data, models):
        squad = select_squad(candidates.assign(predicted=forecast.predictions), "predicted", solver)
        squads[forecast.model] = squad
        scores.append(forecast.summary(
            round_data.number, events.loc[squad.index],
            squad_points=squad["actual_total"].sum(), optimum=optimum,
        ))
    return PricedRound(scores, best, squads, exclusions)
