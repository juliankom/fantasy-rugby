"""Run rolling Six Nations backtests for model validation or priced squad testing."""

import argparse
from math import isfinite
from pathlib import Path

import pandas as pd

from six_nations_fantasy.data import load_dataset
from six_nations_fantasy.data.fantasy_fixtures import fixture_path
from six_nations_fantasy.data.load import DATA_DIR
from six_nations_fantasy.evaluation.backtest import backtest_rounds, evaluate_priced_round, validate_round
from six_nations_fantasy.evaluation.backtest_report import (
    print_priced_round,
    print_tournament_results,
    print_validation_results,
    print_validation_round,
)
from six_nations_fantasy.evaluation.squads import squad_solver
from six_nations_fantasy.models import (
    HistoricalMean, PlayerShareModel, PositionShrinkageMean, RecencyWeightedMean, RoleEventModel,
)
from six_nations_fantasy.score import simple_score


VALIDATION_YEARS = [2023, 2024, 2025]
TEST_YEAR = 2026
BASELINE = "Historical mean"
FRG_SCORES = Path(__file__).resolve().parents[1] / "tests" / "frg_simple_scores.parquet"


def models_to_compare(strengths, share_taus, role_events=False, role_threshold_points=False):
    models = {
        BASELINE: HistoricalMean(scorer=simple_score),
        "Recency-weighted mean": RecencyWeightedMean(scorer=simple_score, half_life_days=180),
    }
    for k in strengths:
        models[f"Position shrinkage (k={k:g})"] = PositionShrinkageMean(scorer=simple_score, k=k)
    for tau in share_taus:
        models[f"Player shares (tau={tau:g})"] = PlayerShareModel(tau=tau, half_life_days=180)
    if role_events or role_threshold_points:
        models["Role events"] = RoleEventModel()
    if role_threshold_points:
        models["Role events (threshold points)"] = RoleEventModel(threshold_points=True)
    return models


def run_validation(dataset, models, years, calibration_path):
    results = []
    for year in years:
        season_scores = []
        for round_data in backtest_rounds(dataset, year):
            result = validate_round(round_data, models, BASELINE)
            print_validation_round(round_data, result)
            season_scores.extend(result.scores)
            results.append(result)
        print_tournament_results(season_scores)
    print_validation_results(results, BASELINE, calibration_path)


def run_priced_test(dataset, models, year, roster, single_player_drops):
    solver = squad_solver()
    scores = []
    for round_data in backtest_rounds(dataset, year, roster):
        result = evaluate_priced_round(
            round_data, models, solver, single_player_drops=single_player_drops,
        )
        print_priced_round(round_data, result)
        scores.extend(result.scores)
    frg_scores = None
    if scores and year == TEST_YEAR and FRG_SCORES.is_file():
        frg_scores = pd.read_parquet(FRG_SCORES).set_index("round_number")["score"]
    print_tournament_results(scores, frg_scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validate", "test"], nargs="?", default="validate")
    parser.add_argument("--validation-years", nargs="+", type=int, default=VALIDATION_YEARS)
    parser.add_argument("--test-year", type=int, default=TEST_YEAR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--k", nargs="+", type=float, default=[5.0])
    parser.add_argument("--share-tau", nargs="+", type=float, default=[], metavar="SCALE",
                        help="Compare player-share models at these opponent scales (0 disables opposition)")
    parser.add_argument("--single-player-drops", action="store_true")
    parser.add_argument("--role-events", action="store_true", help="Compare the Role Events model")
    parser.add_argument("--role-threshold-points", action="store_true",
                        help="Compare both Role Events scoring formulas")
    parser.add_argument("--calibration-plot", type=Path, default=Path("validation_calibration.png"))
    args = parser.parse_args()
    if args.stage == "validate" and max(args.validation_years) >= args.test_year:
        parser.error("Validation years must precede the held-out test year")
    if any(not isfinite(tau) or tau < 0 for tau in args.share_tau):
        parser.error("--share-tau expects finite, nonnegative scales")

    models = models_to_compare(args.k, args.share_tau, args.role_events, args.role_threshold_points)
    dataset = load_dataset(args.data_dir)
    if args.stage == "validate":
        run_validation(dataset, models, args.validation_years, args.calibration_plot)
    else:
        roster_path = fixture_path(args.data_dir, args.test_year)
        if not roster_path.exists():
            parser.error(f"Squad testing requires a prepared fantasy roster: {roster_path}")
        run_priced_test(dataset, models, args.test_year, pd.read_parquet(roster_path), args.single_player_drops)


if __name__ == "__main__":
    main()
