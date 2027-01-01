import pandas as pd
import pytest

from six_nations_fantasy.data import RugbyDataset
from six_nations_fantasy.models import RoleEventModel
from six_nations_fantasy.score import POINTS_PER_UNIT


@pytest.mark.parametrize("number,stats,points", [
    (1, {"completed_tackles": 8}, 8),
    (2, {"tries": 1}, 15),
    (4, {"completed_tackles": 11}, 11),
    (6, {"completed_tackles": 11, "turnovers_won": 1}, 16),
    (9, {"try_assists": 1}, 4),
    (10, {"conversions": 1, "penalty_goals": 3}, 11),
    (12, {"defenders_beaten": 2}, 4),
    (15, {"tries": 1}, 15),
    (16, {"carried_meters": 70}, 7),
])
def test_role_event_boundary_and_unseen_player(number, stats, points):
    matches = pd.DataFrame({"match_id": [1], "date": ["2022-01-01"]})
    zeros = dict.fromkeys(POINTS_PER_UNIT, 0)
    rows = pd.DataFrame([{**zeros, **stats}, zeros]).assign(
        match_id=1, player_id=[1, 2], number=number,
    )
    model = RoleEventModel()
    model.fit(RugbyDataset(matches, rows))
    fixtures = pd.DataFrame({"player_id": [2, 1, 3], "number": number}, index=[8, 4, 9])
    predicted = model.predict(fixtures)
    assert predicted.index.equals(fixtures.index)
    assert 0 < predicted.iloc[0] < predicted.iloc[2] < predicted.iloc[1] < points
    assert predicted.iloc[2] == pytest.approx(points / 2)


def test_context_changes_prediction_for_same_player():
    matches = pd.DataFrame({
        "match_id": range(4), "date": pd.date_range("2022-01-01", periods=4),
        "home_team": ["A", "B", "A", "C"], "away_team": ["B", "A", "C", "A"],
        "competition": "Cup",
    })
    rows = pd.DataFrame(0, columns=list(POINTS_PER_UNIT), index=range(4)).assign(
        match_id=range(4), player_id=1, number=11, home=[True, False, True, False],
        tries=[1, 0, 0, 0],
    )
    model = RoleEventModel()
    model.fit(RugbyDataset(matches, rows))
    fixtures = pd.DataFrame({"player_id": 1, "number": 11, "team": "A", "competition": "Cup",
                             "home": [True, False, True], "opponent": ["B", "B", "C"]})
    home, away, other = model.predict(fixtures)
    assert home > away
    assert home > other


def test_threshold_points_rewards_only_reaching_the_event():
    matches = pd.DataFrame({"match_id": [1], "date": ["2022-01-01"]})
    rows = pd.DataFrame(0, columns=list(POINTS_PER_UNIT), index=[0, 1]).assign(
        match_id=1, player_id=[1, 2], number=12, defenders_beaten=[3, 0],
        completed_tackles=[3, 3],
    )
    history = RugbyDataset(matches, rows)
    points = RoleEventModel()
    threshold = RoleEventModel(threshold_points=True)
    points.fit(history)
    threshold.fit(history)
    fixtures = pd.DataFrame({"player_id": [1, 2, 3], "number": 12})
    probability_from_points = (points.predict(fixtures) - 3) / 6
    assert threshold.predict(fixtures).tolist() == pytest.approx((4 * probability_from_points).tolist())


def test_single_outcome_bench_override_and_missing_position():
    matches = pd.DataFrame({"match_id": [1], "date": ["2022-01-01"]})
    rows = pd.DataFrame(0, columns=list(POINTS_PER_UNIT), index=[0, 1]).assign(
        match_id=1, player_id=[1, 2], number=[11, 16], tries=[1, 0],
    )
    model = RoleEventModel()
    model.fit(RugbyDataset(matches, rows))
    fixtures = pd.DataFrame({"player_id": [1, 1, 2, 2], "number": [11, 11, 3, None],
                             "is_substitute": [False, True, False, False]})
    assert model.predict(fixtures).tolist() == [15, 0, 7.5, 7.5]


def test_threshold_report_uses_announced_role_and_counts_absences(capsys):
    from six_nations_fantasy.evaluation.backtest import BacktestRound, _threshold_results
    from six_nations_fantasy.evaluation.backtest_report import _print_thresholds

    matches = pd.DataFrame({"match_id": [1], "date": ["2022-01-01"]})
    rows = pd.DataFrame(0, columns=list(POINTS_PER_UNIT), index=[0, 1]).assign(
        match_id=1, player_id=[1, 2], number=[11, 12], carried_meters=[70, 0], tries=[0, 1],
    )
    data = RugbyDataset(matches, rows)
    fixtures = pd.DataFrame({"match_id": 1, "player_id": [2, 1, 3], "number": [11, 16, 15]},
                            index=[5, 2, 9])
    scored = fixtures.assign(actual=[15, 7, 0])
    round_data = BacktestRound(2022, 1, pd.Timestamp("2022-01-01"), data, data, fixtures, scored)
    events = _threshold_results(round_data)
    assert events["met"].tolist() == [True, True, False]
    counts = events.groupby("role")["met"].agg(["sum", "size"])
    _print_thresholds([{"model": "Test", "thresholds": counts}] * 2)
    report = capsys.readouterr().out
    assert "2/4" in report and "2/2" in report and "4/6" in report and "66.7%" in report
