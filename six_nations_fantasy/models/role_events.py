"""Forecast points from one fixed event per announced position."""

import numpy as np
import pandas as pd
from scipy.special import expit

from six_nations_fantasy.data import RugbyDataset
from six_nations_fantasy.data.lineup import lineup_positions, match_context, substitute_status
from six_nations_fantasy.score import POINTS_PER_UNIT, SCORE_COMPONENTS, score_performances, simple_score
from ._share_regression import CategoricalDesign, minimize_loss


PRIOR_SCALES = {"player_id": 0.75, "team": 0.5, "opponent": 0.5, "home": 0.5, "competition": 0.5}
THRESHOLDS = {
    "Prop": 8, "Hooker": 1, "Second-row": 11, "Back-row": 16,
    "Scrum-half": 1, "Fly-half": 11, "Centre": 2, "Back Three": 1, "Substitute": 7,
}
EVENT_STATS = {
    "Prop": "completed_tackles", "Hooker": "tries", "Second-row": "completed_tackles",
    "Scrum-half": "try_assists", "Centre": "defenders_beaten", "Back Three": "tries",
}
THRESHOLD_POINTS = {
    role: threshold * POINTS_PER_UNIT[EVENT_STATS[role]] if role in EVENT_STATS else threshold
    for role, threshold in THRESHOLDS.items()
}


def role_events(rows, points):
    defence = SCORE_COMPONENTS["completed_tackles"](rows) + SCORE_COMPONENTS["turnovers_won"](rows)
    kicking = sum(SCORE_COMPONENTS[stat](rows) for stat in ("conversions", "penalty_goals", "drop_goals"))
    values = {role: rows[stat] for role, stat in EVENT_STATS.items()}
    values.update({"Back-row": defence, "Fly-half": kicking, "Substitute": points})
    return {role: values[role].ge(threshold) for role, threshold in THRESHOLDS.items()}


class _EventRegression:
    """Fit one ridge logistic regression with an unpenalized intercept."""

    def __init__(self, rows, hits, points):
        scales = {key: scale for key, scale in PRIOR_SCALES.items() if key in rows}
        self.design = CategoricalDesign(rows, scales)
        matrix = self.design.matrix(rows)
        precision = self.design.precision
        target = hits.to_numpy(dtype=float)

        def objective(parameters):
            weights = parameters[1:]
            logits = parameters[0] + matrix @ weights
            loss = (np.logaddexp(0, logits) - target * logits).sum()
            loss += 0.5 * np.sum(precision * weights**2)
            residual = expit(logits) - target
            gradient = matrix.T @ residual + precision * weights
            return loss, np.r_[residual.sum(), gradient]

        # Each active indicator contributes 1/4 to the initial Hessian diagonal.
        counts = np.asarray(matrix.sum(axis=0)).ravel()
        curvature = np.r_[len(rows) / 4, counts / 4 + precision]
        parameters = minimize_loss(objective, curvature, "role event")
        self.intercept = parameters[0]
        self.weights = parameters[1:]
        self.hit_points = points[hits].mean()
        self.miss_points = points[~hits].mean()

    def probability(self, fixtures):
        features = fixtures.reindex(columns=list(self.design.categories))
        return expit(self.intercept + self.design.matrix(features) @ self.weights)


class RoleEventModel:
    """Predict role events from player identity and scheduled match context."""

    def __init__(self, *, threshold_points: bool = False):
        self.threshold_points = threshold_points

    def fit(self, history: RugbyDataset) -> None:
        rows = match_context(history.performances, history.matches)
        if rows.empty:
            raise ValueError("Cannot fit on empty history")
        points = score_performances(rows, simple_score)
        positions = lineup_positions(rows, substitute_status(rows))
        regressions = {}
        rates = {}
        for position, event in role_events(rows, points).items():
            mask = positions.eq(position)
            hits = event[mask]
            rates[position] = hits.mean()
            if hits.nunique() == 2:
                regressions[position] = _EventRegression(rows[mask], hits, points[mask])

        self._global_mean = points.mean()
        self._means = points.groupby(positions).mean()
        self._rates = pd.Series(rates)
        self._regressions = regressions

    def predict(self, fixtures: pd.DataFrame) -> pd.Series:
        if not hasattr(self, "_regressions"):
            raise RuntimeError("Call fit() before predict()")
        positions = lineup_positions(fixtures, substitute_status(fixtures))
        if self.threshold_points:
            values = positions.map(THRESHOLD_POINTS)
            predicted = (values * positions.map(self._rates)).fillna(0.0)
        else:
            predicted = positions.map(self._means).fillna(self._global_mean)
        for position, regression in self._regressions.items():
            mask = positions.eq(position)
            if mask.any():
                probability = regression.probability(fixtures[mask])
                if self.threshold_points:
                    predicted.loc[mask] = probability * THRESHOLD_POINTS[position]
                else:
                    predicted.loc[mask] = regression.miss_points + probability * (
                        regression.hit_points - regression.miss_points
                    )
        return predicted.rename("predicted")
