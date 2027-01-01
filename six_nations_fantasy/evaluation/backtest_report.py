"""Console and calibration reports for rolling squad backtests."""

from itertools import chain

import pandas as pd

from six_nations_fantasy.evaluation.selection import summarize
from six_nations_fantasy.evaluation.squads import print_squad
from six_nations_fantasy.evaluation.validation import plot_calibration


def _print_round(round_data):
    print(f"\n{round_data.year} Six Nations round {round_data.number} | "
          f"training on {len(round_data.training.matches)} matches from all competitions "
          f"before {round_data.start:%Y-%m-%d}")


def _print_player_rmse(score):
    rmse = (score["squared_error"] / score["players"]) ** 0.5
    counts = score["thresholds"].sum()
    print(f"{score['model']} | player RMSE {rmse:.2f} | "
          f"role thresholds met {counts['sum']}/{counts['size']}")


def _print_thresholds(scores):
    counts = pd.concat([score["thresholds"].assign(model=score["model"]) for score in scores])
    totals = counts.groupby(["model", "role"], sort=False)[["sum", "size"]].sum()
    table = (totals["sum"].astype(str) + "/" + totals["size"].astype(str)).unstack("role")
    overall = totals.groupby(level="model").sum()
    table["All"] = overall["sum"].astype(str) + "/" + overall["size"].astype(str)
    table["Hit rate"] = (100 * overall["sum"] / overall["size"]).map("{:.1f}%".format)
    print("\nRole thresholds met / selected players")
    print(table.fillna("–").to_string())


def print_validation_round(round_data, result):
    _print_round(round_data)
    print("Price-free selection from recorded lineups")
    for score in result.scores:
        _print_player_rmse(score)


def _print_scored_squad(squad):
    print(f"Cost {squad['cost'].sum():.1f}, objective {squad['objective_total'].sum():.1f}, "
          f"actual {squad['actual_total'].sum():.1f}")
    print_squad(squad)


def print_priced_round(round_data, result):
    _print_round(round_data)
    print("Hindsight optimum")
    _print_scored_squad(result.best_squad)
    if result.exclusions is not None:
        print(result.exclusions.to_string(index=False))
    for score in result.scores:
        _print_player_rmse(score)
        _print_scored_squad(result.squads[score["model"]])


def print_tournament_results(results, frg_scores=None):
    if not results:
        return
    print(summarize(results).to_string(float_format="{:.2f}".format))
    rows = pd.DataFrame(results)
    scores = rows.pivot(index="round", columns="model", values="squad_points")
    if scores.notna().any().any():
        _print_thresholds(results)
        scores["Hindsight optimum"] = rows.groupby("round")["optimum"].first()
        if frg_scores is not None:
            scores["FRG score"] = frg_scores
        scores.loc["total"] = scores.sum()
        print("\nRealized squad points")
        print(scores.to_string(float_format="{:.1f}".format))


def print_validation_results(results, baseline, calibration_path):
    if not results:
        return
    rounds = pd.DataFrame(chain.from_iterable(result.comparisons for result in results))
    rounds = rounds.set_index(["year", "round", "model"])
    print("\nPrice-free selection by round (gain and changed picks versus historical mean)")
    print(rounds.to_string())
    print("\nPrice-free totals across all validation rounds")
    print(rounds.groupby(level="model", sort=False).sum().to_string())
    _print_thresholds(chain.from_iterable(result.scores for result in results))
    scores = sum(result.subsets for result in results)
    gains = scores.subtract(scores[baseline], axis="index")
    summary = gains.quantile([.025, .5, .975]).T
    summary.columns = ["2.5%", "median", "97.5%"]
    summary["% wins"] = 100 * gains.gt(0).mean()
    summary["% ties"] = 100 * gains.eq(0).mean()
    print("\nShared player subsets: total XV gain versus historical mean")
    print(summary.to_string(float_format="{:.1f}".format))
    plot_calibration(pd.concat([result.starters for result in results]), calibration_path)
    print(f"Selected XV calibration: {calibration_path}")
