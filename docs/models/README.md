# Forecast models

| Model | Prediction |
| --- | --- |
| [Historical Mean](historical-mean.md) | Average historical points per appearance. |
| [Recency-Weighted Mean](recency-weighted-mean.md) | Give more weight to recent appearances. |
| [Position Shrinkage](position-shrinkage.md) | Blend a player's historical estimate with the average for their announced position. |
| [Player Share](player-share.md) | Forecast team scoring stats and allocate them across the lineup. |
| [Role Events](role-events.md) | Use logistic regression to predict one event per position and convert its probability to points. |

## Prediction contract

Each model fits on completed matches in a historical `RugbyDataset`, which
links player performances and match metadata by `match_id`. Each fixture row
represents one player in one match. Predictions are a finite numeric
`pandas.Series` with the same index as the fixture frame.

Use inputs available before kickoff. Depending on the model, these can include
player and match IDs, dates, shirt numbers, starter or bench status, teams,
opponents, competitions, and listed home sides. The model pages list the fields
each implementation uses. See the [evaluation methodology](../methodology.md)
for training cutoffs, recorded lineup proxies, scoring, and diagnostics.

## Shared lineup-role estimates

The mean models and Player Share's allocation step use the same fallback
order when historical roles and a fixture role are available.

1. Use the player's mean in the requested role, starter or bench.
2. If the player has only opposite-role history, add their difference from the
   pooled opposite-role mean to the pooled requested-role mean. This requires
   both pooled means.
3. Use the pooled mean for the requested role, then the player's overall mean,
   then the global mean.

With an unknown role, use the player's overall mean or the global mean for an
unseen player. In training, the role comes from `is_substitute` when present,
or from `number` otherwise. Each model page describes how it obtains the
fixture role.
