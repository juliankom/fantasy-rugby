# Role Events

[RoleEventModel implementation](../../six_nations_fantasy/models/role_events.py)

Run `python scripts/backtest.py validate --role-events` to include this model.

## Fixed criteria

| Announced position | Event |
| --- | --- |
| Prop | At least 8 completed tackles |
| Hooker | At least 1 try |
| Second-row | At least 11 completed tackles |
| Back-row | At least 16 points from completed tackles and turnovers won |
| Scrum-half | At least 1 try assist |
| Fly-half | At least 11 points from conversions, penalty goals and drop goals |
| Centre | At least 2 defenders beaten |
| Back Three | At least 1 try |
| Substitute | At least 7 total fantasy points before multipliers |

The [initial experiment](../../exploration/FINDINGS.md#role-events) fixed
these thresholds using history before 2023. Refitting updates event rates
and point estimates while keeping the criteria fixed.

## Fit and predict

Use the historical performance columns required by `simple_score`, plus
`player_id` and lineup position. Determine position from `number` in both
history and fixtures. Use `is_substitute` for bench status when supplied,
otherwise infer it from shirt numbers above 15. All substitutes share one group.

Fit a separate ridge logistic regression per position to predict the binary
event. Each historical appearance has equal weight. The log odds are an
unpenalized intercept plus categorical effects for player ID, team, opponent,
listed home or away status and competition. Use independent zero-centred
normal priors with log-odds standard deviation 0.75 for players and 0.5
for each other effect. These are fixed starting choices.

The rolling backtest supplies `team`, `opponent`, `home` and `competition`
from the schedule and lineup. Historical rows with `home` or `team` use the
same schedule lookup. A missing context field or unseen category contributes
zero for that effect. A debutant still receives the available fixture effects.

Calculate the mean total fantasy points on hits and misses within each
position. For predicted event probability p, return
`p × mean on hits + (1 − p) × mean on misses` in fantasy points.
The optimizer receives this linear interpolation between two historical
mean fantasy scores. The fitted probability places the player between the
anchors. The anchors set both the range of scores within a role and the
fantasy-point value of an increase in event probability. Players at the
same position share the two historical means.

Use the position mean when only one outcome occurred. Use the overall
historical mean for an unknown position or one absent from training.

## Threshold-points objective

Pass `--role-threshold-points` to compare both scoring formulas using the
same fitted logistic probabilities. The variant scores `p × threshold points`,
where threshold points are the fantasy points from reaching the criterion
exactly. For example, a try is worth 15 and two defenders beaten are worth 4.
Events that exceed the threshold earn the same objective value as events
that reach it exactly. Use the observed event rate for positions with a
single outcome and zero for unknown or unobserved positions.

The variant's scores describe the chosen event reward. Compare realized
squad points and threshold hits to assess selection performance.
