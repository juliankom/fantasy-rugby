# Position Shrinkage

[PositionShrinkageMean implementation](../../six_nations_fantasy/models/position_shrinkage.py)

## Fit

Score historical appearances with the supplied scorer. Fit the unweighted
[Historical Mean](historical-mean.md) estimates and count appearances by player
and by player and role. Also compute a pooled mean for each starting position
group and a single pooled mean for substitutes. Each appearance has equal weight.

## Predict

Require `player_id`. Use `number` to look up the starting position group and
derive the starter or bench role. Use `is_substitute` for the role when
supplied. All substitutes share the bench target.

Blend the [shared lineup-role estimate](README.md#shared-lineup-role-estimates)
with the position target. The player estimate gets weight `n / (n + k)`.
Use the player's count in the requested role when available and their total
appearance count otherwise. An unseen player gets zero weight. If the
position target is unavailable, fall back to the pooled role mean when role
counts are available, then to the global mean.

The strength `k` defaults to 5 and must be finite and nonnegative. At
`k = 0` return the unshrunk historical estimate with the fixture role
inferred as described above.
