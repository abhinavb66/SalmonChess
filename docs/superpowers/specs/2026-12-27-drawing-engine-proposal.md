# Proposal: an engine that draws more often than Drawfish (#31)

**Status: PROPOSAL, awaiting the owner's decision. Nothing here is built.**

## What Drawfish is

The issue does not say which one it means; several projects share the name.

- **The original idea** is @iwantcheckmate's DrawFish challenge: Stockfish
  playing for an evaluation of 0.00 instead of the best move.
  [RV Chess's re-implementation](https://rvchess.com/play/drawfish) credits it
  and scores every legal move with Stockfish (depth 10 there), then plays the
  one closest to 0.00. I have only secondary descriptions, not the original's
  code.
- [**AshtonLong/drawfish**](https://github.com/AshtonLong/drawfish) is a
  separate neural-net engine with its own draw-seeking tree search. It reports
  (32 games per level, 800 nodes/move) 100% draws against Stockfish 19 at
  UCI_Elo 1320, 84% at 2000, 22% at 2800 and 0% at full strength. Its draws
  exclude the fifty-move rule. It states no licence, so we should not copy code.

**Assumed below:** the original, because its rule is simple enough to rebuild
locally with our Stockfish 16 and so to measure under identical conditions.

## Definition of success

- **Metric:** draws / all games. A loss and a win both count as "not a draw".
  Report W/D/L, so a gain bought with more losses is visible.
- **Pass:** pooled draw rate above the reference's, with the 95% interval of the
  per-opening paired difference above zero.
- **Opponents:** Stockfish UCI_Elo 1320, 1800, 2200 and 2600 at 0.3 s/move, and
  SalmonNNUE at 1 s/move. Both contenders play the identical set.
- **Time control:** 1 s/move for ours; depth 10 per legal move for the reference.
- **Games:** 200 per opponent per contender (100 openings, both colours), 1000
  each. At a guessed 80 s/game that is about 22 core-hours per contender.
- **Openings:** a committed list of balanced positions (within +-0.5 pawns).
- **Rules:** mate, stalemate, insufficient material, threefold, fifty-move. A
  600-ply cap counts as not a draw. No material adjudication, so `gauntlet.py`
  (which adjudicates at 200 plies) needs a draw-rate mode.

## Ways to build it

**A. Draw-steering choice on top of classical Salmon** (`minimax.py`). Search
with the normal zero-sum eval, score every root move exactly, then: if the best
score is below level, play it; otherwise play the move closest to 0 that stays
above a safety margin. Never mate when a safe non-mating move exists; detect
true threefold and prefer it.
*For:* small, no training, testable against an un-pruned reference. *Against:*
Salmon is about 2000 Elo, so it will lose to strong opponents; exact root scores
cost search depth.

**B. Draw utility inside the search** (contempt, bonuses for trades, locked
pawns and repetition, in `eval.py`/`minimax.py`). *For:* can plan towards a
draw several moves ahead, not only pick at the root. *Against:* many weights to
tune by slow draw-rate matches. "Both want something different" breaks the
zero-sum assumption behind negamax and alpha-beta, so careless contempt makes
the engine expect the opponent to cooperate.

**C. Two-player MCTS over SalmonNNUE** (we maximise draw chance, the opponent
maximises its win chance). *For:* the right model of the game, on our strongest
base. *Against:* the value head gives no draw probability, so it needs a WDL head
and a training run (beyond the current container), plus matching Python and Rust
search changes.

## Recommendation

**A first**, after one step: build the reference Drawfish and measure it on the
conditions above. That gives the number to beat before any engine work, in a day
or so of compute. A is the cheapest real attempt and shows where draws are lost.
If A loses too many games to strong opponents, move to C, not B.

Expect A to have a chance against weak opponents, where forcing a repetition or
stalemate matters more than strength, and little chance against strong ones,
where the reference defends with full Stockfish. This is judgement, not measured.

## Questions for the owner (most important first)

1. Which Drawfish: the 0.00-seeking Stockfish rule (assumed), AshtonLong's
   engine, or a particular Lichess bot?
2. May our engine use Stockfish? If yes, the best route is an improved 0.00 rule
   over Stockfish, and A to C are beside the point. I assumed no.
3. Which opponents matter? Beating Drawfish against weak players and against
   strong engines are very different targets. Is a pooled rate acceptable, or
   must it win at every level?
4. Are losses only "not draws", or should there also be a cap (for example, no
   more losses than the reference)?
5. Do fifty-move-rule draws count? (Proposed: yes.)
6. Is about 22 core-hours per full measurement acceptable, or should it be 100
   games per opponent (wider intervals)?
