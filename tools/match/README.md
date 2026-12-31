# Match runner

Plays two versions of DeepSalmon against each other, fast: both are compiled into one
program, with no Python in between, at a few games a second on four cores.

```
python3 -m nnue.training.deep_weights nets/deep_salmon_v1.npz data/v1.bin
python3 -m nnue.training.deep_weights nets/deep_salmon_v2.npz data/v2.bin
tools/match/run.sh . data/v1.bin . data/v2.bin 15 1000
```

plays v2 (new) against v1 (old), both in this checkout's search, at 15 ms a move for at
most 1,000 games. Give two checkouts (`git worktree add`) to compare searches.

- Openings are random: 8 or 9 random moves, kept if a short search sees a small edge for
  one side. Each is played with both colours. `openings.txt` is never used, so it stays
  fresh for the rating.
- It stops when the result is clear (SPRT, 0 against +10 Elo by default). A match that
  stops early overstates the gain.
- A game ends early once both sides agree on it: 9 pawns up for 6 plies, or level for 16.
- Output: the new version's wins, draws and losses, the Elo gain with its 95% interval,
  and positions and depth per move as old/new.

Leave the machine alone while it runs: both sides play by the clock.
