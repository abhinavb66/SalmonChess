# Parity tests can pass with the port broken

The Rust searches must match the Python in move, score and node count. What the
parity tests missed at first, mostly mistakes planted on purpose:

- **A wrong endgame weight.** Random games rarely trade down far enough: none of
  2000 compared positions was an endgame. Each position is now also compared with
  heavy pieces removed (#64).
- **An off-by-one in the principal variation re-search** (`alpha + 1 < score`). While
  every evaluation was a multiple of 5, a score could never be exactly `alpha + 1`
  (#64).
- **Mate distances left unadjusted in the Rust transposition table.** No position
  tested read a mate back from the table (#58).
- **Rules that never ran.** DeepSalmon's tests use a random network, whose scores had
  nothing to do with material, so some rules that need a large margin weren't reached.
  `make_random_net` in `nnue/valuenet.py` now knows what pieces are worth (#67).
- **Any mistake in castling, en passant or promotion**, in the Python search's own
  check against an unpruned reference. The position had all three, but its best move was
  a quiet one, so the value never changed: 0 of 10 mistakes were caught. A move is only
  tested where it is the best one (#41).

**So, after porting or changing a search or evaluation:**

1. Count how often the new rule fires in the tested positions. Zero means it is untested.
2. Plant mistakes in the Rust side, one at a time: flip a sign, shift a bound by one,
   delete a line you added.
3. Rebuild, run the parity tests and check that one fails.
4. If none does, add a position that catches it. Then undo the mistake.

Report the count in the PR ("19 of 20 caught") and explain any that got through.
