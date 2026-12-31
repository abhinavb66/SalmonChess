# DeepSalmon: a selective-search engine

**Status: approved 2026-12-30.**

## Why

Salmon (2587 ± 28), SalmonNNUEPure (2579 ± 25) and SalmonNNUE (2534 ± 28) are
effectively tied. The owner wants a fourth rated engine that is clearly the
strongest of the lineup, and asked for work to continue until it is noticeably
better than the others.

Both alpha-beta engines give every move the same depth and start each turn with
an empty table. Neither has null-move pruning, late-move reductions, futility
pruning, static exchange evaluation or aspiration windows. That is the largest
strength gain available without training a new net.

## Goals

- Beat Salmon, SalmonNNUEPure and SalmonNNUE head to head at the CI's 1 s/move,
  each with a 95% interval that excludes zero. The guess is 200+ Elo.
- Every pruning or reduction rule is kept only if it wins a match against the
  version without it.
- Fifth opponent in the Lobby, usable in "Watch them fight" and the Lab.
- Same conventions as the other engines: UCI through `common.run_uci_loop`, live
  `info` lines, a Python version so the repo works without Rust, parity tests.

## Non-goals

- Changing how the existing engines play. They are the baselines.
- Training a net (#25, #28). A better one can slot in later.
- Several search threads: CI plays one game per core.
- Raising the CI anchors. A rating shifts with the opponents, so DeepSalmon meets
  the same three as the others.

## Approaches

**A. A new selective search beside the shared one (chosen).** `rust/src/deep.rs`
with its own table, ordering and pruning, over the existing `Evaluator` trait, so
either evaluation can drive it. *For:* the baselines can't change by accident;
free to use a different table and stack. *Against:* some overlap with `ab.rs`.

**B. Switches inside `ab.rs`.** *For:* one search. *Against:* the file mirrors
two Python searches node for node, and about ten new rules, each behind a
condition, would make it hard to read and easy to break for the other engines.

**C. A bigger net on the existing search.** *For:* no search work. *Against:*
needs a long training run, and the search would still waste most of its time.

## Design

- **Search:** principal variation search with aspiration windows and a table kept
  between turns. Candidate rules: null move, reverse futility, late-move
  reductions and pruning, futility, static exchange pruning, extensions, and
  history-based ordering. The matches decide which stay.
- **Evaluation:** SalmonNNUE's v3 net or Salmon's hand-written one, whichever wins.
  (Outcome: they scored level, and their average beat the net by +67 Elo. A net
  trained for DeepSalmon then beat the average by several hundred; see the second
  round in the plan.)
- **Safety check:** with every lossy rule off, the search must return the same
  score as the existing un-pruned search at the same depth.
- **Rules of the game:** the same draw, repetition and mate-score conventions as
  the other engines (`common.py`).

## Measuring

Development matches use short fixed times and random balanced openings, stopped
early once the result is clear. The final matches use `openings.txt`, which no
development match touches, at 1 s/move.

## Known costs

- Selective search can miss a deep tactic.
- A PR touching all four rated engines needs 24 gauntlet jobs, above GitHub's 20
  at once, so some queue.
