# Trained nets

Versioned, immutable artifacts: a new net is committed as the next version
alongside its predecessors, never by overwriting one. There are two families that
can't stand in for each other: `salmon_nnue_vN.npz` for SalmonNNUE, SalmonNNUEPure
and SalmonPolicy, described first, and [`deep_salmon_vN.npz`](#deepsalmons-nets) for
DeepSalmon.

The default is `_DEFAULT_NET` in `SalmonNNUE.py` (currently **v3**);
bumping it is part of committing a new net. Any version can be played
without code changes:

```
SALMON_NNUE_NET=nets/salmon_nnue_v2.npz python3 SalmonNNUE.py
```

All versions share the same architecture (768-feature per-perspective
encoding -> [768,256] accumulator -> 512-concat -> L1[512,32] -> sigmoid
value head, plus a [512,4096] from-to policy head, float16 `.npz`), so they
are interchangeable at load time — they differ only in training data and
schedule. A net is only committed if it measures stronger than the current
default (gauntlet anchor sweep + h2h, single-worker protocol — see
`gauntlet.py`); training candidates live in the gitignored
`salmon_nnue_dev.npz` until they pass that gate.

## Version history

| Net | Training data | Schedule | Measured strength (1s/move) |
|---|---|---|---|
| `salmon_nnue_v2.npz` | 4M Stockfish depth-10 positions | 20 epochs, loss 2.39→1.29 | ~1711 Elo (Python backend, ~3.4k sims/s) / ~2191 (Rust backend, ~56k sims/s); h2h vs Salmon 4.0/10 (PRs #8, #9) |
| `salmon_nnue_v3.npz` | 8M Stockfish depth-10 positions (v2's 4M + 80 new shards) | 30 epochs, loss 2.01→1.259 | ~2336 Elo (Rust backend); beat v2 9.5/10 h2h; **first net to beat classical Salmon** (8.0/10) (PR #10) |

v2 vs v3 in one line: **v3 is v2's recipe with double the data and 1.5× the
epochs** — same architecture, same labeler (Stockfish depth 10), same
inference cost, ~+500 Elo h2h.

The v1 net (600k depth-8 positions, crossover ~1400 vs Stockfish anchors)
predates this scheme and exists only in git history
(`git show 6d690d7:nets/salmon_nnue.npz`, pre-#8 `main`).

**Ratings from before and after the opening list aren't directly
comparable.** Every number above was measured with all games starting from the
initial position. `gauntlet.py` (gauntlet and h2h) now plays the openings in
`openings.txt`, each once with either colour: 50 lines of 8 plies, all between
-0.20 and +0.55 pawns for White by Stockfish 16 at depth 18 (1 thread, 64 MB
hash). Compare a candidate net with the current default in runs on the same
list.

Strength numbers are ballpark: 8 games/anchor and 10-game h2h on one idle
16-core machine; both engines are deterministic, so h2h games can repeat.
Elo is relative to Stockfish's `UCI_Elo` scale. Classical Salmon measures
~2000 on the same scale.

## DeepSalmon's nets

`deep_salmon_vN.npz` hold another kind of network without a policy head
(`nnue/valuenet.py`), in whole numbers. The default is `_DEFAULT_NET` in
`DeepSalmon.py` (currently **v3**), and `SALMON_DEEP_NET` plays another one:

```
SALMON_DEEP_NET=nets/deep_salmon_dev.npz python3 DeepSalmon.py
```

v3 has a new shape, with twice the sums per side, eight sets of them by where the king
is, and two layers more. DeepSalmon 0.3 and later play only that shape. v1 and v2 need
DeepSalmon 0.2.

| Net | Positions from searches | Samples | Strength in the same search |
|---|---|---|---|
| `deep_salmon_v1.npz` | 24M | 600M | +162 Elo (+117 to +212, 200 games, 15-20 ms a move) over a net trained on 7.7M, which was itself +377 (+312 to +470, 200 games) over the average of `salmon_nnue_v3.npz` and Salmon's evaluation |
| `deep_salmon_v2.npz` | 43M | 1000M | +39 Elo (+20 to +59, 800 games, 15-20 ms a move) over v1 |
| `deep_salmon_v3.npz` | 554M | 7,800M | +29 Elo (+11 to +47, 544 games, 60 ms a move) over the same after 3,400M samples, which was +73 (+43 to +104, 188 games) over the same after 1,200M, which was +25 (+1 to +50, 400 games) over v2 |

v2 and v3 were compared at the same time a move, not the same number of positions: v3
is slower, and gains more the longer it can think.

v1 and v2 learned from DeepSalmon's own searches and from 176M positions of people's
games (Lichess's public evaluations, CC0), all scored by Stockfish. v3 learned from its
own searches, scored by Stockfish 17.1's network, and from 1,200M published positions.
[`nnue/training/deep/`](../nnue/training/deep/README.md) says how, and why both are
needed.

The published positions come from these databases, made available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/):

- [xushawn/test80-bt4-relabel](https://huggingface.co/datasets/xushawn/test80-bt4-relabel),
  three files of Leela Chess Zero's training games from 2024;
- [vondele/master-binpacks_relabel](https://huggingface.co/datasets/vondele/master-binpacks_relabel),
  four files of Stockfish's training positions.

Both were scored by one of Leela's BT4 networks.

At 1 second a move, DeepSalmon with v2 beat the version with the average of
`salmon_nnue_v3.npz` and Salmon's evaluation 56-1 with 3 draws, about +545 Elo (it also
has two new search rules, worth about 10).
