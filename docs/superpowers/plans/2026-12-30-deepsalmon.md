# DeepSalmon Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add DeepSalmon, a selective alpha-beta engine that beats Salmon, SalmonNNUEPure and SalmonNNUE at 1 s/move.

**Architecture:** A new Rust search (`rust/src/deep.rs`) over the existing `ab::Evaluator` trait, with a fixed-size table that survives between turns. `nnue/deep.py` is its Python mirror. `DeepSalmon.py` binds either to the shared UCI loop.

**Tech Stack:** Rust, PyO3 0.26, cozy-chess 0.3.4, NumPy.

**Spec:** `docs/superpowers/specs/2026-12-30-deepsalmon-design.md`

## Global Constraints

- Existing engines keep the same moves, scores and node counts.
- Mate is `±(1_000_000 - ply)` at the Python boundary (`common.MATE`); castling is king-takes-rook inside, standard UCI outside.
- A path repetition is a draw at once; a game position only once it has occurred twice (`common.repeated_positions`).
- Reporting never changes a search and never costs the move.
- Comments are `#comment` / `//comment`. Test suites stay a few seconds long.
- Every lossy rule stays only if it wins its match (SPRT, bounds 0 and +15 Elo, alpha = beta = 0.05, capped at 800-1000 games; at the cap a positive score is kept), on random openings, never on `openings.txt`.

## Review Focus

- A position already mated, stalemated or drawn by fifty moves at the root: a legal move if one exists, else `0000`, never a panic.
- A movetime too short to finish depth 1 (0-5 ms): still a legal move, within about 20 ms.
- Zugzwang endgames (king and pawns): null move must not turn a win or draw into a wrong score.
- Hundreds of plies of history, or a new game in the same process: no stale repetition draws, no table overflow.
- Very deep forced lines: the ply cap holds, with no out-of-bounds access.

---

### Task 1: Match runner (scratch only, not committed)

A Rust binary that links two snapshots of `rust/src` as crates `old` and `new`, plays paired games on 4 threads from random balanced openings (8 random plies, |Salmon depth-6 score| <= 80), adjudicates by `common.py`'s rules, and stops by SPRT.

- [ ] Snapshot script and runner build; `old` against an identical `new` scores within 95% of 50%.

### Task 2: Exact core

**Files:** Create `rust/src/deep.rs`, `test_deep.py`. Modify `rust/src/lib.rs`, `rust/src/ab.rs` (visibility only).

**Produces:**
- `deep::Engine::new(tt_mb: usize, selective: bool)`, `deep::Engine::best_move<E: Evaluator>(&mut self, eval: &E, board: &Board, game: &[u64], max_depth: u32, movetime_s: f64, report: Option<&mut dyn FnMut(ab::Iteration)>) -> ab::SearchResult`
- Python class `salmon_nnue_rs.DeepEngine(net_engine, tt_mb, selective=True)` with `search(fen, history, max_depth, movetime_s, report=None) -> (uci, score, nodes, depth)` and `clear()`.

- [ ] Test: with `selective=False`, the score at depths 1-4 equals `RustEngine.ab_value(fen, [], d, delta=False, use_tt=False)` on `test_rust_alphabeta.POSITIONS` and on random-game positions.
- [ ] Tests: mate in one and ladder mate, `ONE_VISIT`/`TWO_VISITS` repetition rule, fifty-move boundary, no legal moves gives `0000`, each Review Focus line.
- [ ] Implement, pass, commit.

### Task 3: Selective rules

Add in this order, each with a match against the previous best: table kept between turns and partial iterations used; null move; late-move reductions; reverse futility; late-move pruning and futility; static exchange pruning; aspiration windows; extensions; history refinements; evaluation corrections. Record every result, kept or not, in the table at the end of this file.

- [ ] `see_ge(board: &Board, mv: Move, threshold: i32) -> bool` matches a brute-force exchange search on random positions before any rule uses it.
- [ ] Rules added and measured. Commit after each kept group.

### Task 4: Evaluation choice

- [ ] Match the v3 net against `Classic` inside the finished search at 25 ms and 200 ms a move; keep the winner as default.

### Task 5: Python mirror

**Files:** Create `nnue/deep.py`, `nnue/rust_deep.py`, `test_rust_deep.py`.

- [ ] Parity test: same move, score and node count as Rust with exact inference (`dyadic_net`, `quant=False`) at fixed depths.
- [ ] Implement, pass, commit.

### Task 6: Join the lineup

**Files:** Create `DeepSalmon.py`. Modify `UI/engines.json`, `ci/matrix.py` (key `deep`), `ci/bench.py`, `ci/report.py`, `test_uci.py`, `test_info.py`, `test_ci_*.py`.

- [ ] Tests list the engine first and fail; then implement; all suites pass.

### Task 7: Prove it and document it

- [ ] 1 s/move from `openings.txt`: 100 games each against Salmon, SalmonNNUEPure and SalmonNNUE; every 95% interval above zero.
- [ ] Rate against Stockfish 2300, 2500 and 2700 as CI does.
- [ ] Update `README.md`, `CLAUDE.md`; run every suite; push the branch.

## Match results

| Change | Elo | 95% CI | Games | ms/move | Kept |
|---|---|---|---|---|---|
| Exact core vs SalmonNNUEPure | +142 | +97 to +192 | 240 | 25 | - |
| Null move, first try (10 ms is too shallow for it) | -1 | -16 to +14 | 1500 | 10 | no |
| Late move reductions | +89 | +49 to +131 | 228 | 10 | yes |
| Integer evaluation (`fastnet.rs`) | +166 | +129 to +206 | 300 | 15 | yes |
| Reverse futility | +62 | +29 to +97 | 322 | 15 | yes |
| Late move pruning + futility, first margins | -112 | -167 to -61 | 174 | 15 | no |
| Static exchange in ordering and quiescence, quiescence futility | +67 | +33 to +104 | 282 | 15 | yes |
| Table in quiescence | +73 | +37 to +110 | 256 | 15 | yes |
| Continuation history | +54 | +23 to +86 | 372 | 15 | yes |
| Capture history | -11 | -33 to +11 | 800 | 15 | no |
| Null move again, with the rules above | +8 | -11 to +27 | 1000 | 15 | yes |
| Aspiration windows | +119 | +92 to +148 | 500 | 15 | yes |
| Late move pruning, wider margins | +121 | +74 to +174 | 152 | 15 | yes |
| Futility, wider margins | +2 | -19 to +23 | 800 | 15 | no |
| Skipping moves that lose material | +23 | +2 to +44 | 800 | 15 | yes |
| Check extensions | -0 | -20 to +20 | 800 | 15 | no |
| Internal iterative reduction | -22 | -46 to +2 | 556 | 15 | no |
| Correction history | +76 | +40 to +114 | 250 | 15 | yes |
| History pruning | +0 | -21 to +22 | 800 | 15 | no |
| Razoring | +15 | -8 to +38 | 600 | 15 | yes |
| Evaluation fading towards the fifty-move limit | -58 | -97 to -22 | 234 | 15 | no |
| Singular extensions | +30 | +5 to +55 | 600 | 40 | yes |
| Futility and history pruning again, together | -6 | -30 to +17 | 600 | 60 | no |
| Salmon's hand-written evaluation instead of the network | +2 | -31 to +35 | 400 | 40 | - |
| Average of the network and the hand-written evaluation | +67 | +33 to +101 | 312 | 40 | yes |

Overall, on the same runner at 100 ms a move, before the last three rows were
decided: 97 wins, 3 draws and no losses in 100 games against Salmon, and 100 wins
in 100 against SalmonNNUEPure.

A match that stops early overstates the gain: by simulation, a true +40 is
reported as about +50 when accepted. Aspiration windows were checked further
because +119 is far more than usual. Identical versions scored +8 (-18 to +33,
500 games), so the runner is fair, and at a fixed depth of 7 the gain is only +24
(+3 to +45, 700 games). The rest appears only when the clock cuts searches short.

## Result at 1 second a move

The real engine scripts over UCI, 40 games each from `openings.txt`, one game per
core. No game was adjudicated.

| Opponent | Wins | Draws | Losses | Elo | 95% CI |
|---|---|---|---|---|---|
| Salmon | 35 | 5 | 0 | +470 | +363 to +726 |
| SalmonNNUEPure | 39 | 1 | 0 | +759 | at least +569 |
| SalmonNNUE | 39 | 1 | 0 | +759 | at least +569 |

Against Stockfish (0.3 s a move, 40 games per level):

| UCI_Elo | Wins | Draws | Losses |
|---|---|---|---|
| 2300 | 38 | 2 | 0 |
| 2500 | 30 | 8 | 2 |
| 2700 | 27 | 11 | 2 |
| 3100 | 5 | 10 | 25 |

Rating: 2900 (95% CI +-105), or 2897 on the three levels CI uses.

## Second round: a network of its own

Asked to make DeepSalmon stronger still, I replaced the average of SalmonNNUE's
network and Salmon's evaluation with a network trained for this search
(`nnue/valuenet.py`; how it is trained: `nnue/training/deep/README.md`). Same runner,
random openings, one game per core.

| Network | Against | Elo | 95% CI | Games | ms/move | Kept |
|---|---|---|---|---|---|---|
| Trained on people's games only, 256 sums a side | the average | -132 | -192 to -79 | 176 | 15 | no |
| ... trained to be averaged with Salmon's evaluation | ... averaged as it is | -253 | -372 to -170 | 66 | 15 | no |
| 60% of its samples from DeepSalmon's searches | the average | +252 | +201 to +315 | 200 | 15 | yes |
| ... 30% | 60% | -33 | -64 to -1 | 300 | 15 | no |
| 4 sets of inputs by king position | 1 set | -36 | -63 to -9 | 400 | 20 | no |
| 512 sums a side | 256 | +14 | -13 to +41 | 400 | 20 | yes |
| ... | the average | +377 | +312 to +470 | 200 | 20 | - |
| 24M search positions instead of 7.7M (v1) | 7.7M | +162 | +117 to +212 | 200 | 20 | yes |
| v1 with 1/8 of Salmon's evaluation | v1 | -4 | -28 to +20 | 500 | 15 | no |
| 43M search positions (v2) | v1 | +39 | +20 to +59 | 800 | 15 | yes |

The error on positions from people's games was a poor guide: the first network had a
quarter less of it than the average and lost. Those positions are nearly all balanced,
while a search spends its time on lopsided ones.

Search rules, with v1 or v2:

| Change | Elo | 95% CI | Games | ms/move | Kept |
|---|---|---|---|---|---|
| Without null move | -23 | -45 to -2 | 586 | 12 | no |
| Without razoring | -26 | -48 to -3 | 512 | 12 | no |
| A capture that wins far more than needed ends the search early (probcut) | +15 | -1 to +31 | 1000 | 12 | yes |
| Correction by the last two moves | +10 | -6 to +27 | 1000 | 12 | yes |
| ... both, with v2 | +6 | -9 to +20 | 1200 | 15 | yes |
| Move history four plies back | +1 | -15 to +17 | 1000 | 12 | no |
| More reduction without a table move | -25 | -47 to -3 | 488 | 12 | no |
| More reduction when the table's move is a capture | -4 | -20 to +12 | 1000 | 12 | no |
| Reducing later winning captures | -1 | -16 to +15 | 1000 | 12 | no |
| Internal iterative reduction, again | -21 | -41 to -1 | 576 | 12 | no |
| A reduced move that does well is searched again one ply deeper, or one less if barely | +16 | +0 to +33 | 1000 | 12 | no |
| ... only one less | -26 | -46 to -6 | 672 | 12 | no |
| ... only one deeper, early in the line | +3 | -11 to +18 | 1200 | 15 | no |
| All 26 search numbers, tuned by 9,000 pairs of games at 10 ms (SPSA) | +10 | -5 to +26 | 1200 | 15 | no |
| ... the same at a slower speed | -10 | -31 to +11 | 500 | 60 | no |

"One ply deeper" won its match but was dropped: the depth can then stop falling along a
line, and from 2 of 30 random positions a depth-9 search took over 20 times as long as
any other. `test_deep.py` now checks for this.

### Result at 1 second a move

The real engine scripts over UCI from `openings.txt`, one game per core.

Against the version from the first round: 56 wins, 3 draws, 1 loss, +545 Elo (95% CI
+419 to +1182).

Against Salmon, SalmonNNUEPure and SalmonNNUE: 38 wins, 2 draws and no losses in 40
games each.

Against Stockfish (0.3 s a move, 40 games per level):

| UCI_Elo | Wins | Draws | Losses | First round, for comparison |
|---|---|---|---|---|
| 2300 | 40 | 0 | 0 | 38, 2, 0 |
| 2500 | 39 | 1 | 0 | 30, 8, 2 |
| 2700 | 37 | 3 | 0 | 27, 11, 2 |
| 3100 | 18 | 20 | 2 | 5, 10, 25 |
| 3190 | 14 | 23 | 3 | - |

Rating: 3270 (95% CI 3227 to 3317), the single number that fits all 200 games best. On
the four levels both versions met, the same fit gives 3253 for this one and 2903 for the
first. `gauntlet.py`'s own estimate, the mean over levels, is 3231: it counts a 100%
score as 99%, so it understates a rating far above a level.
