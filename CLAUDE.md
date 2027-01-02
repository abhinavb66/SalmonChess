# CLAUDE.md

Guidance for working on SalmonChess, a chess project with five engines written
in Python and Rust.

## Overview

SalmonChess ships five UCI engines over cozy-chess boards (`cozy-chess` is a
fast native move generator; `python-chess` is kept for the tests as a
correctness oracle, for the web UI, for Salmon's book and tablebases, and for
the training pipeline):

- **Salmon** (`Salmon.py`) — classical alpha-beta search + hand-written
  evaluation.
- **SalmonNNUE** (`SalmonNNUE.py`) — NNUE-style value+policy network driving
  a Monte Carlo Tree Search (an Lc0-shaped search with an NNUE-style net).
- **SalmonNNUEPure** (`SalmonNNUEPure.py`) — the "pure NNUE" shape:
  classical-style alpha-beta search scoring leaves with SalmonNNUE's value
  head; no policy head by default, no tree.
- **SalmonPolicy** (`SalmonPolicy.py`) — plays the policy head's favourite
  legal move with no search (always queening). Not covered by the CI gauntlet
  or bench.
- **DeepSalmon** (`DeepSalmon.py`) — the strongest: a selective alpha-beta
  search that gives unpromising moves less depth and remembers what it learned
  from turn to turn. It scores positions with a network of its own, trained on
  positions from its own searches and from games of Leela and Stockfish.

All but SalmonPolicy search in Rust (`rust/`) when it is built, and in pure Python
otherwise, so the repo works without a Rust toolchain. Rust searches roughly 55x
(Salmon), 25x (SalmonNNUEPure), 100x (SalmonNNUE) and 140x (DeepSalmon) more
positions a second.

Ratings, from the CI gauntlet unless noted (1 s/move, Rust, against Stockfish at UCI_Elo
2300, 2500 and 2700):

- Salmon: 2587 ± 28 (720 games)
- SalmonNNUEPure: 2579 ± 25 (960 games)
- SalmonNNUE: 2534 ± 28 (720 games)
- DeepSalmon: 3488 (3452 to 3530; 600 games on one 4-core machine, not CI, against
  Stockfish 3190 only). It also beat Ethereal 12 by 402 (330 to 512; 100 games, both at
  1 s/move). Version 0.2 rated 3270 ± 45 over 200 games, and won 114 and drew 6 of 120
  games against the three engines above. CI plays it against Stockfish 3100 and 3190,
  because it beats CI's usual levels nearly every time. 3190 is the highest UCI_Elo there
  is, and DeepSalmon scores 85% against it, so measure a change against the previous
  version (`tools/match.py`).
- SalmonPolicy: ~880, extrapolated from 200 games against Stockfish 1320 at
  0.1 s/move.

**A rating shifts with the opponents**: the Python Salmon rated ~2020 against
Stockfish 1800-2200 but ~2360 against 2300-2700. Only compare numbers measured
against the same ones. A single CI run (120 games per version) can differ by
100 Elo by chance, so measure a strength change with a longer match.

All five speak UCI on stdin/stdout through the shared front end in `common.py`,
and all five are playable in the local web UI.

## Architecture

- `common.py` — shared engine plumbing: cozy<->UCI move translation
  (`to_uci`/`from_uci`, handling cozy's king-takes-rook castling encoding),
  `terminal_result` (mate/stalemate/fifty-move/insufficient material),
  `repeated_positions`, `parse_go` (time controls: `movetime`, `depth`,
  `wtime`/`btime`/`winc`/`binc`), and `run_uci_loop(name, author, bestmove_fn)` —
  the whole UCI stdin loop, parameterized by
  `bestmove_fn(board, depth, time, history, info=...)`.
  `Reporter` prints the UCI `info` lines every engine sends while it searches;
  MCTS and SalmonPolicy add `info string share <move> <percent>`, since UCI has
  no field for shares. `rust_extension()` loads the Rust build; one from before
  the searches could report counts as not built, with a warning on stderr.
- `Salmon.py` — thin entry point binding `run_uci_loop` to
  `rust_minimax.bestMove` when built, else `minimax.bestMove`
  (`SALMON_ENGINE=python` forces Python).
- `book.py`, `tablebase.py` — opt-in for Salmon, so that matches measure the
  search. `SALMON_BOOK=books/salmon_book.bin` (regenerate with
  `tools/gen_book.py`); `SALMON_SYZYGY=<directory of .rtbw/.rtbz files>`, probed
  at the root only.
- `minimax.py` — the classical search: negamax with fail-soft alpha-beta and
  principal variation search, iterative deepening within a time budget,
  quiescence (with delta pruning and lazy evaluation), a transposition table
  keyed by cozy's native `board.hash()` (at most `TT_LIMIT` positions; when full
  it forgets the shallowest), and killer/history move ordering. Boards advance
  by `copy.copy` + `play`.
- `eval.py` — classical static evaluation: piece values per phase
  (`phaseVals`), piece-square tables (separate endgame tables for pawns/kings),
  passed pawns (`PAWN_TERMS`) and mobility (`PIECE_TERMS`). The search updates
  material and tables incrementally (`state`/`update`/`evaluate`).
  `eval_board(board)` is White-relative (+ favors White).
  `tools/fit_eval.py` fits the term weights to Salmon's own games.
- `SalmonNNUE.py` — thin entry point; loads the net from `$SALMON_NNUE_NET`,
  else the current default version (`_DEFAULT_NET`), else fixed-seed random
  weights (bootable before training). Trained nets are versioned artifacts
  (`nets/salmon_nnue_vN.npz`, history in `nets/README.md`); bumping the
  default is part of committing a new net. `SALMON_NNUE_ENGINE=python` forces
  the Python search.
- `nnue/network.py` — 768-feature per-perspective encoding (piece x color x
  square, stm-mirrored), `[768,256]` shared-weight accumulator, 512-concat ->
  L1[512,32] -> sigmoid value head, plus a [512,4096] from-to policy head.
  NumPy float32 inference; float16 `.npz` weights; `Accumulator` updates
  incrementally on make-move (castling falls back to full recompute).
- `nnue/mcts.py` — PUCT tree search: policy priors (`PRIOR_MODE`
  policy/heuristic/blend), value-head leaf evaluation, terminal caching,
  draws by repetition on the path, time- or sims-capped.
- `SalmonNNUEPure.py` / `nnue/alphabeta.py` — thin entry point and Python
  search. The search mirrors `minimax.py` (shared constants/helpers imported
  from it, own TT/killer/history state; no principal variation search or lazy
  evaluation) but evaluates leaves with `Net.eval_cp` (side-to-move relative, so
  no `_sign`) and threads an `Accumulator` down the tree. Uses the same net
  loading as SalmonNNUE (`SalmonNNUE._load_net`).
  `SALMON_NNUE_PURE_ENGINE=python` forces the Python search.
  `SALMON_NNUE_PURE_POLICY=1` (off by default, Python only) ranks quiet moves by
  the policy head: ~5-8% fewer nodes, no demonstrated strength gain (+33 Elo,
  95% CI -18 to +85, 96 games).
- `DeepSalmon.py` / `nnue/deep.py` — thin entry point and Python search. Loads the
  net from `$SALMON_DEEP_NET`, else its own `_DEFAULT_NET`, else random weights
  that only know what pieces are worth. Unlike the other searches, an `Engine` object
  keeps its table and move statistics between turns, so a fixed-depth result
  depends on what was searched before: call `clear()` for a repeatable one.
  Every pruning rule was kept because it won a match; the results are in
  `docs/superpowers/plans/2026-12-30-deepsalmon.md` and `2026-12-31-deepsalmon-3400.md`.
  **Settings that won one by one gain far less together**: play them as a group before
  keeping them. `selective=False` turns
  all of them off. `SALMON_DEEP_ENGINE=python` forces the Python search.
- `nnue/valuenet.py` — DeepSalmon's network: a value head only, seen from each
  side with its own king on files e-h and one of 8 sets of weights by where that king
  is; 1024 sums per side, multiplied in pairs, then layers of 16 and 32, with 8 sets of
  weights by piece count. Whole numbers throughout, so Python and Rust give
  the same score to the last centipawn.
- `nnue/training/gen_data.py` — parallel, resumable Stockfish labeling of
  sampled positions into `data/shard_*.npz` (gitignored).
- `nnue/training/train.py` — PyTorch training (torch is training-only;
  play-time inference is NumPy) exporting to the `.npz` the engine loads.
- `nnue/training/deep/` — a Rust program that makes the training positions for
  DeepSalmon's net and trains it. It compiles the engine's own `rust/src/` files, so
  a change there can break it. `nnue/training/deep_weights.py` converts its output.
- `UI/` — Flask + plain-JS ES modules + cm-chessboard 8.12.12 (no jQuery,
  no build step) web app driving the engines over UCI as subprocesses
  (`UI/uci_client.py`, which sends each engine the game's start position plus
  the moves played). Hash-routed Lobby / Play / Lab tabs; the Lobby picks one
  opponent (from `UI/engines.json`) and your colour, and "Watch them fight" lets
  you pick both engines. The Lab shows the bot's live thinking from
  `GET /api/thinking`. The server keeps the `python-chess` game (per-ply
  SAN/material/eval swings, result reasons) and converts via FEN when calling
  `eval_board`.

### The Rust extension (`rust/`)

One PyO3 extension, `salmon_nnue_rs`, holds the Rust version of every search.
**It mirrors the Python exactly** (parity-tested: same moves, scores and node
counts), so change both together.

- `rust/src/ab.rs` — the alpha-beta shared by Salmon and SalmonNNUEPure, over an
  `Evaluator` trait. `rust/src/classic.rs` is Salmon's evaluation (`eval.py`).
  Adapters: `rust_minimax.py`, `nnue/rust_alphabeta.py`.
- `rust/src/deep.rs` — DeepSalmon's search (`nnue/deep.py`), over the same
  `Evaluator` trait. Adapter: `nnue/rust_deep.py`.
- `rust/src/valuenet.rs` — DeepSalmon's network (`nnue/valuenet.py`), with an AVX2
  path chosen at run time and a portable equivalent. Unlike `net.rs` it is exact on
  both. It refuses weights large enough to overflow.
- `rust/src/mcts.rs` — the MCTS (`nnue/mcts.py`). It makes the same decisions
  but stores less: a node gets its children on its second visit and keeps its
  board/accumulator from its eighth, and a tree that reaches 20M nodes is pruned
  to its well-visited part. Adapter: `nnue/rust_engine.py`.
- `rust/src/net.rs` — NNUE inference (`nnue/network.py`), with an x86 fast path
  chosen at run time and a portable equivalent, so no `target-cpu=native` is
  needed. By default the L1/policy matmuls run int8-quantized (u8 activations x
  i8 weights, per-row scales); the accumulator stays f32, so only eval is
  approximate (~1/127 steps). `SALMON_NNUE_QUANT=0` forces exact f32 (the parity
  tests use `make_engine(net, quant=False)`). It refuses a net with non-finite
  weights, or feature-transformer weights or biases above 1e6: the int8 input
  conversion is unchecked and relies on that.
- **Tree reuse:** after each search SalmonNNUE keeps the played child's subtree
  (stats only, at most 1M nodes) and promotes it to the root when the next `go`
  position matches one opponent reply; any other position searches fresh.
  `SALMON_NNUE_TREE_REUSE=0` disables it (the stateless tests pass
  `tree_reuse=False`).

## Conventions

- Evaluation is White-relative (absolute), except the NNUE value head (`Net.eval_cp`,
  used by SalmonNNUEPure, and the MCTS value), which is already side-to-move
  relative, so SalmonNNUEPure's negamax uses it without `_sign`. The searches
  convert to the side-to-move convention (negamax `_sign`, MCTS value flip)
  internally. `info` lines report scores from the side to move's view.
- Classical search pruning comes in two kinds: alpha-beta and quiescence
  cutoffs are *exact* (value-preserving); delta pruning and lazy evaluation
  (skipping the positional terms when they can't matter, `LAZY_MARGIN`) are
  *heuristic* (lossy). Search functions take a `delta` flag — pass
  `delta=False` to turn both off for an exact, value-preserving search.
- A position counts as a draw at its second occurrence on the search path, but
  positions from the game only once they have occurred twice
  (`common.repeated_positions`), so returning to a once-played position is
  searched normally.
- Reporting (`info`) must never change a search or cost it the move.
- MCTS values are in [-1,1] from the perspective of the player to move at
  the parent; the net's sigmoid value maps via `q = 2v - 1`.
- Comments use `#comment` (no leading space) to match the existing style.

## Brain

`brain/` holds what we learned the hard way: lessons, measurements and what was tried.
This file says how the project is; the brain says what misled us. Its index:

@brain/index.md

- **Read first.** Before acting, read the notes that touch your task.
- **Write** after a mistake, a correction or a surprising result (`/reflect`). One topic
  per file. Delete notes that are no longer true.
- **This repository is public.** Only project-technical content goes in: nothing about
  the owner, no secrets, no quotes from conversations. Anything personal or shared
  between projects belongs in the owner's private agent memory.
- `/ruminate` mines past conversations and `/meditate` prunes. Both are for occasional use.
- A hook rebuilds the index after edits. `test_brain.py` checks it.

## Running and testing

Install play-time dependencies (see `requirements.txt`):

```
pip install cozy-chess-py python-chess flask numpy
```

Run an engine directly (speaks UCI on stdin/stdout):

```
python3 Salmon.py
python3 SalmonNNUE.py
python3 SalmonNNUEPure.py
python3 SalmonPolicy.py
python3 DeepSalmon.py
```

Run the web UI (the Lobby picks your opponent and colour):

```
python3 UI/server.py
```

Run the test suites (plain Python, also pytest-compatible):

```
python3 test_perft.py           # move-gen correctness (perft + vs python-chess)
python3 test_eval.py
python3 test_minimax.py
python3 test_nnue.py            # feature/accumulator/inference guards
python3 test_mcts.py
python3 test_alphabeta.py       # NNUE alpha-beta (SalmonNNUEPure) vs un-pruned reference
python3 test_policy.py          # SalmonPolicy: legal, highest-logit move
python3 test_book.py            # Salmon's opening book
python3 test_tablebase.py       # Salmon's Syzygy probing
python3 test_info.py            # live search info lines; reporting never changes a search
python3 test_uci.py             # UCI smoke test of all five entry points
python3 test_rust_engine.py     # Rust<->Python parity: net + MCTS (skips if not built)
python3 test_rust_alphabeta.py  # Rust<->Python parity: SalmonNNUEPure (skips if not built)
python3 test_rust_minimax.py    # Rust<->Python parity: Salmon (skips if not built)
python3 test_deep.py            # DeepSalmon: exact without pruning, mates, draws (skips if not built)
python3 test_rust_deep.py       # Rust<->Python parity: DeepSalmon (skips if not built)
python3 test_gauntlet.py        # gauntlet: rating, PGNs, openings, resume, workers
python3 test_match.py           # tools/match.py: verdicts, game endings, openings, a real engine
python3 test_ci_matrix.py       # CI: changed paths -> engines + job matrix
python3 test_ci_bench.py        # CI: benchmark positions + signature
python3 test_ci_report.py       # CI: PR report rendering + pass/fail
python3 test_ci_workflow.py     # CI: step shell vs stub tools (needs bash, jq)
python3 test_ui_server.py       # web UI server (fake UCI client, no engines)
python3 test_brain.py           # brain/: index up to date, links resolve, the index hook
```

Is a change stronger? `python3 tools/match.py` builds the working tree and `main` (or any
commit) and plays them against each other in fast games until the result is clear. It
works for every engine (`--engine`) and for a new net alone (`--new-net`). Confirm what
it finds at a slower speed (`--ms`). `tools/match/` is for DeepSalmon only: both versions
run in one program, from openings more like those of real games, and it plays the
trainer's weights directly.

Benchmarks: `bench_speed.py` (the Python Salmon's nps), `bench_mcts.py` (MCTS sims/s,
Python vs Rust when built).

### CI

`.github/workflows/engine-ci.yml` runs on every PR to `main` (GitHub-hosted
Linux runners):

- `tests` — every `test_*.py`, with the Rust extension built and CPU torch
  installed (both imports are asserted, so the parity tests really run).
- For each engine the diff touches (`ci/matrix.py` maps paths to engines;
  `gauntlet.py`, `openings.txt`, `ci/**`, `requirements.txt`, `common.py`,
  `rust/**` and the workflow touch all four; SalmonNNUEPure also reruns when
  `SalmonNNUE.py`, `eval.py`, `minimax.py`, `nnue/network.py` or its nets change,
  and DeepSalmon when `eval.py` does, since they borrow from them): a
  Stockfish gauntlet, one job per (engine, PR or `main`, anchor), plus a speed
  benchmark of both trees (`ci/bench.py`, six positions). The harness always
  comes from the PR; only the engine under test is checked out at the other ref.
  A PR is compared with the `main` it is merged into; an engine the PR adds has no
  `main` version, so only the PR's is played.
- `report` — renders `ci/report.py` into one PR comment (edited in place on
  each push) and the run summary: Elo vs Stockfish for PR and `main`, speed,
  and whether the fixed-depth/fixed-sims search signature changed.

`tests` and `report` are required checks. `report` fails on crashes, missing
games, missing bench data or failed jobs — never on a low rating; reading the
numbers is the reviewer's call. A PR touching no engine skips the gauntlet and
bench and `report` passes quickly. A PR touching all four engines runs 22
gauntlet jobs besides `tests` and `bench`. GitHub runs 20 at once, so the last four
wait for a free runner. Each job plays 40 games and
takes 20-30 minutes (up to ~50 on a slow runner). Every engine plays at
1 s/move (Stockfish 0.3 s), one game per physical core, against the same three
Stockfish levels (`ANCHORS` in `ci/matrix.py`), so the engines' ratings are
comparable. Only DeepSalmon plays two stronger ones (`DEEP_ANCHORS`): compare its CI
rating with `main`'s, not with the other engines'. Rerun from the Actions tab
(re-run jobs, or `workflow_dispatch` on a branch to compare it with `main`;
dispatch runs post no PR comment, only the run summary). Speed is 3 reps per
tree, alternating PR/`main`, reported as median (min–max). `ci/bench.py`
imports engine internals, so a PR that changes that API may not bench on
`main`: that shows as "n/a (bench incompatible)" and does not fail `report`.

### Building the Rust extension (optional, much stronger engines)

With a [Rust toolchain](https://rustup.rs) installed:

```
pip install ./rust
```

Run it again whenever `rust/` changes: an outdated build makes the parity tests
fail, or keeps playing the old search. If several checkouts share a cargo target
directory, `touch rust/src/*.rs` before building, or cargo may reuse another
checkout's build. Binaries are gitignored, and building is never required.

### Training the NNUE net

Training needs torch (CPU wheel is fine):

```
pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cpu
python3 -m nnue.training.gen_data     # resumable; GEN_SHARDS/GEN_SHARD_SIZE/GEN_SF_DEPTH env
python3 -m nnue.training.train --smoke     # quick sanity run
python3 -m nnue.training.train --epochs 20     # exports nets/salmon_nnue_dev.npz
```

Strength: `GAUNTLET_ENGINE=SalmonNNUE.py python3 gauntlet.py` (vs Stockfish
UCI_Elo anchors) and `python3 gauntlet.py h2h 20` (Salmon vs SalmonNNUE, or any
two with `H2H_A`/`H2H_B`). Games start from the 50 openings in `openings.txt`,
each with either colour, and each is saved as PGN in `<results name>-pgn/` beside
the JSONL results (in CI, inside the gauntlet artifacts).
Keep the machine awake for unattended runs: if it sleeps mid-game, the UCI
driver's timer expires across the sleep and the game dies with a spurious
`TimeoutError` on resume (hold `SetThreadExecutionState(ES_CONTINUOUS |
ES_SYSTEM_REQUIRED)` for the run's duration; the sweep itself is resumable).
Measure a candidate via `SALMON_NNUE_NET=nets/salmon_nnue_dev.npz`; commit it
only if it beats the current default, as the next `nets/salmon_nnue_vN.npz`
(update `_DEFAULT_NET` in `SalmonNNUE.py` and `nets/README.md` with it).

DeepSalmon's net is trained differently, by a Rust program without torch:
`nnue/training/deep/README.md` has the steps. Measure a candidate via
`SALMON_DEEP_NET=nets/deep_salmon_dev.npz`; the winner becomes the next
`nets/deep_salmon_vN.npz`. **Don't trust its error on positions from games**: one net
with a quarter less of it than the old evaluation lost to that by 132 Elo, because it
had never seen the lopsided positions a search visits. The error on positions from
searches has agreed with the matches so far.

### Testing notes

- `test_perft.py` validates the cozy move generator against published perft
  counts and against `python-chess` (the oracle) over random games — run it
  first if you touch anything move-related.
- The strongest classical-search check is that pruned search equals an
  un-pruned reference (`test_minimax.py`, exact mode `delta=False`), plus
  that the transposition table preserves the exact value.
- The strongest NNUE checks are that the incremental accumulator equals a
  full recompute across random games (`test_nnue.py`) and that NumPy
  inference matches the torch training module (skips cleanly without torch).
- Tests use `make_random_net(seed=0)` — never the trained artifact.
- Keep the test suites fast (a few seconds). The un-pruned reference searches
  are exponential, so cap depth per position and prefer sparse positions for
  the deeper cases.

## Roadmap / TODO

Deferred follow-ups, roughly by impact per effort:

### SalmonNNUE
- **Bigger training run** (#25: more positions, higher label depth) and net-size
  experiments; measure each net with the gauntlet before committing it.
- **Underpromotion policy cells** (#26; promotions currently share one from-to
  cell) and Dirichlet noise if self-play training is ever added.
- Tried and dropped: leaf batching. The L1 matmul gains nothing per item, and
  sharing policy rows could save ~3% at most.

### SalmonNNUEPure
- **Value-only net trained for alpha-beta** (#28: no policy head; deeper labels
  or a WDL-blended target).

### Salmon
- **A joint refit of all evaluation weights**, piece-square tables included. With
  the tables as they are, pawn structure (-19 Elo) and king safety (-8) didn't
  help.
- Tried and dropped: reading mate/stalemate off the move list instead of calling
  `status()`, which takes ~5% of the time of generating the moves.

### DeepSalmon
- **Another training round**, on fresh positions from searches with the current net. It
  has helped every time so far (+29 Elo the last time).

### New engines
- **A drawing engine that out-draws Drawfish** (#31) — an engine tuned to
  steer games toward draws (for example, a contempt that rewards draws,
  and eval/search biased toward simplification, fortresses and repetition),
  measured by draw rate against Drawfish. Proposal:
  `docs/superpowers/specs/2026-12-27-drawing-engine-proposal.md`.

### Tooling
- **A verify skill** (`disable-model-invocation: true`, so it runs only when asked)
  that drives the engines as a user would, over UCI and in the web UI, never through
  search internals. Start with a `doctor` step: is the Rust build fresh, does each
  engine play Rust or Python, are the nets and Stockfish there? Require proof of both
  the trigger and the end state, wait on `readyok`/`bestmove` instead of sleeping,
  check the rules against `python-chess`, keep one page per engine under
  `references/features/`, and isolate parallel runs from the main checkout's build.

### CI
- **Move the CI gauntlet and bench to a self-hosted homelab runner** (#35) once
  the homelab exists (more cores, stable hardware, numbers comparable across runs
  and with `nets/README.md`). Before doing it: restrict self-hosted jobs to
  same-repo PRs, never forks
  (`github.event.pull_request.head.repo.full_name == github.repository`); keep
  the machine awake during runs; keep one game per core; run the bench after the
  gauntlet, never at the same time.
