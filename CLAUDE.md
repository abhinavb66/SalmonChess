# CLAUDE.md

Guidance for working on SalmonChess, a chess project with three engines written
in Python.

## Overview

SalmonChess ships three UCI engines over cozy-chess boards (`cozy-chess` is a
fast native move generator; `python-chess` is kept for the tests as a
correctness oracle, for the web UI, and for the training pipeline):

- **Salmon** (`Salmon.py`) — classical alpha-beta search + hand-written
  evaluation. ~2000 Elo measured vs Stockfish UCI_Elo anchors.
- **SalmonNNUE** (`SalmonNNUE.py`) — NNUE-style value+policy network driving
  a Monte Carlo Tree Search (an Lc0-shaped search with an NNUE-style net).
  Ships a Rust hot loop (`rust/`) that the engine prefers when built, with a
  pure-Python fallback so the repo works without a Rust toolchain.
- **SalmonPure** (`SalmonPure.py`) — the "pure NNUE" shape: classical-style
  alpha-beta search (negamax, quiescence, TT, killers/history) scoring
  leaves with SalmonNNUE's value head via an incremental accumulator; no
  policy head, no tree. Pure Python/NumPy. Measured at 1 s/move on the CI
  runners (PR #42, 240 games): ~2061 ± 45 Elo vs Stockfish UCI_Elo anchors,
  in the same run as Salmon ~2027 ± 44 and SalmonNNUE (Rust) ~2453 ± 49.
  Earlier, on a different machine, only 6 games of h2h had it at 1.5/6 vs
  Salmon (~-190 Elo); on CI hardware the two now rate about level. 4/6 vs
  SalmonNNUE (~+120 Elo), but that last run had no Rust extension, so
  SalmonNNUE was its Python MCTS on the same v3 net: a like-for-like Python
  search comparison, not a match against the Rust SalmonNNUE. Speed: ~33-39k
  nps at fixed depth 5 (~0.6x classical Salmon's 57-65k), 64k vs 90k nodes in
  2 s. So at Python speeds alpha-beta seems to extract more from this net than
  ~3k sims/s of MCTS, yet the 6-game h2h went to the hand-written eval.

All three speak UCI on stdin/stdout through the shared front end in `common.py`,
and all three are playable in the local web UI.

## Architecture

- `common.py` — shared engine plumbing: cozy<->UCI move translation
  (`to_uci`/`from_uci`, handling cozy's king-takes-rook castling encoding),
  `terminal_result` (mate/stalemate/fifty-move/insufficient material),
  `parse_go` (time controls: `movetime`, `depth`, `wtime`/`btime`/`winc`/
  `binc`), and `run_uci_loop(name, author, bestmove_fn)` — the whole UCI
  stdin loop, parameterized by `bestmove_fn(board, depth, time, history)`.
- `Salmon.py` — thin entry point binding `run_uci_loop` to `minimax.bestMove`.
- `minimax.py` — the classical search: negamax with fail-soft alpha-beta,
  iterative deepening within a time budget, quiescence (with delta pruning),
  a transposition table keyed by cozy's native `board.hash()`, and
  killer/history move ordering. Boards advance by `copy.copy` + `play`.
- `eval.py` — classical static evaluation: centipawn piece values plus
  piece-square tables (separate middlegame/endgame tables for pawns/kings).
  `eval_board(board)` is White-relative (+ favors White).
- `SalmonNNUE.py` — thin entry point; loads the net from `$SALMON_NNUE_NET`,
  else the current default version (`_DEFAULT_NET`), else fixed-seed random
  weights (bootable before training). Trained nets are versioned artifacts
  (`nets/salmon_nnue_vN.npz`, history in `nets/README.md`); bumping the
  default is part of committing a new net.
- `nnue/network.py` — 768-feature per-perspective encoding (piece x color x
  square, stm-mirrored), `[768,256]` shared-weight accumulator, 512-concat ->
  L1[512,32] -> sigmoid value head, plus a [512,4096] from-to policy head.
  NumPy float32 inference; float16 `.npz` weights; `Accumulator` updates
  incrementally on make-move (castling falls back to full recompute).
- `nnue/mcts.py` — PUCT tree search: policy priors (`PRIOR_MODE`
  policy/heuristic/blend), value-head leaf evaluation, terminal caching,
  2-fold path repetition seeded from game history, time- or sims-capped.
- `rust/` — a Rust re-implementation of the NNUE inference + MCTS as a PyO3
  extension (`salmon_nnue_rs`), mirroring `nnue/mcts.py` and
  `nnue/network.py` semantics exactly (parity-tested). ~30x faster than the
  Python search on this machine. `nnue/rust_engine.py` adapts it to the
  `bestMove` contract; `SalmonNNUE.py` uses it when importable, else the
  Python MCTS (`SALMON_NNUE_ENGINE=python` forces the fallback).
  By default the L1/policy matmuls run int8-quantized (u8 activations x i8
  weights, per-row scales, AVX2 `maddubs` with runtime detection and an
  equal-result scalar fallback) for ~25-30% more sims/s; the accumulator and
  its incremental updates stay f32, so only eval is approximate (~1/127
  steps). `SALMON_NNUE_QUANT=0` forces exact-f32 inference (used by the
  parity tests via `make_engine(net, quant=False)` and for A/B runs).
  The engine also keeps its search tree across moves by default: after each
  search it retains the played child's subtree (stats only — per-node
  boards/accumulators are stripped and rematerialize lazily — capped at 1M
  nodes, else dropped), and when the next `go` position matches one opponent
  reply, that subtree is promoted to the root instead of starting cold; any
  other position misses and searches fresh. `SALMON_NNUE_TREE_REUSE=0`
  disables it (the stateless tests pass `tree_reuse=False`).
- `nnue/training/gen_data.py` — parallel, resumable Stockfish labeling of
  sampled positions into `data/shard_*.npz` (gitignored).
- `nnue/training/train.py` — PyTorch training (torch is training-only;
  play-time inference is NumPy) exporting to the `.npz` the engine loads.
- `SalmonPure.py` / `nnue/alphabeta.py` — thin entry point binding
  `run_uci_loop` to `alphabeta.bestMove`; the search mirrors `minimax.py`
  (shared constants/helpers imported from it, own TT/killer/history state)
  but evaluates leaves with `Net.eval_cp` (side-to-move relative, so no
  `_sign`) and threads an `Accumulator` down the tree. Uses the same net
  loading as SalmonNNUE (`SalmonNNUE._load_net`).
- `UI/` — Flask + plain-JS ES modules + cm-chessboard 8.12.12 (no jQuery,
  no build step) web app driving the engines over UCI as subprocesses
  (`UI/uci_client.py`). Hash-routed Lobby / Play / Lab tabs; the Lobby picks
  one opponent (Salmon, SalmonNNUE or SalmonPure) and your colour; "Watch them fight" is always Salmon vs SalmonNNUE. The server
  keeps the `python-chess` game (per-ply SAN/material/eval swings, result
  reasons) and converts via FEN when calling `eval_board`.

## Conventions

- Evaluation is White-relative (absolute), except the NNUE value head (`Net.eval_cp`, used by SalmonPure, and the MCTS value), which is already side-to-move relative, so SalmonPure's negamax uses it without `_sign`. The searches convert to the
  side-to-move convention (negamax `_sign`, MCTS value flip) internally.
- Classical search pruning comes in two kinds: alpha-beta and quiescence
  cutoffs are *exact* (value-preserving); delta pruning is *heuristic*
  (lossy). Search functions take a `delta` flag — pass `delta=False` for an
  exact, value-preserving search.
- MCTS values are in [-1,1] from the perspective of the player to move at
  the parent; the net's sigmoid value maps via `q = 2v - 1`.
- Comments use `#comment` (no leading space) to match the existing style.

## Running and testing

Install play-time dependencies (see `requirements.txt`):

```
pip install cozy-chess-py python-chess flask numpy
```

Run an engine directly (speaks UCI on stdin/stdout):

```
python3 Salmon.py
python3 SalmonNNUE.py
python3 SalmonPure.py
```

Run the web UI (the Lobby picks your opponent and colour):

```
python3 UI/server.py
```

Run the test suites (plain Python, also pytest-compatible):

```
python3 test_perft.py     # move-gen correctness (perft + vs python-chess)
python3 test_eval.py
python3 test_minimax.py
python3 test_nnue.py      # feature/accumulator/inference guards
python3 test_mcts.py
python3 test_alphabeta.py  # NNUE alpha-beta (SalmonPure) vs un-pruned reference
python3 test_uci.py       # UCI smoke test of all three entry points
python3 test_rust_engine.py  # Rust<->Python parity (skips if not built)
python3 test_gauntlet.py     # gauntlet rating math + shortfall detection
python3 test_ci_matrix.py    # CI: changed paths -> engines + job matrix
python3 test_ci_report.py    # CI: PR report rendering + pass/fail
python3 test_ui_server.py    # web UI server (fake UCI client, no engines)
```

Benchmarks: `bench_speed.py` (alpha-beta nps), `bench_mcts.py` (MCTS sims/s,
Python vs Rust when built).

### CI

`.github/workflows/engine-ci.yml` runs on every PR to `main` (GitHub-hosted
Linux runners):

- `tests` — every `test_*.py`, with the Rust extension built (its import is
  asserted, so the parity tests really run).
- For each engine the diff touches (`ci/matrix.py` maps paths to engines;
  `gauntlet.py`, `ci/**`, `requirements.txt` and the workflow touch all three;
  SalmonPure also reruns when `minimax.py`, `eval.py`, `SalmonNNUE.py`,
  `nnue/network.py` or `nets/**` change, since it borrows from them): a
  Stockfish gauntlet, one job per (engine, PR or `main`, anchor), plus a speed
  benchmark of both trees (`ci/bench.py`). The harness always comes from the
  PR; only the engine under test is checked out at the other ref.
- `report` — renders `ci/report.py` into one PR comment (edited in place on
  each push) and the run summary: Elo vs Stockfish for PR and `main`, speed,
  and whether the fixed-depth/fixed-sims search signature changed.

`tests` and `report` are required checks. `report` fails on crashes, missing
games, missing bench data or failed jobs — never on a low rating; reading the
numbers is the reviewer's call. A PR touching no engine skips the gauntlet and
bench and `report` passes quickly. A PR touching all three engines runs 18
gauntlet jobs, which with `tests` and `bench` is exactly GitHub's limit of 20
concurrent jobs, so a fourth engine would queue. Every engine plays at 1 s/move
(Stockfish 0.3 s), one game per physical core: Salmon's usual fixed depth 6 takes ~15 s
a middlegame move, so ~5x fewer games would fit in the ~1 hour budget. The
catch: Salmon's CI rating is not on the `nets/README.md` depth-6 scale — read
it against the `main` baseline in the same report. Rerun from the Actions tab
(re-run jobs, or `workflow_dispatch` on a branch to compare it with `main`;
dispatch runs post no PR comment, only the run summary). Speed is 3 reps per
tree, alternating PR/`main`, reported as median (min–max). `ci/bench.py`
imports engine internals, so a PR that changes that API may not bench on
`main`: that shows as "n/a (bench incompatible)" and does not fail `report`.

### Building the Rust engine (optional, speeds up SalmonNNUE ~30x)

```
pip install maturin
cd rust && maturin build --release
pip install target/wheels/salmon_nnue_rs-*.whl
```

(`maturin develop` needs a virtualenv; `build` + `pip install` works without
one.) Binaries are gitignored — the engine falls back to pure Python when the
extension is absent, so building is never required. The default release build
is portable; the dot products are hand-vectorized (8 accumulator lanes) so no
`target-cpu=native` is needed.

### Training the NNUE net

Training needs torch (CPU wheel is fine):

```
pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cpu
python3 -m nnue.training.gen_data     # resumable; GEN_SHARDS/GEN_SHARD_SIZE/GEN_SF_DEPTH env
python3 -m nnue.training.train --smoke     # quick sanity run
python3 -m nnue.training.train --epochs 20     # exports nets/salmon_nnue_dev.npz
```

Strength: `GAUNTLET_ENGINE=SalmonNNUE.py python3 gauntlet.py` (vs Stockfish
UCI_Elo anchors) and `python3 gauntlet.py h2h 20` (Salmon vs SalmonNNUE).
Keep the machine awake for unattended runs: if it sleeps mid-game, the UCI
driver's timer expires across the sleep and the game dies with a spurious
`TimeoutError` on resume (hold `SetThreadExecutionState(ES_CONTINUOUS |
ES_SYSTEM_REQUIRED)` for the run's duration; the sweep itself is resumable).
Measure a candidate via `SALMON_NNUE_NET=nets/salmon_nnue_dev.npz`; commit it
only if it beats the current default, as the next `nets/salmon_nnue_vN.npz`
(update `_DEFAULT_NET` in `SalmonNNUE.py` and `nets/README.md` with it).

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

### Classical engine performance (the Python search loop is the bottleneck)
- **Read terminals off the move list** instead of calling `status()` per node.
  cozy's `status()` runs its own move generation to detect checkmate/stalemate,
  roughly doubling movegen per node. Generate moves once; an empty list plus
  `checkers()` distinguishes mate from stalemate. Likely the biggest easy win.
- **Re-add incremental evaluation** on the cozy board (`eval_board` is
  recomputed at every leaf).
- **Compiled full-search rewrite** (Cython, or Rust + PyO3 on top of
  cozy/shakmaty) — the order-of-magnitude option.

### SalmonNNUE
- **Leaf batching + virtual loss** in MCTS (amortize net calls). With int8
  inference and tree reuse landed, per-sim cost is now mostly board/search
  work (movegen, terminal checks, arena), so search-side wins matter more
  than further eval speed.
- **Bigger training run** (more positions, higher label depth) and net-size
  experiments; measure each net with the gauntlet before committing it.
- **Underpromotion policy cells** (promotions currently share one from-to
  cell) and Dirichlet noise if self-play training is ever added.

### SalmonPure
- **Rust port of the alpha-beta search** reusing `rust/src/net.rs` int8
  inference + accumulator, the order-of-magnitude speedup; makes h2h
  against the Rust SalmonNNUE fair.
- **Value-only net trained for alpha-beta** (no policy head; deeper labels
  or a WDL-blended target).
- **Policy-only player** (top policy move, no search), ~10 lines; shows
  what the policy head knows alone.
- **Policy-head move ordering** in alpha-beta (no longer "pure", but
  measures how much of MCTS's edge is the priors).

### Evaluation & search features (classical engine strength)
- Richer evaluation: king safety, pawn structure, mobility, passed pawns.
- Principal-variation / aspiration windows.
- Opening book; endgame tablebases.

### Correctness refinements (minor)
- `insufficient_material` (common.py) is simplified: it does not catch
  same-colored-bishop (KBvKB) draws or KNN nuances python-chess handles.
- Repetition is a 2-fold-in-search heuristic (seeded from game history) in
  both engines rather than strict threefold.

### Web UI
- **Stream the bots' search over UCI `info` lines** so the UI's Lab tab can
  show live engine thinking. Today both engines print only `bestmove`
  (`common.run_uci_loop`), and the UI's eval is the separate classical
  `eval_board`, not the bot's own opinion. Emit `info depth/score/nodes/nps/pv`
  from `minimax.py`, and for SalmonNNUE per-candidate visit shares (Python
  `nnue/mcts.py` and the Rust engine, kept parity-tested); then read them in
  `UI/uci_client.py` and show them in the Lab ("bot is considering Nxe5 62%",
  sims/s, best line).

### New engines
- **A drawing engine that out-draws Drawfish** — a third engine tuned to
  steer games toward draws (for example, a contempt that rewards draws,
  and eval/search biased toward simplification, fortresses and repetition),
  measured by draw rate against Drawfish.

### CI
- **Move the CI gauntlet and bench to a self-hosted homelab runner** once the
  homelab exists (more cores, stable hardware, numbers comparable across runs
  and with `nets/README.md`). Before doing it: restrict self-hosted jobs to
  same-repo PRs, never forks
  (`github.event.pull_request.head.repo.full_name == github.repository`); keep
  the machine awake during runs; keep one game per core for SalmonNNUE; run
  the bench after the gauntlet, never at the same time.

### Housekeeping
- `bench_speed.py`'s old PyPy angle is stale — cozy-chess is a Rust extension,
  so the CPython-vs-PyPy comparison may not apply.
