# SalmonPure (alpha-beta + NNUE) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a third UCI engine, **SalmonPure**: a Stockfish-shaped "pure NNUE" engine where an alpha-beta search scores positions with the NNUE value head. It has no MCTS and doesn't use the policy head. The point is to compare its structure and play with Salmon (alpha-beta + hand-written eval) and SalmonNNUE (MCTS + the same net). Strength is secondary.

**Architecture:** A new search module `nnue/alphabeta.py` mirrors `minimax.py`: fail-soft negamax, iterative deepening, quiescence with delta pruning, a TT, and killer/history ordering. It also threads an `nnue.network.Accumulator` down the tree, updated incrementally on each move. That incremental update is the defining NNUE trick. Leaves are scored by a new `Net.eval_cp`, which returns the value head's pre-sigmoid output ×400. That is exactly centipawns, because training used `target = sigmoid(cp/400)` (`nnue/training/train.py:125`). The entry point `SalmonPure.py` loads the same net as SalmonNNUE (`v3` by default) and plugs into `common.run_uci_loop`. Holding the net fixed means any difference from SalmonNNUE comes from the search.

**Tech Stack:** Python 3, cozy-chess, NumPy (the existing `nnue/network.py` inference). No new dependencies.

**Spec:** None yet. This plan came straight from the request "a pure NNUE engine … mainly to see how its structure and play differs", and the Design Decisions below stand in for a spec. Confirm them before executing.

## Design Decisions (confirm before executing)

1. **"Pure NNUE" means alpha-beta + NNUE eval** (the Stockfish/NNUE-engine shape), not "play the policy head's top move with no search". A policy-only player would be a ~10-line toy and not much of an engine. It is listed under Out of Scope as a cheap side experiment.
2. **Reuse the trained v3 net unchanged.** SalmonNNUE and SalmonPure then evaluate positions identically, so h2h results isolate the effect of MCTS vs alpha-beta. A value-only net trained for alpha-beta is a later experiment.
3. **Python only.** The Rust port is out of scope. Expect low nps (incremental accumulator + a NumPy 512×32 matmul per evaluated node), so expect it to be weaker than the Rust SalmonNNUE. That is acceptable per the request.
4. **Separate module, shared helpers.** `nnue/alphabeta.py` imports the stateless helpers and constants from `minimax.py` instead of copying them. It keeps its own TT/killer/history state, so the two engines never share mutable globals. `minimax.py` is not modified.
5. **Name:** `SalmonPure.py`, UCI `id name SalmonPure0.1`, UI label "SalmonPure (alpha-beta NNUE)".

## Global Constraints

- No new dependencies; play-time code is NumPy + cozy-chess only.
- Comments use `#comment` (no leading space).
- `Salmon.py`, `minimax.py`, `SalmonNNUE.py` and the Rust engine behave exactly as before.
- Tests use `network.make_random_net(seed=0)`, never a trained artifact, and each suite stays at a few seconds. Cap the depth of the un-pruned reference searches (≤3, and ≤2 from the start position).
- The search takes the repo's `delta` flag: `delta=False` is an exact, value-preserving search.
- NNUE scores are side-to-move relative (unlike `eval.eval_board`, which is White-relative), so the search doesn't use `minimax._sign`.

## Review Focus

- **Eval colliding with mate scores:** a net with a large value output must never produce a score ≥ `minimax.MATE_THRESHOLD`. Clamp to ±`EVAL_CLAMP` = 10000 (Task 1, `test_eval_cp_clamped`).
- **Accumulator drift through castling / en passant / promotion inside the search:** search values must match a reference that fully recomputes the accumulator at every leaf (Task 2, `test_alpha_beta_equals_reference`, which includes positions with all three special moves).
- **Black to move:** a colour-mirrored position must score the same for its side to move (Task 1, `test_eval_cp_color_symmetric`).
- **Short time controls:** `go movetime 50` must return a legal move on time, even when depth 1 doesn't finish (Task 3, `test_respects_time_budget`).
- **Game-history repetition:** a position whose hash appears in `history` scores as a draw (Task 3, `test_repetition_is_drawn`).

---

### Task 1: Centipawn evaluation from the value head

**Files:**
- Modify: `nnue/network.py`
- Test: `test_nnue.py`

**Interfaces:**
- Consumes: `Net`, `Accumulator`, `make_random_net` (existing).
- Produces: `network.EVAL_CLAMP = 10000` and `Net.eval_cp(self, acc: Accumulator, stm: cc.Color) -> int`: the side-to-move-relative centipawn score, `round(400 * raw)` clamped to ±`EVAL_CLAMP`, where `raw` is the value head's pre-sigmoid output. It must not compute the policy head, because skipping it is the main speed win over `value_policy`.

- [ ] **Step 1: Write the failing tests** (append to `test_nnue.py`; the file's `__main__` runner already picks up `test_*`)

```python
def test_eval_cp_matches_value_head():
    net = network.make_random_net(0)
    for fen in ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 1"]:
        b = cc.Board.from_fen(fen)
        acc = network.Accumulator.from_board(net, b)
        v, _ = net.value_policy(acc, b.side_to_move())
        assert abs(net.eval_cp(acc, b.side_to_move()) - 400 * np.log(v / (1 - v))) <= 0.5 + 1e-3

def test_eval_cp_color_symmetric():
    import chess
    net = network.make_random_net(0)
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1"
    a = cc.Board.from_fen(fen)
    m = cc.Board.from_fen(chess.Board(fen).mirror().fen())
    ea = net.eval_cp(network.Accumulator.from_board(net, a), a.side_to_move())
    em = net.eval_cp(network.Accumulator.from_board(net, m), m.side_to_move())
    assert abs(ea - em) <= 1                       #same features, different float32 summation order

def test_eval_cp_clamped():
    net = network.make_random_net(0)
    net.v_b = 1e6                                  #absurd value output
    b = cc.Board()
    assert net.eval_cp(network.Accumulator.from_board(net, b), b.side_to_move()) == network.EVAL_CLAMP
```

- [ ] **Step 2: Run to verify they fail**

Run: `python test_nnue.py`
Expected: the three new tests FAIL with `AttributeError: 'Net' object has no attribute 'eval_cp'`; existing tests PASS.

- [ ] **Step 3: Implement `EVAL_CLAMP` and `Net.eval_cp` in `nnue/network.py`**

Share the concat/clip/L1 lines with `value_policy`: factor them into a private `_hidden(self, acc, stm) -> np.ndarray` (the clipped 512-vector `x`), which `value_policy` and `eval_cp` both call. Add a `#comment` explaining that ×400 inverts the `sigmoid(cp/400)` training target.

- [ ] **Step 4: Run to verify they pass**

Run: `python test_nnue.py`
Expected: all PASS (`test_numpy_matches_torch` may SKIP without torch).

- [ ] **Step 5: Commit**

```bash
git add nnue/network.py test_nnue.py
git commit -m "Add Net.eval_cp: centipawn value-head eval for alpha-beta"
```

---

### Task 2: Alpha-beta search over the NNUE eval

**Files:**
- Create: `nnue/alphabeta.py`
- Create: `test_alphabeta.py`

**Interfaces:**
- Consumes: `Net.eval_cp`, `network.EVAL_CLAMP` (Task 1); `Accumulator.from_board`, `Accumulator.play(net, board_before, move, board_after)`; from `minimax`: `MATE, MATE_THRESHOLD, INF, DELTA_MARGIN, _EXACT, _LOWER, _UPPER, _MAX_PLY, _Timeout, _is_capture, _mvv_lva, _victim_value, _evaluate_terminal, _tt_store_score, _tt_load_score`.
- Produces (module-global state as in `minimax.py`: `nodes`, `_tt`, `_killers`, `_history`):
  - `reset() -> None`: zeroes `nodes`, clears TT, killers and history.
  - `quiescence(board, acc, net, alpha, beta, ply=0, deadline=None, delta=True) -> int`
  - `negamax(board, acc, net, depth, alpha, beta, ply=0, deadline=None, delta=True, use_tt=True, seen=None) -> int`
  - `search_root(board, acc, net, depth, deadline=None, pv_move=None, seen=None) -> tuple[cc.Move, int]`

Each function is `minimax.py`'s function of the same name with three changes:
1. The stand-pat is `net.eval_cp(acc, board.side_to_move())` instead of `_sign(board) * eval.eval_board(board)`.
2. Every child gets `child_acc = acc.play(net, board, move, child)` after `child.play(move)`. Pass `child` so castling skips the extra copy.
3. Killer/history ordering (`_ordered_moves`, `_ordered_captures`, `_record_killer`, `_record_history`) is a local copy, because the minimax versions write to minimax's globals.

Delta pruning uses `DELTA_MARGIN` unchanged, which is valid because `eval_cp` is in centipawns.

- [ ] **Step 1: Write the failing tests** in `test_alphabeta.py`, following `test_minimax.py`'s layout and `__main__` runner. Use one module-level `NET = network.make_random_net(0)`. Write the references `_ref_quiescence(board, ply)` and `_plain_negamax(board, depth, ply)` the way test_minimax.py does, except that every stand-pat is `NET.eval_cp(Accumulator.from_board(NET, board), board.side_to_move())`: a full recompute, with no accumulator threaded through.

| Test | Asserts |
|---|---|
| `test_alpha_beta_equals_reference` | For the five positions in `test_minimax.test_alpha_beta_equals_minimax` plus `"r3k2r/8/8/3pP3/8/8/1p6/R3K2R w KQkq d6 0 1"` (castling both sides, ep, promotion), depth 1..cap (cap 2 at startpos and the special-move position, 3 elsewhere): `abs(negamax(b, Accumulator.from_board(NET,b), NET, d, -INF, INF, delta=False, use_tt=False) - _plain_negamax(b, d)) <= 1`. Allow 1 cp because incremental and full recompute round float32 differently. |
| `test_quiescence_equals_unpruned` | Same tolerance; `quiescence(..., delta=False)` vs `_ref_quiescence` on the sparse positions. |
| `test_transposition_table_preserves_value` | With `reset()` before each search, `use_tt=True` equals `use_tt=False` **exactly** (same threading, same float ops), depth 3 on the sparse endgame. |
| `test_delta_pruning_reduces_nodes` | `nodes` with `delta=True` < `nodes` with `delta=False` on the Italian position at depth 2. |
| `test_finds_mate_in_one` | On `test_minimax`'s position `"6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"`: `search_root` at depth 2 returns a move with `to_uci == "a1a8"`, and `negamax(..., 2, -INF, INF, use_tt=False) == MATE - 1`. |
| `test_scores_stay_below_mate` | With `NET2 = make_random_net(0); NET2.v_b = 1e6`, `negamax` depth 2 from startpos returns `abs(score) < MATE_THRESHOLD`. |

- [ ] **Step 2: Run to verify they fail**

Run: `python test_alphabeta.py`
Expected: FAIL at import with `ModuleNotFoundError: No module named 'nnue.alphabeta'`.

- [ ] **Step 3: Implement `nnue/alphabeta.py`** with the interface above. Its header comment says it is the "pure NNUE" engine and how it differs from `minimax.py` and `nnue/mcts.py`.

- [ ] **Step 4: Run to verify they pass, and stay fast**

Run: `python test_alphabeta.py`
Expected: `6/6 passed` within ~10 s. If it's slower, drop the startpos cap to 1 and note why in a comment.

- [ ] **Step 5: Run the neighbours to verify nothing moved**

Run: `python test_minimax.py && python test_nnue.py`
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add nnue/alphabeta.py test_alphabeta.py
git commit -m "Add alpha-beta search over the NNUE value head (incremental accumulator)"
```

---

### Task 3: `bestMove`, the SalmonPure entry point, UI and UCI wiring

**Files:**
- Modify: `nnue/alphabeta.py`, `test_alphabeta.py`
- Create: `SalmonPure.py`
- Modify: `test_uci.py`, `UI/engines.json`

**Interfaces:**
- Consumes: Task 2's `reset`, `search_root`; `SalmonNNUE._load_net()` (importing `SalmonNNUE` is safe because its UCI loop sits behind `__main__`). This keeps `_DEFAULT_NET` as the single place that names the default net.
- Produces: `alphabeta.bestMove(board, depth=64, time=minimax.default_movetime, history=None, net=None) -> str`. It follows the `common.run_uci_loop` contract: it returns a UCI string, `"0000"` with no legal moves, and raises `ValueError` if `net is None`, matching `mcts.bestMove`. Its body is `minimax.bestMove`'s iterative-deepening loop, with a root `Accumulator.from_board(net, board)` passed to `search_root`.

- [ ] **Step 1: Write the failing tests** (append to `test_alphabeta.py`)

| Test | Asserts |
|---|---|
| `test_returns_legal_move` | `bestMove(cc.Board(), depth=2, time=math.inf, net=NET)` is in the legal UCI set. |
| `test_no_legal_moves_returns_null` | Checkmated position `"7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"` → `"0000"`. |
| `test_does_not_mutate_board` | `board.hash()` and FEN are unchanged after `bestMove`. |
| `test_repetition_is_drawn` | Mirror `test_minimax.test_repetition_is_drawn`: `negamax` with `seen={board.hash()}` returns `0`. |
| `test_respects_time_budget` | `bestMove(cc.Board(), depth=64, time=0.05, net=NET)` returns a legal move in < 0.5 s wall time. |
| `test_requires_net` | `bestMove(cc.Board())` raises `ValueError`. |

In `test_uci.py`, add `("SalmonPure.py", "SalmonPure")` to `ENGINES`.

- [ ] **Step 2: Run to verify they fail**

Run: `python test_alphabeta.py && python test_uci.py`
Expected: the new alphabeta tests FAIL with `AttributeError: ... has no attribute 'bestMove'`; `test_uci_smoke` FAILS because `SalmonPure.py` doesn't exist.

- [ ] **Step 3: Implement `bestMove`** in `nnue/alphabeta.py`. Then create `SalmonPure.py`, modelled on `SalmonNNUE.py`'s `__main__`: `net = SalmonNNUE._load_net()`, then `common.run_uci_loop("SalmonPure" + VERSION, "Abhinav Brahmarouthu", functools.partial(alphabeta.bestMove, net=net))`, with `VERSION = "0.1"`. Pass `default_depth=64`: `go movetime` searches are capped by time, and `go depth N` overrides it.

- [ ] **Step 4: Add the UI entry** to `UI/engines.json`: `{"id": "salmon_pure", "label": "SalmonPure (alpha-beta NNUE)", "type": "builtin", "script": "SalmonPure.py"}`.

- [ ] **Step 5: Run to verify they pass**

Run: `python test_alphabeta.py && python test_uci.py`
Expected: all PASS.

- [ ] **Step 6: Verify in the UI.** Run `python UI/server.py`, open it, set White = SalmonPure and Black = SalmonNNUE, and play a few moves. Expected: both dropdowns list SalmonPure, and it moves legally with no server errors.

- [ ] **Step 7: Commit**

```bash
git add nnue/alphabeta.py test_alphabeta.py SalmonPure.py test_uci.py UI/engines.json
git commit -m "Add SalmonPure engine: alpha-beta + NNUE eval, playable in the UI"
```

---

### Task 4: Measure and document how it differs

The comparison is the point of the project, so this task produces numbers, not code beyond a few benchmark lines.

**Files:**
- Modify: `bench_speed.py`, `CLAUDE.md`

**Interfaces:**
- Consumes: `alphabeta.reset`, `alphabeta.negamax`, `alphabeta.bestMove`, `alphabeta.nodes`; `SalmonNNUE._load_net`.

- [ ] **Step 1: Extend `bench_speed.py`.** After the existing minimax sections, print the same two blocks (fixed depth 5 nps on `POSITIONS`, nodes in a 2 s budget from startpos) for `alphabeta` with the loaded default net. Label them `--- SalmonPure ---`.

- [ ] **Step 2: Run it**

Run: `python bench_speed.py`
Expected: both engines' blocks print. Record SalmonPure nps vs Salmon nps and depth reached in 2 s.

- [ ] **Step 3: Measure strength.** Keep the machine awake (see CLAUDE.md) and run each as a background job:

```
GAUNTLET_ENGINE=SalmonPure.py GAUNTLET_WORKERS=1 GAUNTLET_SALMON_TIME=1 GAUNTLET_GAMES=8 python gauntlet.py
H2H_A=SalmonPure.py H2H_B=Salmon.py python gauntlet.py h2h 10
H2H_A=SalmonPure.py H2H_B=SalmonNNUE.py python gauntlet.py h2h 10
```

Expected: `python gauntlet.py report` gives a performance Elo; h2h prints scores. Since `h2h_results.jsonl` is shared, note which lines belong to which pairing.

- [ ] **Step 4: Document.** In `CLAUDE.md`:
  - Overview: add SalmonPure as the third engine (one bullet: what it is, measured Elo, h2h scores).
  - Architecture: add `SalmonPure.py` and `nnue/alphabeta.py`.
  - Running and testing: add `python3 SalmonPure.py` and `python3 test_alphabeta.py`.
  - Roadmap: add a short "SalmonPure" subsection with the follow-ups below.

  Include the observed differences: nps, depth reached, and anything noticeable about style in the h2h games (e.g. tactical sharpness vs the MCTS engine's positional choices).

- [ ] **Step 5: Commit**

```bash
git add bench_speed.py CLAUDE.md
git commit -m "Benchmark and document SalmonPure vs Salmon and SalmonNNUE"
```

---

## Out of Scope (follow-ups for the roadmap)

- **Rust port** of the alpha-beta search, reusing `rust/src/net.rs`'s int8 inference and accumulator. This is the order-of-magnitude speed-up and makes the h2h vs Rust SalmonNNUE a fair fight.
- **Value-only net trained for alpha-beta**: drop the policy head and train on deeper labels or with a WDL-blended target.
- **Policy-only player** (top policy move, no search): about 10 lines, and it shows what the policy head "knows" by itself.
- **Policy-head move ordering** in alpha-beta. This would make it no longer pure, but it would show how much MCTS's advantage comes from the priors.
