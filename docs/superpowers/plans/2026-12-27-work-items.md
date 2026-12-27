# Work items #18-#41: order and grouping

Each group of issues has one lead agent working in its own git worktree. Groups
run side by side; items inside a chain run one after another.

## Sequential chains

| Chain | Why |
|---|---|
| #18 -> #19 -> #21 -> #20 -> #22 | All change `minimax.py`, `eval.py` or `Salmon.py`. #18, #19 and #21 must not change search results, so they land before #20, which does. |
| #18 -> #29 -> #27 -> #23 | #18 changes the terminal helper `nnue/alphabeta.py` uses. #29 decides whether policy ordering belongs in the Rust port. #27 and #23 share one Rust alpha-beta core. #23 also needs the whole Salmon chain. |
| #18 -> #39 -> #27 | #18 and #39 both change draw detection in `common.py`; the port needs the final rules. |
| #33 -> #34 -> #32 | Same UI files. #32 also needs #21, #24 and #29, since it adds `info` output to every search. |
| #37 -> #38 -> #36 | All may change `.github/workflows/engine-ci.yml`. |
| #34 -> #40 | The README needs screenshots of the finished UI. |
| #30 -> #31 | Same group; #31 is a proposal only until its measurement conditions are agreed. |

`CLAUDE.md` and `README.md` are edited only by the docs group, so other groups
report the documentation changes they need.

## Waves

1. #18, #24, #30 (then the #31 proposal), #33 -> #34, #37 -> #38 -> #36, and
   the parts of #41 that don't touch `nnue/alphabeta.py`.
2. After #18: #19 -> #21 -> #20 -> #22, #29, #39, the rest of #41. After #34: #40.
3. After wave 2: #32, #27 -> #23, then a final documentation pass.

## Not doable in this pass

- #25, #26, #28: need Stockfish labelling and training runs far beyond a
  4-core container. #26 changes the net's shape, so it belongs with #25's run.
- #35: needs the homelab.
