# Adding an engine

What DeepSalmon needed besides its own files (#67). No test notices if you forget one.

- **CI:** `ci/matrix.py` (script, paths, and `_EXCLUDE`: files in `nnue/` count as
  SalmonNNUE's unless listed there), `ci/bench.py`, `ci/report.py`.
- **Web UI:** `UI/engines.json`, and one more avatar colour: `i % 5` in
  `UI/static/js/play.js` and `.bot4` in `UI/static/style.css`. Look at the Lobby in a
  browser.
- **Tests that list the engines:** `test_uci.py`, `test_info.py`, `test_ci_*.py`.
- **Docs:** `README.md`, `CLAUDE.md` (engine counts too), `nets/README.md` for a net.

If it shares Rust files with the others, show that they still play the same moves with
the same node counts as `main`. See [[codebase/measuring-strength]].
