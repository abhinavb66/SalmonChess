# Engine CI: tests, gauntlet and speed benchmark on every PR

Date: 2026-12-20
Status: awaiting owner approval

## Intent

SalmonChess has no CI. PRs to either engine (classical **Salmon**, NNUE+MCTS
**SalmonNNUE**) come from the owner and from agents. Strength and speed are
checked only when someone remembers to run `gauntlet.py` and the bench
scripts by hand. The goal: every PR that touches an engine shows, before it can
merge, (1) that nothing broke and (2) how strong and how fast the changed
engine is, so a change can't quietly make an engine weaker or slower.

## Goals

- **Tests block the merge.** Every `test_*.py` suite runs with the Rust
  extension built, so the Rust<->Python parity tests in `test_rust_engine.py`
  run instead of silently skipping.
- **A gauntlet report must exist before merge, but the numbers never block.**
  CI plays each changed engine against Stockfish at fixed `UCI_Elo` levels and
  posts the rating with error bars as a PR comment. The check is required and
  passes once the report is posted, whatever the rating. The owner decides
  whether a drop is acceptable.
- **Speed benchmark in the same report, report-only.**
- **About one hour of wall-clock time per PR** for the whole workflow.
- **Runs entirely on GitHub-hosted runners** (the repo is public, so Actions
  minutes are free and up to 20 jobs run concurrently).

## Non-goals

- Blocking a merge on Elo or speed thresholds (SPRT or similar).
- A head-to-head gauntlet (PR engine vs main engine). The owner chose
  Stockfish anchors.
- Testing the training pipeline (`nnue/training/`) or the web UI (`UI/`).
- Windows/macOS CI. Linux only.
- Self-hosted runners. That's the follow-up below.

## Anti-goals (a failure even if it technically works)

- A required check that sits **pending forever** on a PR that touches no
  engine (the classic path-filter + required-check trap).
- Parity tests that pass because the Rust extension wasn't built and they
  skipped.
- A gauntlet that loses games to a crashed worker and still reports a rating
  as if nothing happened.
- A rating biased low because parallel games starved SalmonNNUE's
  time-budgeted search of CPU.

## Constraints and facts

- All 7 suites run in about 15 s on the owner's machine. `test_rust_engine.py`
  prints `skipped` and passes when `salmon_nnue_rs` isn't importable.
- The Rust crate builds with `maturin build --release` (needs Python >= 3.11,
  per `rust/pyproject.toml`). Without it SalmonNNUE falls back to Python MCTS,
  which is about 30x slower and not the engine that ships.
- `gauntlet.py` already supports what CI needs through env vars:
  `GAUNTLET_ENGINE`, `GAUNTLET_ANCHORS`, `GAUNTLET_GAMES`, `GAUNTLET_WORKERS`,
  `GAUNTLET_SALMON_DEPTH` / `GAUNTLET_SALMON_TIME`, `GAUNTLET_SF_TIME`,
  `STOCKFISH_PATH` (defaults to `/usr/games/stockfish`, which is where
  `apt install stockfish` puts it). Results append to
  `gauntlet_results[_<stem>].jsonl`.
- `gauntlet.py` does **not** detect a dead worker today. If an engine crashes
  or plays an illegal move, python-chess raises in that worker process, its
  remaining games never happen, and `run()` still prints a report.
- Measurement protocol in `nets/README.md`: Salmon at fixed depth 6 (strength
  doesn't depend on CPU load), SalmonNNUE at 1 s/move (time-based, so it
  needs a core to itself). Stockfish at 0.3 s/move. CI departs from this for
  Salmon (see "Gauntlet protocol").
- GitHub-hosted public-repo Linux runners have 4 vCPUs. CPU models vary between
  runs, so absolute numbers from different runs aren't directly comparable.

## Approaches considered

1. **Everything on GitHub-hosted runners, gauntlet split across parallel
   jobs.** No dependency on the owner's PC, free, always available. Ratings are
   on CI hardware and won't match the README's numbers. **Chosen by the owner.**
2. **Split: tests on GitHub, gauntlet + bench on a self-hosted runner (the
   owner's PC).** Gets 16 cores and README-comparable numbers. The catches: a
   public repo + self-hosted runner can run fork-PR code on the PC, and the PC
   has to be on and awake. Deferred to the homelab follow-up.
3. **Everything self-hosted.** Simplest wiring, but even the 15-second tests
   wait on one machine being up.

## Design

### Workflow shape

One workflow, `.github/workflows/engine-ci.yml`, on `pull_request` (to `main`)
and `workflow_dispatch`. A `concurrency` group per PR cancels the previous run
when a new commit is pushed, so a stale hour of games doesn't block a fresh
one.

Jobs:

1. **`changes`.** Decides which engines the PR touches by diffing against the
   base:
   - Salmon: `Salmon.py`, `minimax.py`, `eval.py`, `common.py`
   - SalmonNNUE: `SalmonNNUE.py`, `nnue/**` (except `nnue/training/**`),
     `rust/**`, `nets/**`, `common.py`
   - Also both: `gauntlet.py`, `requirements.txt`, and the workflow file
     itself (so CI changes exercise CI).
2. **`tests`** (required). Always runs, on every PR, so it can never sit
   pending. Installs `requirements.txt` + maturin, builds and installs the Rust
   wheel (with a cargo cache), **asserts `import salmon_nnue_rs` works before
   running anything**, then runs each `test_*.py` and fails on any non-zero
   exit.
3. **`gauntlet`** (matrix, only for changed engines). Each matrix job checks
   out one ref (the PR head, or the base `main` commit, see below), builds
   the Rust wheel for SalmonNNUE, installs Stockfish via apt, plays its slice
   of games with `gauntlet.py`, and uploads the JSONL as an artifact.
4. **`bench`** (only for changed engines). One job, so PR and main are timed on
   the **same machine in the same run**. Runs `bench_speed.py` (Salmon) and/or
   `bench_mcts.py` (SalmonNNUE) for main and for the PR, a few times each,
   reporting the median.
5. **`report`** (required). Always runs (`if: always()`), needs `changes`,
   `gauntlet` and `bench`. If no engine changed, it passes at once with "no
   engine changes". Otherwise it merges the artifacts into one report, posts
   it as a single PR comment that later runs edit in place (found by a hidden
   marker), and writes the same text to the job summary. It **fails**, and so
   blocks the merge, only if a gauntlet or bench job failed or the games
   played fall short of the games planned (a crash, an illegal move, a
   timeout). A low rating never fails it.

### Gauntlet protocol

- **Main baseline in the same run (my call).** Each changed engine plays the
  gauntlet twice in parallel jobs: once at the PR head and once at the PR's
  base commit on `main`. The report shows PR Elo, main Elo, and the difference
  with its 95% CI. Why: CI hardware varies between runs, so a lone PR rating
  of "~2150 ± 30" has nothing to compare against. Main measured on the same
  run's hardware turns it into a clear "did it get worse". Compute is free,
  and the jobs run in parallel, so wall-clock time doesn't grow. The rating
  is still PR vs Stockfish, as chosen; main is just measured alongside it.
- **Time controls: both engines play at 1 s/move**
  (`GAUNTLET_SALMON_TIME=1.0`), Stockfish at 0.3 s/move. This is the owner's
  decision. Salmon's usual fixed depth 6 takes about 15 s per middlegame move
  on the owner's PC (measured), so each game would take 8–10 minutes and only
  about 50 games per ref would fit in the hour (±100+ Elo on the difference).
  At 1 s/move about 5× more games fit. The catch: Salmon's CI rating is no
  longer on the `nets/README.md` depth-6 scale. CI hardware already makes
  that comparison loose, and the main baseline is what the report is read
  against.
- **Anchors** bracket each engine's expected rating, so scores land roughly
  in the 25–75% range where the rating formula is most informative (a sweep
  of 0% or 100% is clamped and tells little). Starting points: Salmon around
  1800/2000/2200, SalmonNNUE around 2100/2300/2500. Builder may adjust after
  the first real run.
- **Sharding.** Split each (engine, ref) gauntlet into jobs by anchor (already
  supported by `GAUNTLET_ANCHORS`). The total stays under GitHub's 20
  concurrent jobs: 2 engines x 2 refs x 3 anchors = 12 jobs, plus `tests`,
  `bench`, `changes` and `report`.
- **Workers per job.** Both engines are time-based, so each gets at most one
  game per physical core. Builder measures the runner's cores (`lscpu`) and
  sets `GAUNTLET_WORKERS` so no game is starved.
- **Queueing is accepted (owner's decision).** The 20-concurrent-job limit is
  per account, so when several engine PRs are open at once, later ones queue
  behind earlier ones. Each still takes about an hour once it starts. Don't
  shrink a PR's job count to avoid this.
- **Games per job** are sized so the gauntlet finishes in about 50 minutes,
  leaving room for setup and the report. Builder sets `GAUNTLET_GAMES` from a
  measured per-game time, not a guess.

### Changes to `gauntlet.py`

- Exit non-zero when a worker dies or the games played are fewer than the
  games planned, so a crash shows as a failed job instead of a short report.
- Make the results file path overridable (or simply pass it through), so each
  matrix job's artifact is self-describing. Keep the existing defaults so local
  use is unchanged.
- Expose the rating math (`_perf` and the per-anchor CI) so the report step
  reuses it instead of copying it.

### Report contents (one PR comment, edited in place)

```
## Engine CI report — <short sha>

### Salmon (1 s/move)         PR        main      diff
Elo vs Stockfish           ~2010±35  ~2030±35  -20 (95% CI -70..+30)
per anchor: 1800 x/y · 2000 x/y · 2200 x/y
Speed (nps, median of 3)    41.2k     40.8k     +1%
Fixed-depth-5 node count    123456    123456    unchanged

### SalmonNNUE (Rust, 1 s/move)
...
Games: 384/384 played, 0 crashes. Runner: <cpu model>.
```

The fixed-depth node count is deterministic, so a different number means
search behavior changed. That's expected for a search change and a red flag for
a "pure refactor". For SalmonNNUE, the equivalent is the root best move and
visit count at a fixed sims cap, if the Rust search is deterministic at a fixed
cap (builder checks this; if not, omit the line).

### Making it required

Once the workflow has run once, `main` gets a branch-protection rule (or
ruleset) that requires the `tests` and `report` checks, **enforced on admins
too, with no bypass** (owner's decision). Agents push as the owner's account,
so an admin bypass would make the check advisory for everyone. An urgent fix
waits for the run, or the owner switches the rule off for that merge. Changing
repo settings still needs the owner's OK at that point. Fork PRs get a read-only token and can't
comment, so for those the report lives in the job summary only. That's
acceptable: today every PR comes from the owner's own branches.

### Docs

- `CLAUDE.md`: a short "CI" subsection under "Running and testing" describing
  the workflow, and a roadmap item for the homelab move (below).

## Follow-up (work item): move the gauntlet to the homelab

Once the owner's homelab exists, move `gauntlet` and `bench` to a self-hosted
runner there (more cores, stable hardware, numbers comparable across runs and
with `nets/README.md`). Before doing it: restrict self-hosted jobs to
same-repo PRs, never forks
(`github.event.pull_request.head.repo.full_name == github.repository`); keep
the machine awake during runs; keep the one-game-per-core rule for
SalmonNNUE; run the bench after the gauntlet, never at the same time. Recorded
in `CLAUDE.md`'s roadmap and in the agent-hub memory note
`memory/salmonchess-ci.md`.

## Left to the builder

- How `changes` detects paths (a few lines of `git diff --name-only` is
  enough; a third-party action is fine too).
- Exact anchors, games per job and workers, set from a first measured run.
- Python version (>= 3.11), caching (pip, cargo), artifact names.
- How the report script is structured. Keep it small and reuse `gauntlet.py`'s
  math.
