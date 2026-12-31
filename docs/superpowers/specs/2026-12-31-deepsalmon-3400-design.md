# DeepSalmon to 3400: a race between approaches

**Status: approved 2026-12-31.** The owner asked for several approaches, a new branch
for each, and the first to reach 3400 convincingly wins.

## Why

DeepSalmon rates 3270 ± 45. The owner wants 3400 or more. DeepSalmon is the base
because a new engine would spend most of its effort getting back to 3270.

## What counts as winning

- **Same test as the 3270:** real engine script over UCI, 1 s a move on one core,
  Stockfish at 0.3 s, `openings.txt`, one game per core, no adjudication but the
  gauntlet's ply cap. Against the 3190 level only, the hardest there is: the lower
  levels say little about an engine this strong.
- **Convincing:** the lower end of the rating's 95% interval is 3400 or more, over 600
  games. With the draws seen so far that takes about 3425 measured.
- **One attempt per candidate.** The number of games is fixed beforehand. A candidate
  that misses must first beat itself in a match before it tries again, or repeated
  tries would pass by luck.
- **Cross-check, not a condition:** 100 games against Ethereal 12, an independent
  engine rated about 3259 on CCRL's one-core list, at equal time.

## Approaches

| Branch | Idea | For | Against |
|---|---|---|---|
| `claude/deepsalmon-data` | Same network and search, retrained on the positions the Stockfish team publishes, mixed with DeepSalmon's own | More positions gained +162 and +39 before; costs no speed | One layer of 512 may be full already |
| `claude/deepsalmon-bignet` | A richer network on the same positions: inputs by king position, more sums, more layers | Highest ceiling | Slower to train and to run; king inputs lost before, on far fewer positions |
| `claude/deepsalmon-search` | The v2 network, a faster engine and retuned search rules | Needs no training | Recent rules gained about 10 each |

Left out: a tree search like SalmonNNUE's (needs far larger networks than one CPU core
can run), and several cores (would not count towards a one-core 3400).

If no branch gets there alone, a fourth, `claude/deepsalmon-combined`, joins what the
others proved.

## Rules

- A change stays only if it wins its match, as for DeepSalmon so far. Development
  matches use random openings, never `openings.txt`. Failures are logged too.
- The other engines keep their moves, scores and node counts.
- During the race only the Rust search changes. The winner's Python version is brought
  level, and every test suite passes, before it is called done.

## Known costs and risks

- One 4-core machine does everything, so training and matches take turns.
- Gains in fast games shrink at 1 s a move.
- The published positions are under the Open Database License: credit them in
  `nets/README.md`.
- 3400 is not guaranteed. Whatever is measured gets reported.
