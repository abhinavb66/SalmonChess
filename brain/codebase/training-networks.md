# Training networks

What decided the strength of DeepSalmon's network (#67). `nnue/training/deep/README.md`
has the steps, and `CLAUDE.md` says why the error on positions from games misleads.

- **Train on positions from the engine's own searches.** Against the same opponent, a
  net trained on people's games alone lost by 132 Elo. With 60% of its samples from
  DeepSalmon's searches it won by 252. A 30% share was 33 Elo weaker than 60%.
- **Up to about 50M of those positions, more of them beat a bigger network.**

  | Change | Elo |
  |---|---|
  | 7.7M to 24M search positions | +162 |
  | 24M to 43M | +39 |
  | Hidden layer twice as wide (256 to 512 a side) | +14, unclear |
  | Separate inputs for 4 king areas | -36 |

- **With several hundred million, the bigger network wins.** Eight king areas, 1024 sums
  a side and two more layers were level or behind at first, then gained +25, +73 and +29
  over three longer runs. They need time to pay off: early on -16 at 15 ms a move, but
  +30 at 60 ms. Every match is in `docs/superpowers/plans/2026-12-31-deepsalmon-3400.md`.
- **Fresh positions, not more passes.** 1,200M samples more of the same 245M positions
  gained nothing: the error fell on those searches and rose on others.
- **Scores from a search need quiet positions.** Leaving in those whose best move is a
  capture or promotion cost about 90 Elo, because the search tries those moves itself.
- **Blending in the hand-written evaluation only helps a net that doesn't suit the
  search.** Averaging gained 67 Elo with SalmonNNUE's net. With DeepSalmon's own net, a
  1/8 share gave -4, unclear.
- **Even for blending, train the net on its own.** One trained to correct the
  hand-written evaluation inside the average lost by 253 Elo to one trained normally.
  Both had seen only people's games.
- **The positions aren't in the repository.** Four cores make about 4,000 a second from
  searches, so 43M take three hours.

**Untested, but the first thing to try for #25 and #28:** SalmonNNUE's training
positions come from Stockfish games and random moves, none from the searches that use
the net.
