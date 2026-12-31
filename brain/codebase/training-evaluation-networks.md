# Training evaluation networks

How to train DeepSalmon's: `nnue/training/deep/README.md`. `CLAUDE.md` warns about
trusting the error on positions from games. What else its networks showed (#67):

- **Better positions beat a bigger network.** Fast matches, each against the one before:

  | Change | Elo |
  |---|---|
  | 24M positions from its own searches instead of 7.7M | +162 |
  | 43M instead of 24M | +39 |
  | Twice the sums a side (512) | +14, range includes zero |

- **Most samples should come from searches.** 60% beat 30% by 33 Elo.
- **Drop the old evaluation once the network is good.** Averaging with Salmon's gained 67
  Elo with SalmonNNUE's network and nothing (-4) with DeepSalmon's own. Test again after
  each better network, since the average costs speed.
- **Even to be averaged, train the network on its own.** One trained to correct Salmon's
  evaluation inside the average lost by 253 Elo to one trained normally. Both had seen
  only positions from games.
- **The positions aren't in the repository.** A 4-core machine makes about 4,000 from
  searches a second, so 43M take three hours.
