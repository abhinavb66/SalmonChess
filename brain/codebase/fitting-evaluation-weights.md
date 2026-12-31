# Fitting evaluation weights

`tools/fit_eval.py` fits Salmon's weights to its own games. What misled us (#64):

- **A good fit is not a stronger engine.** Pawn structure (doubled, isolated,
  backward, supported and side-by-side pawns) was fitted the same way as passed pawns
  and lost 19 Elo. Every fitted term still has to win a match.
- **A term fitted alone can take the blame for another's error.** Endgame knight
  mobility came out at -16 a square, so Salmon preferred knights in the corner. The
  real error was that knights were overvalued in endgames. Fit terms that overlap
  together, piece values included (`fit mobility,piece_counts`).
- **A weight that looks absurd is a finding.** Look for the wrong term nearby before
  accepting or clamping it.
- **Terms cost speed at every leaf.** Whatever depends only on piece and square belongs
  in the piece-square tables, where it is free.
