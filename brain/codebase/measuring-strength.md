# Measuring a strength change

`CLAUDE.md` covers how ratings shift with the opponents and how noisy one CI run is.
Also:

- **If a change shouldn't alter play, compare moves, not ratings.** CI has rated
  identical play 115 Elo lower, outside its own 95% range (#62), and 91 lower (#65).
  Playing both builds on 60 to 120 positions from real games settled it each time.
- **Pick the number of games for the gain you expect.** Rough 95% ranges from past
  head-to-head matches:

  | Games | Range |
  |---|---|
  | 100 | ±50 Elo |
  | 400 | ±28 Elo |
  | 800 | ±18 Elo |
  | 2000 | ±11 Elo |

  Passed pawns and mobility were worth about 15 to 20 Elo each, too little for 400 games to
  show. Those matches used 2000 Rust games at 25 ms a move (#64).
- **Measure Python as well as Rust.** The same two terms gained in Rust, but cost
  Python 41% of its speed and 73 Elo until lazy evaluation fixed it (#64).
- **Check that Rust is really playing.** Without the extension, or with a build from
  before the searches could report, the engines play the much weaker Python. Only the
  old build prints a warning, on stderr. Rebuild with `pip install ./rust`.
- **Swap colours and vary the openings.** The engines are mostly deterministic, so
  games from one position repeat and the range looks tighter than it is.
