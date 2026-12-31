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
  On 4 cores, 1000 games at 12 ms a move take about 6 minutes.
- **A match that stops as soon as it is decided overstates the gain.** In simulation, a
  true +40 is reported as about +50 (#67).
- **Very fast games can mislead.** All of DeepSalmon's search numbers, tuned at 10 ms,
  gave +10 Elo at 15 ms and -10 at 60 ms. Null move gained nothing at 10 ms in a bare
  search, yet removing it from the finished engine costs 23. Repeat at a slower speed
  whatever depends on depth or on the clock (#67).
- **Rate an engine against levels near its own.** DeepSalmon scored 119 of 120 against
  CI's levels, which says 3272 ± 291. `gauntlet.py` also counts a 100% score as 99%, so
  it rates an engine far above a level too low (#67).
- **Check a new match runner with two identical builds first.** The score should be
  within its range of 50% (#67).
- **Measure Python as well as Rust.** The same two terms gained in Rust, but cost
  Python 41% of its speed and 73 Elo until lazy evaluation fixed it (#64).
- **Check that Rust is really playing.** Without the extension, or with a build from
  before the searches could report, the engines play the much weaker Python. Only the
  old build prints a warning, on stderr. Rebuild with `pip install ./rust`.
- **Swap colours and vary the openings.** The engines are mostly deterministic, so
  games from one position repeat and the range looks tighter than it is.
