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
- **Play on the clock, not at a fixed depth.** Aspiration windows gave DeepSalmon +24 at
  depth 7 but +119 at 15 ms a move, because they help most when time cuts a search
  short (#67).
- **Too fast is misleading too.** At 10 ms a move, null move showed nothing: searches
  were too shallow for it (#67).
- **A match stopped early overstates the gain.** By simulation, a true +40 is reported
  as about +50. Stopping early is fine for a yes or no, not for the size (#67).
- **Test a new match runner on two identical versions first.** The result should be about
  zero.
- **`gauntlet.py` underrates an engine that wins nearly every game,** because it counts a
  100% score as 99%. Use stronger opponents.
- **Measure Python as well as Rust.** Passed pawns and mobility gained in Rust, but cost
  Python 41% of its speed and 73 Elo until lazy evaluation fixed it (#64).
- **Check that Rust is really playing.** Without the extension, or with a build from
  before the searches could report, the engines play the much weaker Python. Only the
  old build prints a warning, on stderr. Rebuild with `pip install ./rust`.
- **Random openings can pick the wrong network.** One lost by 26 Elo from random moves
  but was level (+6) from sensible openings, because each net did best on positions like
  those it was trained on. `tools/match.py` plays random ones; `tools/match/`, for
  DeepSalmon only, plays sensible ones.
- **Swap colours and vary the openings.** The engines are mostly deterministic, so
  games from one position repeat and the range looks tighter than it is.
