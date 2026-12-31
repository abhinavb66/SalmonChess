# Tried and dropped

Ideas that were measured and left out. `CLAUDE.md` lists more under Roadmap, and
`docs/superpowers/plans/2026-12-30-deepsalmon.md` has every DeepSalmon match. From there,
only the ones that look most worth trying again are repeated here.

| Idea | Result | Conditions |
|---|---|---|
| Aspiration windows in Salmon | Under 0.5% fewer nodes on top of principal variation search (14-28% without it) | Fixed depths 4-6, no match played (#57) |
| Forgetting the oldest entries when the transposition table is full | Up to 77% more nodes than with no limit; forgetting the shallowest costs 5% at most | Six positions, same depth (#62) |
| Sharing one int8 input conversion between the value and policy heads | 0-2% more sims/s, mostly noise | SalmonNNUE (#53) |
| Knight mobility | Weight within noise once piece values were fitted with it | [[codebase/fitting-evaluation-weights]] (#64) |
| Searching a reduced move one ply deeper when it does well, in DeepSalmon | +16 Elo, but some searches took over 20 times as long | 1000 games at 12 ms; 2 of 30 random positions at depth 9 (#67) |
| Internal iterative reduction in DeepSalmon | -22 and -21 Elo | Two tries, with different networks, 12-15 ms (#67) |
| Tuning all 26 of DeepSalmon's search numbers together (SPSA) | +10 Elo at 15 ms, -10 at 60 ms | 9000 pairs of games at 10 ms (#67) |
| Separate network inputs by king position in DeepSalmon | -36 Elo | 4 sets, 400 games at 20 ms (#67) |

**A result holds only for its conditions.** Before retrying an idea, say what is different
this time.

- Mobility lost 128 Elo in the Python search (#57), then won its match in Rust with
  fitted weights (#64).
- Aspiration windows did nothing for Salmon, but gained 119 Elo in DeepSalmon. Only 24
  of that showed at a fixed depth (#67).

**Kept, but not proven.** DeepSalmon's capture shortcut and its correction by the last
two moves scored +15 and +10 alone, and +6 together with the current network. Every
range includes zero, so try removing these first (#67).
