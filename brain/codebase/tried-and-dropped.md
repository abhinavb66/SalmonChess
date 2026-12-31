# Tried and dropped

Ideas that were measured and left out. `CLAUDE.md` lists more under Roadmap.

| Idea | Result | Conditions |
|---|---|---|
| Aspiration windows in Salmon | Under 0.5% fewer nodes on top of principal variation search (14-28% without it) | Fixed depths 4-6, no match played (#57) |
| Forgetting the oldest entries when the transposition table is full | Up to 77% more nodes than with no limit; forgetting the shallowest costs 5% at most | Six positions, same depth (#62) |
| Sharing one int8 input conversion between the value and policy heads | 0-2% more sims/s, mostly noise | SalmonNNUE (#53) |
| Knight mobility | Weight within noise once piece values were fitted with it | [[codebase/fitting-evaluation-weights]] (#64) |

**A result holds only for its conditions.** Mobility lost 128 Elo in the Python search
(#57), then won its match in Rust with fitted weights (#64). Before retrying an idea,
say what is different this time.
