# Adding search rules (pruning, reductions, extensions)

From about 35 matches while building DeepSalmon. Every result is in
`docs/superpowers/plans/2026-12-30-deepsalmon.md` (#67).

- **A rule that fails may only have bad margins.** Late move pruning and futility
  together lost 112 Elo with their first margins. With wider ones, late move pruning
  gained 121 and futility nothing.
- **Rules depend on each other, so retest.** Null move did nothing as the first rule
  (-1) and little once others were in (+8, unclear). Taking it out at the end cost 23 Elo.
  To check a rule kept on an unclear result, match the finished engine without it.
- **Two rules are still unproven:** the capture shortcut (probcut) and the correction by
  the last two moves. Together they gave +6 with the current net, unclear after 1200
  games. Try removing these first.
- **Winning the match isn't enough: check the size of the tree.** Searching promising
  moves one ply deeper won its match (+16), but the depth could then stop falling along
  a line. From 2 of 30 random positions a search took over 20 times as long as from any
  other. `test_tree_stays_small` in `test_deep.py` guards against this.
- **Tuning at one speed fits that speed.** All 26 search numbers, tuned over 9,000 pairs
  of games at 10 ms a move, gave +10 at 15 ms and -10 at 60 ms, both unclear. They were
  not kept.
- **Test many rules in one match, then play the winners as a group.** Give each side a
  random half of the rules in every game, so each game measures all of them. 5,000 games
  rated 27 rules to ±7 Elo each. But the gains don't add up: the best five summed to +49
  and together gave +10 (`docs/superpowers/plans/2026-12-31-deepsalmon-3400.md`).

How to run the matches: [[codebase/measuring-strength]].
