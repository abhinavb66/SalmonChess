# Prove it works

Check the real thing, not a stand-in for it.

- **A test you have never seen fail proves little.** Break the code on purpose and
  watch. See [[codebase/parity-test-blind-spots]].
- **A skipped test is not a pass.** Many suites skip without Rust, torch, bash or
  jq. CI imports the Rust extension and torch first, so that those can't skip there.
- **Fewer nodes, more speed or a lower fitting error is not strength.** Only a match
  shows strength. See [[codebase/measuring-strength]].
- **A won match doesn't show that nothing broke.** A DeepSalmon rule gained 16 Elo while
  making a few searches explode. Compare the size of searches on random positions too.
  See [[codebase/tried-and-dropped]].
- **Run every suite before pushing,** not only those that look related. A new network
  format broke `test_info.py` and was pushed that way (#67). Four at a time, they take
  about a minute: `ls test_*.py | xargs -P 4 -n 1 python3`.
- When a check fails, suspect the way you measured as well as the code.
