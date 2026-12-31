# Prove it works

Check the real thing, not a stand-in for it.

- **A test you have never seen fail proves little.** Break the code on purpose and
  watch. See [[codebase/parity-test-blind-spots]].
- **A skipped test is not a pass.** Many suites skip without Rust, torch, bash or
  jq. CI imports the Rust extension and torch first, so that those can't skip there.
- **Fewer nodes, more speed or a lower fitting error is not strength.** Only a match
  shows strength. See [[codebase/measuring-strength]].
- When a check fails, suspect the way you measured as well as the code.
