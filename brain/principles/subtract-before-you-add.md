# Subtract before you add

- **A feature stays only if it wins its match.** If the result is unclear, leave it
  out: every extra term or rule also costs speed, and has to exist in both Python
  and Rust. DeepSalmon was built more loosely: a few of its search rules stayed on a small,
  unclear gain after 600 to 1200 games. See [[codebase/selective-search-rules]].
- **Record what you dropped**, with the number and the conditions, in
  [[codebase/tried-and-dropped]].
- **Finish migrations.** After a rename or a new API, move every caller and delete
  the old one. Two paths to the same thing drift apart.
- Remove dead weight first, then build.
