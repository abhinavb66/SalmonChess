# Encode lessons in structure

A test, an assertion or a CI check beats a note: nobody has to remember it.

- **Before writing a note, ask whether a test can say it instead.** If so, write the
  test and skip the note.
- **Writing the same instruction a second time means it needs a mechanism.**
- Notes are for judgement: what to measure, what misled us, what was tried.

Examples here: CI fails if the Rust extension or torch doesn't import, `report` fails
on missing games, and `test_brain.py` fails if the brain's index is out of date.
