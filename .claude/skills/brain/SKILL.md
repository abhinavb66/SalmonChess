---
name: brain
description: >-
  Read/write brain files (Obsidian vault at brain/). Use for any task that persists knowledge —
  reflection or direct edits. Triggers: brain/ modifications, "add to brain".
---

# Brain

Persistent memory across sessions. Obsidian vault at `brain/`.

Every session reads the brain's index. Low-quality or speculative content degrades everything downstream. Before adding anything, ask: "Does this genuinely improve how the system operates?" If the answer isn't a clear yes, don't write it.

## Before Writing

Read `brain/index.md` first, then the notes near your topic. Edit an existing note when possible. If `CLAUDE.md`, a test or a code comment already says it, don't repeat it.

## This Repository Is Public

Write about the project only: engines, measurements, tools, code. Never include anything about the owner (accounts, home, plans, finances, health), secrets, machine names, private repositories, or quotes from conversations. Facts that span projects or concern the owner belong in their private agent memory.

## Structure

```
brain/
├── index.md              <- links to every note; generated, never edit it
├── principles/           <- how we decide
└── codebase/             <- project-specific knowledge and gotchas
```

**Rules:**

- One topic per file. `brain/codebase/deploy-gotchas.md`, not a mega-file.
- The index shows only file names, so make them say what the note is about: `parity-test-blind-spots.md`, not `testing.md`.
- File names: lowercase, hyphenated.
- Plans and specs go in `docs/superpowers/`, not here.

## Wikilinks

Format: `[[section/file-name]]`, always from the vault root. `test_brain.py` fails on a link to a missing note.

## Writing Style

- Bullets over prose. No preamble.
- Plain markdown with `# Title`. No Obsidian frontmatter.
- Keep notes under ~50 lines. Split if longer.
- Give the evidence: the number, its conditions and the PR.

## After Writing

A hook rebuilds `brain/index.md`. Where hooks don't run, `python3 test_brain.py` fails if the index is out of date and prints the command to rebuild it. Commit the note with the work it came from.

## Durability Test

Ask: "Would I include this in a prompt for a *different* task?"

- **Yes** -> write to `brain/`. It's durable knowledge.
- **No, it's plan-specific** -> update the plan in `docs/superpowers/` instead.
- **No, it's a skill issue** -> update the skill file directly.
- **No, it needs follow-up work** -> add it to the Roadmap in `CLAUDE.md`.

## Maintenance

- Delete outdated or subsumed notes.
- Merge overlapping notes before adding new ones.
