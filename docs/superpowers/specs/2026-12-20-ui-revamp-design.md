# SalmonChess web UI revamp — design

Date: 2026-12-20
Status: approved; implemented

## Intent

The local web UI (`UI/`) works but feels like a settings form with a board
attached. The goal is a UI that is pleasant to *play* in, shows Salmon and
SalmonNNUE as two distinct opponents, and gives a view into the game for
engine-minded users — without changing the engines or how the UI drives them.

Today's problems, found by using it (screenshots in `docs/ui-revamp/current-*.png`):

- The bot does not move until you press New game: on first load the server
  has no engine processes, so the first human move gets
  "no engine configured for this side".
- Settings (mode, side, movetime, both engines, FEN, piece set) occupy the
  sidebar for the whole game; you pick a "White engine" even when you are White.
- Moves are listed in UCI (`e2e4`), not SAN, and can't be clicked to review.
- No Undo button, although the server has `/api/undo`.
- No last-move highlight, no "bot is thinking" signal, no game-over screen.
- The eval bar sits in the sidebar, far from the board.
- Unusable on a phone: fixed 560px board plus a fixed sidebar; it scrolls sideways.

## Goals

- Three screens in one page, switched by a top nav: **Lobby**, **Play**, **Lab**.
  They share one live game; switching never resets it.
- Fix every problem listed above.
- Works from 390px phone width to desktop.
- Visual direction as in the samples (`docs/ui-revamp/sample-*.png`):
  dark theme, salmon accent (`#f2846b`), card panels.

## Non-goals

- Hosting on GitHub Pages / running engines in the browser (considered and
  dropped earlier).
- Live engine thinking in the Lab (candidate moves, sims/s, best line). The
  engines print only `bestmove` today. This is a separate roadmap item
  ("Web UI" in `CLAUDE.md`); the Lab is designed so that data can slot in later.
- Clocks / time controls for the human, accounts, saving games, PGN export.
- A frontend framework or build step.

## Anti-goals

- Anything that changes engine behaviour or strength.
- A UI that needs Node.js, npm or a bundler to run.

## Approaches considered

1. **Keep Flask + plain JS + chessboard.js**, add the three screens. Smallest
   change; keeps PNG piece sets; last-move/legal dots hand-built; no arrows;
   still needs jQuery.
2. **Same, but replace chessboard.js with cm-chessboard** (MIT, no
   dependencies, SVG). Built-in markers (last move, legal-move dots, selected
   frame), arrows, promotion dialog, responsive sizing. Cost: rewrite the
   board code; piece sets must be SVG sprites.
3. **Rebuild the frontend in React/Svelte.** Most room to grow, but adds Node
   and a build step to a Python repo for three screens.

**Chosen: 2 (cm-chessboard)**, picked by the user after comparing rendered
samples of 1 and 2. 3 was rejected as too heavy.

## Design

### Stack (decided)

- Flask server stays (`UI/server.py`, `UI/uci_client.py`), same engine
  subprocess model, same `engines.json`.
- Frontend stays a single Jinja template + one plain-JS file + one CSS file,
  no build step. JS becomes an ES module (`<script type="module">`).
- Board: cm-chessboard **8.12.12** (verified on unpkg, with bundled
  `standard` and `staunty` piece sprites and the PromotionDialog extension),
  loaded from unpkg (pinned), as
  chessboard.js is today. Extensions: Markers, Arrows, PromotionDialog.
- jQuery is removed.

### Navigation

- Top bar: logo, nav pills (Lobby / Play / Lab), settings (gear) button.
- Screens are sections of one page, switched by URL hash (`#lobby`, `#play`,
  `#lab`), so back/forward and reload keep the tab. One cm-chessboard
  instance is shared by Play and Lab (moved between the two containers, or
  two instances kept in sync — builder's call).
- Landing: `#lobby` if no game has been started in this server session,
  else `#play`.

### Lobby

- One card per engine from `engines.json`: name, rating, one-line
  description, tags, a White / Random / Black segmented control, and a
  "Play <name>" button. Starting a game calls `/api/new_game`
  (`human_vs_engine`, chosen colour, that engine on the other side) and
  switches to `#play`.
- A "Watch them fight" card starts `engine_vs_engine` with Salmon as White and
  SalmonNNUE as Black, and switches to `#play`.
- A "Play a friend" card starts `human_vs_human` (two people, one board) and
  switches to `#play`. Kept at the user's request: it is a mode today.
- Footer line shows current settings (bot move time, piece set) with a link
  to settings.
- Card copy comes from new optional `engines.json` fields: `elo`, `blurb`,
  `tags`, `icon`. Missing fields degrade gracefully (external engines show
  just the label).

### Play

- Layout (desktop): vertical eval bar | board column | side panel.
  Board column: opponent card above the board, your card below.
  Phone (<860px): single column, board full width, side panel below,
  eval bar hidden (the Lab shows eval).
- Player cards: icon, name, rating; "thinking…" on the side whose engine
  request is in flight; captured pieces / material difference.
  In engine_vs_engine both cards are bots. In human_vs_human both are people
  ("White" / "Black"), no "thinking…", and the board does not auto-flip
  between moves (*my call*: Flip is one click away).
- Board: last move highlighted, legal-move dots when a piece is picked up,
  frame on the selected piece, promotion dialog (underpromotion allowed;
  today's auto-queen remains the server fallback). Input only on the human's
  turn. Legality is checked client-side from the `legal_moves` the state
  payload already carries (drops the `/api/legal` round-trip; the endpoint
  can stay).
- Side panel:
  - Status line: whose move / last move in words
    ("SalmonNNUE took your bishop on c4") / game result.
  - Move list in SAN, two columns, current ply highlighted; click a move to
    view that position (read-only; board input disabled until you return to
    the live position). Nav buttons: first / prev / next / last; keyboard
    arrows do the same.
  - Actions: Undo, Flip, Resign. In engine_vs_engine: no Undo, and Resign
    becomes Stop match. In human_vs_human: Undo takes back one ply (the
    server already does this) and Resign resigns the side to move.
  - New game: returns to the Lobby.
- Game over: status card shows the result and reason (checkmate, stalemate,
  resignation, …) with "Rematch" (same setup, colours swapped) and
  "Back to lobby".

### Lab

Uses only data that exists today.

- Board (with the same last-move markers) plus an arrow for the last move.
- Tiles: evaluation (classical `eval_board`, White-relative, in pawns),
  how long the bot's last move took, material balance.
- Eval graph over the game (inline SVG, no chart library), White's view,
  biggest swing marked; click a point to jump to that ply.
- "Biggest swings": top 3 plies by eval change, with move and before → after.
  No "??" marks and no generated comments (*my call*): the classical eval is
  static, so after a hung piece the drop only shows on the *capturing* move
  (e.g. `Bc4` stays ~+0.1, `dxc4` shows -3.0). Marking by eval swing would
  blame the wrong move. The "??" and comments in the samples are not built.
- A line stating evals come from Salmon's hand-written evaluation and that
  live engine thinking is on the roadmap.

### Settings (gear)

A small dialog: bot move time (ms), piece set (cm-chessboard's bundled
`standard` and `staunty`), board colour theme (cm-chessboard's built-in
`default`, `green`, `blue`, `chess-club`), load position from FEN (starts a
game from it using the last Lobby choice). Stored in `localStorage`.

### Server changes

All in `UI/server.py`; engine code untouched.

- State payload adds, per ply: `san`, `fen_after`, `eval_cp_after`, and for
  engine moves `think_ms` (wall time of the `bestmove` call). Built from the
  existing `history`, recorded when moves are pushed.
- `/api/resign` (POST): in human_vs_engine, the human resigns; `result` is the
  engine's win and `result_reason` is "resignation". In human_vs_human the
  side to move resigns. In engine_vs_engine the
  button is labelled **Stop match** instead and records `result` `*` with
  reason "stopped" (*my call*: no side resigned, so no winner); Rematch is
  still offered. New game / undo clear it.
- Draws are claimed automatically at threefold repetition and the fifty-move
  rule, in all modes, when the current position is a threefold repetition or
  the fifty-move count is reached (not python-chess `claim_draw=True`, which
  ends the game one move early when a repetition is merely available); same
  intent as `gauntlet.py` (*my call*; today the server only stops at
  fivefold / 75 moves, so engine-vs-engine games can shuffle for a long time).
- `result_reason`: checkmate, stalemate, insufficient material, fifty-move,
  threefold repetition, resignation, stopped.
- `/api/engines` also returns the new optional `engines.json` fields.
- Undo keeps its current behaviour (two plies in human_vs_engine).

### Fixes to existing behaviour

- The first-load bug disappears because games start from the Lobby; Play
  on a server with no started game redirects to the Lobby.

### Testing

- New `test_ui_server.py` using Flask's test client in `human_vs_human` mode
  (no engine subprocesses): per-ply SAN/FEN/eval in the payload, undo trims
  them, resign sets result and reason, illegal moves still rejected,
  promotion with an explicit piece works.
- Frontend checked by hand in a browser at desktop and 390px widths, and
  one full game against each bot plus one engine_vs_engine game.

### Housekeeping

- `CLAUDE.md` web-UI description updated (no jQuery, cm-chessboard, tabs).
- The project memory note about adding PNG piece sets is replaced: piece sets
  are now cm-chessboard SVG sprites.

## Left to the builder

- Exact component markup and CSS beyond the samples.
- One shared board instance vs one per screen.
- How the move list scrolls on long games.
- Wording of status lines and bot blurbs (placeholders in the samples are
  not final).
