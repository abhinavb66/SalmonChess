# Task 5 report
Implemented board.js (cm-chessboard wrapper), Play board in app.js (renderPlay, onHumanMove, single-flight runEngines), #board-play + status line, CSS, and the two startGame fixes.
Verified with Playwright against live server: illegal drop snaps back; picking e2 shows 1 frame + 2 dots; e4 then bot e7e5 highlighted (2 square markers); promotion dialog appears on e7-e8 from FEN, knight pick -> e7e8n, FEN 4N3/... Reload mid-game lands on #play. test_ui_server.py run before commit.
Not checked: settings-change board recreation, black orientation, engine_vs_engine loop in browser.
Note: board init needed FEN.start (position "start" throws).
