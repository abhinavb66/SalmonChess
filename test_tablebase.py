#Tests for Syzygy probing at the root (tablebase.py). No tablebase files are
#committed: the logic runs against a stand-in, and the real-file checks run only
#when SALMON_SYZYGY holds the 3-piece tables.
#Runnable with pytest, or directly: `python test_tablebase.py`

import os
import tempfile

import chess
import cozy_chess as cc

import common
import tablebase

SYZYGY = os.environ.get("SALMON_SYZYGY", "")
HAVE_FILES = all(os.path.exists(os.path.join(SYZYGY, f"{t}.{e}"))
                 for t in ("KQvK", "KRvK", "KPvK") for e in ("rtbw", "rtbz"))


#Answers probes by the last move played, so ranking can be checked without files.
class _Fake:
    def __init__(self, table, default=(0, 0)):
        self.table, self.default = table, default

    def probe_wdl(self, board):
        return self.table.get(board.peek().uci(), self.default)[0]

    def probe_dtz(self, board):
        return self.table.get(board.peek().uci(), self.default)[1]


def test_ranking_prefers_mate_then_fastest_win_then_longest_loss():
    #probes are from the opponent's side after the move: (-2, ...) is our win
    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    win = _Fake({"a1a7": (-2, -4), "a1a2": (-2, -12)})
    assert tablebase.best_move(win, board) == "a1a7"
    mate = chess.Board("6k1/8/6K1/8/8/8/8/R7 w - - 0 1")
    assert tablebase.best_move(_Fake({"a1a7": (-2, -2)}), mate) == "a1a8"
    lost = chess.Board("4k3/8/8/8/8/8/8/R3K3 b - - 0 1")
    loss = _Fake({"e8d7": (2, 20)}, default=(2, 2))
    assert tablebase.best_move(loss, lost) == "e8d7"


def test_missing_files_fall_back_to_search():
    board = cc.Board.from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert tablebase.probe(board, None) is None
    assert tablebase.probe(board, "") is None
    assert tablebase.probe(board, "/nonexistent/syzygy") is None
    with tempfile.TemporaryDirectory() as d:
        assert tablebase.probe(board, d) is None
        with open(os.path.join(d, "KQvK.rtbw"), "wb") as f:
            f.write(b"junk")
        assert tablebase.probe(board, d) is None


def test_positions_outside_the_tables_are_not_probed():
    assert tablebase.probe(cc.Board(), SYZYGY or "/nonexistent") is None
    castling = cc.Board.from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1")
    assert tablebase.probe(castling, SYZYGY or "/nonexistent") is None


def test_real_tables_convert_wins_to_mate():
    if not HAVE_FILES:
        print("  (skipped: set SALMON_SYZYGY to a directory with the 3-piece tables)")
        return
    for fen in ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
                "8/8/8/4k3/8/8/4P3/4K3 b - - 0 1", "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1"):
        board = cc.Board.from_fen(fen)
        for _ in range(120):
            move = tablebase.probe(board, SYZYGY)
            if move is None:
                break
            board.play(common.from_uci(board, move))
        ref = chess.Board(board.fen())
        drawn = fen.startswith("8/8/8/4k3")     #the king in front of the pawn holds
        assert ref.is_checkmate() != drawn, f"{fen} ended at {board.fen()}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
