#Tests for the opening book (book.py): off unless SALMON_BOOK names a file.
#Runnable with pytest, or directly: `python test_book.py`

import os
import random
import struct
import subprocess
import sys
import tempfile

import chess
import chess.polyglot
import cozy_chess as cc

import book
import common

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED = os.path.join(HERE, "books", "salmon_book.bin")


#A one-position polyglot file: 16-byte records of key, move, weight, learn.
def _write_book(path, fen, uci):
    move = chess.Move.from_uci(uci)
    raw = move.to_square | (move.from_square << 6)
    with open(path, "wb") as f:
        f.write(struct.pack(">QHHI", chess.polyglot.zobrist_hash(chess.Board(fen)), raw, 1, 0))


def test_book_move_for_known_position():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "one.bin")
        _write_book(path, chess.STARTING_FEN, "d2d4")
        assert book.probe(cc.Board(), path) == "d2d4"
        #a position the book does not hold falls through to the search
        assert book.probe(cc.Board.from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"), path) is None


def test_no_path_or_bad_file_gives_no_move():
    assert book.probe(cc.Board(), None) is None
    assert book.probe(cc.Board(), "") is None
    assert book.probe(cc.Board(), "/nonexistent/book.bin") is None
    with tempfile.TemporaryDirectory() as d:
        assert book.probe(cc.Board(), d) is None
        path = os.path.join(d, "junk.bin")
        with open(path, "wb") as f:
            f.write(b"not a book")
        assert book.probe(cc.Board(), path) is None


#The entry point consults the book only when told to.
def test_salmon_plays_book_move_over_uci():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "one.bin")
        _write_book(path, chess.STARTING_FEN, "a2a3")    #a move no search would pick
        for env_book, expected in ((path, True), ("", False)):
            out = subprocess.run(
                [sys.executable, os.path.join(HERE, "Salmon.py")], text=True, capture_output=True,
                input="position startpos\ngo depth 2\nquit\n", timeout=30,
                env=dict(os.environ, SALMON_BOOK=env_book, SALMON_SYZYGY="/nonexistent")).stdout
            assert ("bestmove a2a3" in out) is expected, out


def test_bundled_book_moves_are_legal_and_small():
    assert os.path.getsize(BUNDLED) < 1_000_000
    rng = random.Random(0)
    for _ in range(20):
        board = cc.Board()
        plies = 0
        while True:
            move = book.probe(board, BUNDLED, rng)
            if move is None:
                break
            board.play(common.from_uci(board, move))     #raises if illegal
            plies += 1
        assert plies >= 6, f"book line ended after {plies} plies: {board.fen()}"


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
