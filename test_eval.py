#Tests for the evaluation module (cozy-chess backend).
#Runnable with pytest, or directly: `python test_eval.py`

import copy
import random

import cozy_chess as cc

import eval


def test_eval_board_basics():
    assert eval.eval_board(cc.Board()) == 0  # start position is balanced
    #Color-mirrored positions should negate (also guards square indexing).
    a = cc.Board.from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    b = cc.Board.from_fen("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert eval.eval_board(a) == -eval.eval_board(b)
    #Up a queen is a large advantage.
    assert eval.eval_board(cc.Board.from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")) > 800


#Castled either way or wandering to either edge, the middlegame king is scored
#alike, so the table mirrors left to right.
def test_king_table_is_mirrored():
    for rank in range(8):
        row = eval.kTableW[8 * rank:8 * rank + 8]
        assert row == row[::-1], f"rank {rank + 1}: {row}"


def test_nonpawn_material():
    #Two knights, two bishops, two rooks, a queen per side.
    assert eval.nonpawn_material(cc.Board()) == 2 * (2 * 325 + 2 * 330 + 2 * 500 + 900)


def test_endgame_detection():
    assert eval.endGame(cc.Board()) is False
    assert eval.endGame(cc.Board.from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")) is True


#Guard: the score carried through update() must equal a full recompute after
#every legal move, with the special moves and the table switch all exercised.
def _check_every_move(board, seen_kinds):
    state = eval.state(board)
    assert eval.score(state) == eval.eval_board(board), board.fen()
    was_end = eval.endGame(board)
    for move in board.generate_moves():
        child = copy.copy(board)
        child.play(move)
        updated = eval.update(state, board, move)
        assert updated == eval.state(child), f"{board.fen()} {move}"
        assert eval.score(updated) == eval.eval_board(child), f"{board.fen()} {move}"
        piece, target = board.piece_on(move.from_square), board.piece_on(move.to_square)
        fs, ts = int(move.from_square), int(move.to_square)
        if target is not None and board.color_on(move.to_square) == board.side_to_move():
            seen_kinds.add(("castle", board.side_to_move(), ts > fs))
        if piece == cc.Piece.Pawn and target is None and fs % 8 != ts % 8:
            seen_kinds.add("en passant")
        if move.promotion is not None:
            seen_kinds.add("capture promotion" if target is not None else "promotion")
        if was_end != eval.endGame(child):
            seen_kinds.add("into endgame" if not was_end else "out of endgame")


def test_incremental_matches_recompute():
    seen_kinds = set()
    fens = [
        "r3k2r/8/8/3pP3/8/8/1p6/R3K2R w KQkq d6 0 1",   #castling, en passant
        "r3k2r/8/8/8/3Pp3/8/1p6/R3K2R b KQkq d3 0 1",
        "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1",          #promotion, with and without capture
        "4k3/8/8/8/8/8/1p6/R2QK2R b - - 0 1",           #promotion back out of the endgame
    ]
    for fen in fens:
        _check_every_move(cc.Board.from_fen(fen), seen_kinds)
    rng = random.Random(0)
    for _ in range(60):
        board = cc.Board()
        for _ in range(200):
            _check_every_move(board, seen_kinds)
            moves = board.generate_moves()
            if not moves or board.halfmove_clock >= 100:
                break
            board.play(rng.choice(moves))
    expected = {("castle", c, side) for c in (cc.Color.White, cc.Color.Black)
                for side in (True, False)}
    expected |= {"en passant", "promotion", "capture promotion",
                 "into endgame", "out of endgame"}
    assert seen_kinds >= expected, f"not exercised: {expected - seen_kinds}"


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
