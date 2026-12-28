#Parity tests for the Rust port of Salmon's search and evaluation (rust/src/ab.rs
#and classic.rs) against minimax.py and eval.py. The evaluation is all integers,
#so score, best move and node count must match exactly. Skips cleanly when the
#extension is not built. Runnable with pytest, or `python test_rust_minimax.py`

import itertools
import math
import random
import time

import chess
import cozy_chess as cc

import Salmon
import eval
import minimax
import rust_minimax
from common import from_uci, to_uci
from test_minimax import (MISSED_MATE, ONE_VISIT, TWO_VISITS,
                          check_repetition_rule, played)

if rust_minimax.AVAILABLE:
    import salmon_nnue_rs as rs

INF = minimax.INF

#(fen, depth), kept shallow where the Python search is slow
POSITIONS = [
    (cc.Board().fen(), 5),
    ("r1bq1rk1/pp2bppp/2n2n2/2pp4/3P4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 10", 3),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3),
    ("r3k2r/8/8/3pP3/8/8/1p6/R3K2R w KQkq d6 0 1", 3),          #castling, ep, promotion
    ("r3k2r/8/8/8/3pP3/8/1P6/R3K2R b KQkq e3 0 1", 3),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5),
    ("8/5pk1/6p1/8/3P4/5KP1/5P2/8 w - - 0 1", 6),
    ("4k3/4q3/8/8/8/8/3PPP2/4K3 w - - 0 1", 4),                 #in check
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 4),                   #mate in one
    ("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 5),                     #ladder mate
    ("8/8/8/K7/8/6RR/2k5/8 b - - 0 1", 5),                      #getting mated
    ("8/8/8/4k3/8/8/4K2R/8 w - - 98 80", 4),                    #fifty-move boundary
    #a later move's null window comes back at exactly alpha + 1, the least that
    #must be searched again
    ("b2b4/1rp4r/2k4p/2Pn2pP/3P4/4q1RN/R1K3B1/1N3Q2 w - - 0 49", 2),
]


def _skip():
    print("  (salmon_nnue_rs not built - skipped)")


#Positions from random games with the hashes that led there; games that shuffle
#pieces back and forth give the history something to repeat.
def _random_positions(n, seed):
    rng = random.Random(seed)
    while n:
        board, history, last = cc.Board(), [], [None, None]
        for ply in range(rng.randrange(6, 120)):
            moves = list(board.generate_moves())
            if not moves:
                break
            back = [m for m in moves if last[ply % 2] is not None
                    and m.from_square == last[ply % 2].to_square
                    and m.to_square == last[ply % 2].from_square]
            move = back[0] if back and rng.random() < 0.5 else rng.choice(moves)
            last[ply % 2] = move
            history.append(board.hash())
            board.play(move)
        if board.status() == cc.GameStatus.Ongoing:
            n -= 1
            yield board, history


#Python bestMove, also returning the score of the last completed depth.
def _python(board, depth, history=None):
    scores = [None]
    real = minimax.search_root

    def spy(*args, **kw):
        move, score = real(*args, **kw)
        scores.append(score)
        return move, score

    minimax.search_root = spy
    try:
        move = minimax.bestMove(board, depth=depth, time=math.inf, history=history)
    finally:
        minimax.search_root = real
    return move, scores[-1], minimax.nodes


def _rust(board, depth, history=None):
    move, score, nodes, _ = rs.search_classic(board.fen(), history or [], depth, math.inf)
    return move, score, nodes


def _check_eval(board):
    fen = board.fen()
    want, got = eval.eval_board(cc.Board.from_fen(fen)), rs.classic_eval(fen, [])
    assert got == want, f"{fen}: rust {got} != python {want}"


#A legal position with `piece` on `square`: the kings (and a queen each for the
#middlegame tables) go on the first spare squares that make it legal.
def _placed(color, piece, square, queens):
    kinds = [chess.Piece(chess.KING, c) for c in chess.COLORS
             if not (piece == chess.KING and c == color)]
    kinds += [chess.Piece(chess.QUEEN, c) for c in chess.COLORS if queens]
    spare = [s for s in (0, 7, 56, 63, 27, 36, 2, 61, 16, 47) if s != square]
    for squares in itertools.permutations(spare, len(kinds)):
        board = chess.Board(None)
        board.set_piece_at(square, chess.Piece(piece, color))
        for sq, kind in zip(squares, kinds):
            board.set_piece_at(sq, kind)
        for board.turn in chess.COLORS:
            if board.is_valid():
                return board
    raise AssertionError(f"no legal placement for {piece} on {square}")


#Every piece on every square it can stand on, in both phases, so no table entry
#goes unread.
def test_eval_tables():
    if not rust_minimax.AVAILABLE:
        return _skip()
    for queens in (False, True):
        for color in chess.COLORS:
            for piece in chess.PIECE_TYPES:
                for square in range(8, 56) if piece == chess.PAWN else chess.SQUARES:
                    _check_eval(_placed(color, piece, square, queens))


#Four knights are exactly the 1300 cp endgame limit; a bishop for one is past it.
#The white king is centralised, so that the two sets of tables disagree.
def test_eval_phase_boundary():
    if not rust_minimax.AVAILABLE:
        return _skip()
    for fen in ("1n2k1n1/8/8/8/3K4/8/8/1N4N1 w - - 0 1",
                "1n2k1n1/8/8/8/3K4/8/8/1N3B2 w - - 0 1"):
        _check_eval(cc.Board.from_fen(fen))


#The incrementally updated state against a full evaluation, move by move
#through castling, en passant and promotions.
def test_incremental_eval():
    if not rust_minimax.AVAILABLE:
        return _skip()
    rng = random.Random(3)
    starts = [cc.Board().fen()] + [fen for fen, _ in POSITIONS[3:5]] * 10
    for start in starts * 3:
        board, moves = cc.Board.from_fen(start), []
        for _ in range(60):
            legal = list(board.generate_moves())
            if not legal:
                break
            move = rng.choice(legal)
            moves.append(to_uci(board, move))
            board.play(move)
            want, got = eval.eval_board(board), rs.classic_eval(start, moves)
            assert got == want, f"{start} {moves}: rust {got} != python {want}"


#The same pawns and king with the queens, rooks and some minor pieces gone:
#random games hardly ever trade down far enough to reach the endgame weights.
def _thinned(board, rng):
    thin = chess.Board(board.fen())
    for square, piece in thin.piece_map().items():
        if piece.piece_type in (chess.QUEEN, chess.ROOK) or (
                piece.piece_type in (chess.KNIGHT, chess.BISHOP) and rng.random() < 0.5):
            thin.remove_piece_at(square)
    thin.castling_rights, thin.ep_square = 0, None
    return cc.Board.from_fen(thin.fen()) if thin.is_valid() else None


#The positional terms depend on whole structures, which the placements above do
#not build.
def test_eval_on_random_positions():
    if not rust_minimax.AVAILABLE:
        return _skip()
    rng, endgames = random.Random(5), 0
    for board, _ in _random_positions(2000, seed=2):
        for position in (board, _thinned(board, rng)):
            if position is not None:
                _check_eval(position)
                endgames += eval.endGame(position)
    assert endgames > 500, f"only {endgames} endgame positions"


def test_search_parity():
    if not rust_minimax.AVAILABLE:
        return _skip()
    for fen, depth in POSITIONS:
        board = cc.Board.from_fen(fen)
        for d in range(1, depth + 1):
            py, got = _python(board, d), _rust(board, d)
            assert py == got, f"depth {d} {fen}: python {py} != rust {got}"


def test_game_position_parity():
    if not rust_minimax.AVAILABLE:
        return _skip()
    for board, history in _random_positions(60, seed=1):
        py, got = _python(board, 2, history), _rust(board, 2, history)
        assert py == got, f"{board.fen()}: python {py} != rust {got}"


def test_history_parity():
    if not rust_minimax.AVAILABLE:
        return _skip()
    for moves in (ONE_VISIT, TWO_VISITS):
        board, history = played(MISSED_MATE, moves)
        for hist in (history, history + [board.hash()], []):
            py, got = _python(board, 4, hist), _rust(board, 4, hist)
            assert py == got, f"after {moves}: python {py} != rust {got}"


def test_repetition_rule():
    if not rust_minimax.AVAILABLE:
        return _skip()
    check_repetition_rule(lambda board, history: rust_minimax.bestMove(
        board, depth=3, time=math.inf, history=history))


#Full-window values, without the table and without delta pruning.
def test_exact_value_parity():
    if not rust_minimax.AVAILABLE:
        return _skip()
    for fen, depth in POSITIONS[3:]:
        board, depth = cc.Board.from_fen(fen), min(depth, 3)
        for delta, use_tt in [(False, False), (False, True), (True, False)]:
            minimax.nodes = 0
            minimax._tt.clear()
            minimax._history.clear()
            for k in minimax._killers:
                k[0] = k[1] = None
            score = minimax.negamax(board, depth, -INF, INF, delta=delta, use_tt=use_tt)
            got = rs.classic_value(fen, [], depth, delta, use_tt)
            assert (score, minimax.nodes) == got, \
                f"{fen} delta={delta} tt={use_tt}: {(score, minimax.nodes)} != {got}"


#A full table forgets the same positions in both languages. The sizes are small
#enough to fill many times over.
def test_table_limit_parity():
    if not rust_minimax.AVAILABLE:
        return _skip()
    assert rs.TT_LIMIT == minimax.TT_LIMIT
    unlimited = minimax.TT_LIMIT
    try:
        for fen, depth in POSITIONS[3:]:
            board, depth = cc.Board.from_fen(fen), min(depth, 4)
            for size in (1, 7, 100):
                minimax.TT_LIMIT = size
                minimax.nodes = 0
                minimax._tt.clear()
                minimax._history.clear()
                for k in minimax._killers:
                    k[0] = k[1] = None
                py = minimax.negamax(board, depth, -INF, INF), minimax.nodes
                got = rs.classic_value(fen, [], depth, True, True, size)
                assert py == got, f"{fen} size {size}: python {py} != rust {got}"
    finally:
        minimax.TT_LIMIT = unlimited


def test_null_move_and_time_budget():
    if not rust_minimax.AVAILABLE:
        return _skip()
    mated = cc.Board.from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert rust_minimax.bestMove(mated, depth=3, time=math.inf) == "0000"
    board = cc.Board()
    legal = {to_uci(board, m) for m in board.generate_moves()}
    for budget in (0.0, 0.2):
        start = time.monotonic()
        assert rust_minimax.bestMove(board, depth=64, time=budget) in legal
        assert time.monotonic() - start < budget + 0.3


#Salmon picks Rust when built; SALMON_ENGINE=python forces Python.
def test_entry_point_backend():
    assert Salmon._search_fn({"SALMON_ENGINE": "python"}) is minimax.bestMove
    want = rust_minimax.bestMove if rust_minimax.AVAILABLE else minimax.bestMove
    assert Salmon._search_fn({}) is want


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
