#Parity tests for DeepSalmon's Rust search (salmon_nnue_rs DeepEngine) against
#nnue/deep.py: same moves, scores and node counts. Skips cleanly when the
#extension is not built. Runnable with pytest, or directly:
#`python test_rust_deep.py`

import math
import random

import chess
import cozy_chess as cc

from common import from_uci
from nnue import deep, rust_deep, rust_engine
from test_rust_alphabeta import NET, POSITIONS

TABLE_MB = 1


def _skip():
    print("  (salmon_nnue_rs not built - skipped)")


#Both searches, each with its own memory, called with (fen, depth, history) and
#returning (move, score, nodes, depth reached)
def _pair(selective=True):
    evaluator, ours = deep.MixedEval(NET), deep.Engine(TABLE_MB, selective)
    base = rust_engine.make_engine(NET, quant=False, tree_reuse=False)
    theirs = rust_deep.salmon_nnue_rs.DeepEngine(base, TABLE_MB, selective)

    def python(fen, depth, history=()):
        board = cc.Board.from_fen(fen)
        move, score, reached = deep.search(board, depth, math.inf, evaluator, ours, history)
        return deep.to_uci(board, move) if move else "0000", score, deep.nodes, reached

    def rust(fen, depth, history=()):
        return theirs.search(fen, [int(h) for h in history], depth, math.inf)

    return python, rust


def test_same_search():
    if not rust_deep.AVAILABLE:
        return _skip()
    #deep enough for every rule, where the Python search can afford it
    for (fen, _), depth in zip(POSITIONS, (5, 4, 4, 7, 7, 9, 6, 4, 9)):
        python, rust = _pair()
        assert python(fen, depth) == rust(fen, depth), fen


def test_same_search_unpruned():
    if not rust_deep.AVAILABLE:
        return _skip()
    for fen, depth in POSITIONS:
        python, rust = _pair(selective=False)
        assert python(fen, min(depth, 3)) == rust(fen, min(depth, 3)), fen


#What one search learned must steer the next one alike, whatever the position
def test_same_memory():
    if not rust_deep.AVAILABLE:
        return _skip()
    python, rust = _pair()
    rng, history, board = random.Random(5), [], cc.Board()
    for _ in range(60):
        want = python(board.fen(), 3, history)
        assert rust(board.fen(), 3, history) == want, board.fen()
        legal = list(board.generate_moves())
        if not legal:
            break
        move = from_uci(board, want[0]) if rng.random() < 0.7 else rng.choice(legal)
        history.append(board.hash())
        board.play(move)


def test_same_static_exchange():
    if not rust_deep.AVAILABLE:
        return _skip()
    for fen, _ in POSITIONS:
        board, names = cc.Board.from_fen(fen), chess.Board(fen)
        for move in board.generate_moves():
            uci = deep.to_uci(board, move)
            assert chess.Move.from_uci(uci) in names.legal_moves
            for threshold in (-900, -300, -100, 0, 1, 100, 300):
                assert (deep.see_ge(board, move, threshold)
                        == rust_deep.salmon_nnue_rs.see_ge(fen, uci, threshold)), (fen, uci, threshold)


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
