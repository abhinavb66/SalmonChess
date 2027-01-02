#Parity tests for DeepSalmon's Rust search (salmon_nnue_rs DeepEngine) against
#nnue/deep.py: same moves, scores and node counts. Skips cleanly when the
#extension is not built. Runnable with pytest, or directly:
#`python test_rust_deep.py`

import copy
import math
import os
import random
import tempfile

import chess
import cozy_chess as cc
import numpy as np

from common import from_uci, to_uci
from nnue import deep, rust_deep, valuenet
from test_rust_alphabeta import POSITIONS

TABLE_MB = 1
NET = valuenet.make_random_net()


def _skip():
    print("  (salmon_nnue_rs not built - skipped)")


#Both searches, each with its own memory, called with (fen, depth, history) and
#returning (move, score, nodes, depth reached)
def _pair(selective=True):
    ours = deep.Engine(TABLE_MB, selective)
    theirs = rust_deep.make_engine(NET, TABLE_MB, selective)

    def python(fen, depth, history=()):
        board = cc.Board.from_fen(fen)
        move, score, reached = deep.search(board, depth, math.inf, NET, ours, history)
        return deep.to_uci(board, move) if move else "0000", score, deep.nodes, reached

    def rust(fen, depth, history=()):
        return theirs.search(fen, [int(h) for h in history], depth, math.inf)

    return python, rust


#The network, carried along move by move: Python, Rust and portable Rust must
#agree exactly with one another and with a fresh start.
def test_same_evaluation():
    if not rust_deep.AVAILABLE:
        return _skip()
    engines = [rust_deep.make_engine(NET, TABLE_MB, portable=p) for p in (False, True)]
    rng, scores = random.Random(4), set()
    starts = [cc.Board().fen(), "r3k2r/1P4P1/8/3pP3/3Pp3/8/1p4p1/R3K2R w KQkq d6 0 1"]
    for game in range(20):
        fen, moves = starts[game % 2], []
        board = cc.Board.from_fen(fen)
        sums = NET.root(board)
        for _ in range(80):
            legal = list(board.generate_moves())
            if not legal:
                break
            move, after = rng.choice(legal), copy.copy(board)
            moves.append(to_uci(board, move))
            after.play(move)
            sums, board = NET.child(sums, board, move, after), after
            score = NET.eval(sums, board)
            scores.add(score)
            assert score == NET.eval(NET.root(board), board), f"{fen} {moves}"
            assert [e.eval_after(fen, moves) for e in engines] == [score] * 2, f"{fen} {moves}"
    assert min(scores) < -50 and max(scores) > 50


#Weights that could overflow the 16- and 32-bit arithmetic are refused
def test_refuses_unusable_weights():
    if not rust_deep.AVAILABLE:
        return _skip()
    for name, value in (("inputs", 961), ("bias", -961), ("second", 4097), ("last", -4097),
                        ("first_bias", 2 ** 26 + 1), ("second_bias", -2 ** 26 - 1), ("last_bias", 2 ** 26 + 1)):
        net = valuenet.make_random_net()
        getattr(net, name).flat[7] = value
        try:
            rust_deep.make_engine(net)
        except ValueError:
            continue
        raise AssertionError(f"accepted {name} of {value}")


#A file with other arrays, like the nets of DeepSalmon 0.2 and older, is refused by name
def test_refuses_another_shape():
    net, path = valuenet.make_random_net(), os.path.join(tempfile.mkdtemp(), "other.npz")
    weights = {name: getattr(net, name) for name, _, _ in valuenet.LAYOUT}
    old = {"inputs": np.zeros((768, 512), np.int16), "bias": np.zeros(512, np.int16),
           "outputs": np.zeros((8, 1024), np.int16), "output_bias": np.zeros(8, np.int32)}
    for arrays in (old, {**weights, "bias": net.bias[:-1]}):
        np.savez(path, **arrays)
        try:
            valuenet.ValueNet.load(path)
        except ValueError as error:
            assert path in str(error), error
            continue
        raise AssertionError(f"accepted {list(arrays)}")
    net.save(path)
    assert valuenet.ValueNet.load(path).to_bytes() == net.to_bytes()


#The largest weights allowed, on the fullest board, still give Python's score
def test_largest_weights():
    if not rust_deep.AVAILABLE:
        return _skip()
    net, board, scores = valuenet.make_random_net(), cc.Board(), []
    net.inputs[:], net.bias[:] = 960, 960
    for portable in (False, True):
        for first, second, last in ((127, 1, 1), (-128, 1, -1), (-128, -1, 1), (127, 1, -1)):
            net.first[:], net.first_bias[:] = first, 2 ** 26 * (1 if first > 0 else -1)
            net.second[:], net.second_bias[:] = second * 4096, second * 2 ** 26
            net.last[:], net.last_bias[:] = last * 4096, last * 2 ** 26
            engine = rust_deep.make_engine(net, portable=portable)
            scores.append(net.eval(net.root(board), board))
            assert engine.eval_after(board.fen(), []) == scores[-1]
    assert min(scores) < -9000 and max(scores) > 9000


def test_same_search():
    if not rust_deep.AVAILABLE:
        return _skip()
    #deep enough for every rule, where the Python search can afford it
    for (fen, _), depth in zip(POSITIONS, (5, 7, 6, 9, 8, 8, 6, 4, 9)):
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
