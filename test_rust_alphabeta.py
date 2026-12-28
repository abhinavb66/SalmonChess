#Parity tests for the Rust port of SalmonNNUEPure's alpha-beta (salmon_nnue_rs
#search_ab) against nnue/alphabeta.py. Skips cleanly when the extension is not
#built. Runnable with pytest, or directly: `python test_rust_alphabeta.py`

import math
import time

import cozy_chess as cc
import numpy as np

import minimax
import SalmonNNUEPure
from common import to_uci, from_uci
from nnue import alphabeta, network, rust_alphabeta, rust_engine
from nnue.network import Accumulator
from test_minimax import (MISSED_MATE, ONE_VISIT, TWO_VISITS,
                          check_repetition_rule, material_net, played)

INF = alphabeta.INF

#The port has no policy ordering, so parity is against Python with it off.
alphabeta.POLICY_ORDERING = False


#A random net with weights on coarse binary grids, so that every float32 sum in
#the forward pass is exact. NumPy/BLAS and Rust add in different orders (and
#update accumulators differently), so only then must they agree bit for bit.
def dyadic_net(seed=0):
    net = network.make_random_net(seed)
    grid = lambda a, bits: np.round(a * 2 ** bits) / 2 ** bits
    return network.Net(grid(net.ft_w, 8), grid(net.ft_b, 8), grid(net.l1_w, 6),
                       grid(net.l1_b, 6), grid(net.v_w, 6), net.v_b, net.p_w, net.p_b)


NET = dyadic_net()

#(fen, depth), kept shallow where the Python search is slow
POSITIONS = [
    (cc.Board().fen(), 4),
    ("r1bq1rk1/pp2bppp/2n2n2/2pp4/3P4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 10", 2),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),
    ("r3k2r/8/8/3pP3/8/8/1p6/R3K2R w KQkq d6 0 1", 2),          #castling, ep, promotion
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5),
    ("8/5pk1/6p1/8/3P4/5KP1/5P2/8 w - - 0 1", 5),
    ("4k3/4q3/8/8/8/8/3PPP2/4K3 w - - 0 1", 3),                 #in check
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 4),                   #mate in one
    ("8/8/8/4k3/8/8/4K2R/8 w - - 98 80", 4),                    #fifty-move boundary
]


def _skip():
    print("  (salmon_nnue_rs not built - skipped)")


def _engine(net=NET, quant=False):
    return rust_engine.make_engine(net, quant=quant, tree_reuse=False)


#Python bestMove, also returning the score of the last completed depth.
def _python(board, depth, history=None, net=NET):
    scores = []
    real = alphabeta.search_root

    def spy(*args, **kw):
        move, score = real(*args, **kw)
        scores.append(score)
        return move, score

    alphabeta.search_root = spy
    try:
        move = alphabeta.bestMove(board, depth=depth, time=math.inf, history=history, net=net)
    finally:
        alphabeta.search_root = real
    return move, scores[-1], alphabeta.nodes


def _rust(engine, board, depth, history=None):
    move, score, nodes, _ = engine.search_ab(board.fen(), history or [], depth, math.inf)
    return move, score, nodes


#Incremental evals must match too: castling, en passant, promotion, capture.
def test_eval_parity():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine()
    for fen, _ in POSITIONS:
        board = cc.Board.from_fen(fen)
        acc = Accumulator.from_board(NET, board)
        for move in board.generate_moves():
            child = cc.Board.from_fen(fen)
            child.play(move)
            py = NET.eval_cp(acc.play(NET, board, move, child), child.side_to_move())
            rs = engine.ab_eval_after(fen, to_uci(board, move))
            assert py == rs, f"{fen} {to_uci(board, move)}: {py} vs {rs}"


def test_search_parity():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine()
    for fen, depth in POSITIONS:
        board = cc.Board.from_fen(fen)
        for d in range(1, depth + 1):
            py, rs = _python(board, d), _rust(engine, board, d)
            assert py == rs, f"depth {d} {fen}: python {py} != rust {rs}"


#Exact mode (delta=False), with and without the transposition table.
def test_exact_search_parity():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine()
    for fen, depth in POSITIONS:
        if fen.startswith(("r1bq", "r3k2r/p1pp")):
            continue            #exact quiescence explodes on these in Python
        board = cc.Board.from_fen(fen)
        depth = min(depth, 3)
        for delta, use_tt in [(False, False), (False, True), (True, False)]:
            alphabeta.reset()
            score = alphabeta.negamax(board, Accumulator.from_board(NET, board), NET, depth,
                                      -INF, INF, delta=delta, use_tt=use_tt)
            rs = engine.ab_value(fen, [], depth, delta, use_tt)
            assert (score, alphabeta.nodes) == rs, \
                f"{fen} delta={delta} tt={use_tt}: {(score, alphabeta.nodes)} != {rs}"


#A mate stored in the table counts from its own node, so reaching it by a longer
#path must not change its distance. Here that decides the score and node count.
def test_mate_distance_through_table():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    fen = "8/8/8/K7/8/6RR/2k5/8 b - - 0 1"
    board = cc.Board.from_fen(fen)
    alphabeta.reset()
    score = alphabeta.negamax(board, Accumulator.from_board(NET, board), NET, 4, -INF, INF)
    rs = _engine().ab_value(fen, [], 4, True, True)
    assert (score, alphabeta.nodes) == rs, f"{(score, alphabeta.nodes)} != {rs}"


#A full table forgets the same positions in both languages.
def test_table_limit_parity():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    fen = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
    board, engine, unlimited = cc.Board.from_fen(fen), _engine(), minimax.TT_LIMIT
    seen = set()
    try:
        for size in (7, 30, unlimited):
            minimax.TT_LIMIT = size
            alphabeta.reset()
            score = alphabeta.negamax(board, Accumulator.from_board(NET, board), NET, 4, -INF, INF)
            got = engine.ab_value(fen, [], 4, True, True, size)
            assert (score, alphabeta.nodes) == got, f"size {size}: {(score, alphabeta.nodes)} != {got}"
            seen.add(got[1])
    finally:
        minimax.TT_LIMIT = unlimited
    assert len(seen) == 3           #or the small tables never filled


def test_history_parity():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine(material_net())
    for moves in (ONE_VISIT, TWO_VISITS):
        board, history = played(MISSED_MATE, moves)
        for hist in (history, history + [board.hash()], []):
            py = _python(board, 3, hist, material_net())
            rs = _rust(engine, board, 3, hist)
            assert py == rs, f"after {moves}: python {py} != rust {rs}"


def test_repetition_rule():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine(material_net())
    check_repetition_rule(lambda board, history: rust_alphabeta.bestMove(
        board, depth=3, time=math.inf, history=history, engine=engine))


#With ordinary float32 weights the two sum in different orders, so a value may
#round to the neighbouring centipawn; node counts can then drift, so only the
#score is compared, within 1 cp.
def test_float_net_scores_close():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    net = network.make_random_net(0)
    engine = _engine(net)
    for fen, depth in POSITIONS:
        py = _python(cc.Board.from_fen(fen), depth, net=net)[1]
        rs = _rust(engine, cc.Board.from_fen(fen), depth)[1]
        assert abs(py - rs) <= 1, f"{fen}: python {py} vs rust {rs}"


#int8 is approximate but must not break mates, legality or the null move.
def test_quant_search_behavior():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine(quant=True)
    board = cc.Board.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert rust_alphabeta.bestMove(board, depth=3, time=math.inf, engine=engine) == "a1a8"
    board = cc.Board()
    mv = rust_alphabeta.bestMove(board, depth=3, time=math.inf, engine=engine)
    assert mv in {to_uci(board, m) for m in board.generate_moves()}, mv
    assert rust_alphabeta.nodes > 0
    mated = cc.Board.from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert rust_alphabeta.bestMove(mated, depth=3, time=math.inf, engine=engine) == "0000"


def test_time_budget():
    if not rust_alphabeta.AVAILABLE:
        return _skip()
    engine = _engine()
    board = cc.Board()
    legal = {to_uci(board, m) for m in board.generate_moves()}
    for budget in (0.0, 0.2):
        start = time.monotonic()
        mv = rust_alphabeta.bestMove(board, depth=64, time=budget, engine=engine)
        assert time.monotonic() - start < budget + 0.3
        assert mv in legal, mv


#SalmonNNUEPure picks Rust when built; SALMON_NNUE_PURE_ENGINE=python forces Python.
def test_entry_point_backend():
    net = network.make_random_net(0)
    assert SalmonNNUEPure._bestmove_fn(net, {"SALMON_NNUE_PURE_ENGINE": "python"}).func is alphabeta.bestMove
    want = rust_alphabeta.bestMove if rust_alphabeta.AVAILABLE else alphabeta.bestMove
    assert SalmonNNUEPure._bestmove_fn(net, {}).func is want


#With the policy-ordering experiment on, only the Python search can honour it.
def test_policy_switch_forces_python():
    alphabeta.POLICY_ORDERING = True
    try:
        fn = SalmonNNUEPure._bestmove_fn(network.make_random_net(0), {})
    finally:
        alphabeta.POLICY_ORDERING = False
    assert fn.func is alphabeta.bestMove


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
