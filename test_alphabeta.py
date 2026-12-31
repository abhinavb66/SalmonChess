#Tests for the alpha-beta search over the NNUE value head (nnue/alphabeta.py).
#Runnable with pytest, or directly: `python test_alphabeta.py`
#All tests use a fixed-seed random net -- no trained artifact required.

import copy
import math
import time

import chess
import cozy_chess as cc

import minimax
from common import from_uci, to_uci
from nnue import alphabeta, network
from nnue.network import Accumulator
from test_minimax import check_repetition_rule, material_net

NET = network.make_random_net(0)
INF = minimax.INF


#Full-recompute static eval (no incremental accumulator), the reference stand-pat.
def _static(board):
    return NET.eval_cp(Accumulator.from_board(NET, board), board.side_to_move())


#Reference: quiescence with no alpha-beta pruning, mirroring alphabeta.quiescence.
def _ref_quiescence(board, ply=0):
    term = minimax._evaluate_terminal(board, ply)
    if term is not None:
        return term
    if len(board.checkers()) > 0:
        best = -INF
        for m in board.generate_moves():
            c = copy.copy(board)
            c.play(m)
            best = max(best, -_ref_quiescence(c, ply + 1))
        return best
    best = _static(board)
    for m in board.generate_moves():
        if minimax._is_capture(board, m) or m.promotion is not None:
            c = copy.copy(board)
            c.play(m)
            best = max(best, -_ref_quiescence(c, ply + 1))
    return best


#Reference: plain negamax whose every stand-pat is a full accumulator recompute.
def _plain_negamax(board, depth, ply=0):
    term = minimax._evaluate_terminal(board, ply)
    if term is not None:
        return term
    if depth == 0:
        return _ref_quiescence(board, ply)
    best = -INF
    for m in board.generate_moves():
        c = copy.copy(board)
        c.play(m)
        best = max(best, -_plain_negamax(c, depth - 1, ply + 1))
    return best


#Run fn with the policy-ordering flag set, restoring the default afterwards.
def _with_policy(fn):
    prev = alphabeta.POLICY_ORDERING
    alphabeta.POLICY_ORDERING = True
    try:
        return fn()
    finally:
        alphabeta.POLICY_ORDERING = prev


def _ab(board, depth, **kw):
    return alphabeta.negamax(board, Accumulator.from_board(NET, board), NET, depth,
                             -INF, INF, **kw)


#Guard 1: alpha-beta + incremental accumulator must equal a full-recompute minimax
#(1 cp tolerance: incremental and full recompute round float32 differently).
#The queen-heavy Italian position is left out: even depth 1 takes minutes in the
#unpruned reference (it is still used by the delta-pruning node-count test).
def test_alpha_beta_equals_reference():
    cases = [
        (cc.Board(), 2),
        (cc.Board.from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"), 3),
        (cc.Board.from_fen("4k3/8/4p3/3Q4/8/8/8/4K3 w - - 0 1"), 3),
        (cc.Board.from_fen("3rk3/8/8/8/8/5P2/8/3RKN2 w - - 0 1"), 3),
    ]
    for board, cap in cases:
        for depth in range(1, cap + 1):
            ab = _ab(board, depth, delta=False, use_tt=False)
            ref = _plain_negamax(board, depth)
            assert abs(ab - ref) <= 1, f"depth {depth} {board.fen()}: alpha-beta {ab} != reference {ref}"
            #Policy ordering (used from depth 2 up) must not change the exact value.
            if depth >= alphabeta.POLICY_MIN_DEPTH:
                alphabeta.reset()
                on = _with_policy(lambda: _ab(board, depth, delta=False, use_tt=False))
                assert abs(on - ref) <= 1, f"policy, depth {depth} {board.fen()}: {on} != reference {ref}"


#Guard 1b: the same for castling, en passant and promotion. A mishandled move only
#changes the value if it is the best move, so each position is one where it is, by
#more than 10 cp with this net (asserted). Each is also searched with colors swapped.
def test_special_moves_equal_reference():
    cases = [
        ("8/8/8/8/8/8/r7/k3K2R w K - 0 1", "e1g1"),
        ("8/8/8/8/8/8/7r/R3K2k w Q - 0 1", "e1c1"),
        ("8/4k3/8/3pP3/2r5/8/8/5K2 w - d6 0 1", "e5d6"),
        ("7k/1P6/8/8/8/8/5p1K/8 w - - 0 1", "b7b8"),            #any piece; Black promotes too
    ]
    flip = str.maketrans("12345678", "87654321")
    cases += [(chess.Board(fen).mirror().fen(), move.translate(flip)) for fen, move in cases]
    for fen, special in cases:
        board = cc.Board.from_fen(fen)
        for depth in range(1, 4):
            best = other = -INF
            for m in board.generate_moves():
                c = copy.copy(board)
                c.play(m)
                value = -_plain_negamax(c, depth - 1, 1)
                best = max(best, value)
                if not to_uci(board, m).startswith(special):
                    other = max(other, value)
            assert best - other > 10, f"depth {depth} {fen}: {special} doesn't decide the value"
            ab = _ab(board, depth, delta=False, use_tt=False)
            assert abs(ab - best) <= 1, f"depth {depth} {fen}: alpha-beta {ab} != reference {best}"


#Guard 2: quiescence's own alpha-beta pruning must not change its value.
def test_quiescence_equals_unpruned():
    positions = [
        cc.Board.from_fen("4k3/8/4p3/3Q4/8/8/8/4K3 b - - 0 1"),         #recapture
        cc.Board.from_fen("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1"),          #promotion/capture
        cc.Board.from_fen("4k3/8/3n4/4P3/2B5/8/8/4K3 w - - 0 1"),       #minor-piece captures
    ]
    for board in positions:
        pruned = alphabeta.quiescence(board, Accumulator.from_board(NET, board), NET,
                                      -INF, INF, 0, delta=False)
        ref = _ref_quiescence(board, 0)
        assert abs(pruned - ref) <= 1, f"{board.fen()}: pruned {pruned} != unpruned {ref}"


#Guard 3: the transposition table must not change the (exact) search value.
def test_transposition_table_preserves_value():
    board = cc.Board.from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")
    alphabeta.reset()
    with_tt = _ab(board, 3, delta=False, use_tt=True)
    without = _ab(board, 3, delta=False, use_tt=False)
    assert with_tt == without, f"TT {with_tt} != {without}"


def test_delta_pruning_reduces_nodes():
    board = cc.Board.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1")
    alphabeta.reset()
    _ab(board, 2, delta=False, use_tt=False)
    nodes_exact = alphabeta.nodes
    alphabeta.reset()
    _ab(board, 2, delta=True, use_tt=False)
    nodes_delta = alphabeta.nodes
    assert nodes_delta < nodes_exact, f"delta pruning did not cut nodes ({nodes_delta} vs {nodes_exact})"


def test_finds_mate_in_one():
    board = cc.Board.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    alphabeta.reset()
    move, _ = alphabeta.search_root(board, Accumulator.from_board(NET, board), NET, 2)
    assert to_uci(board, move) == "a1a8"
    assert _ab(board, 2, use_tt=False) == minimax.MATE - 1


#A huge value output must be clamped so it can never read as a mate score, on either side.
def test_scores_stay_below_mate():
    for sign in (1, -1):
        net2 = network.make_random_net(0)
        net2.v_b = sign * 1e6
        board = cc.Board()
        alphabeta.reset()
        score = alphabeta.negamax(board, Accumulator.from_board(net2, board), net2, 2, -INF, INF)
        assert abs(score) < minimax.MATE_THRESHOLD, f"v_b={sign * 1e6:g}: {score}"


#The flag orders quiet moves by the policy head, and only when switched on.
def test_policy_orders_quiet_moves():
    net = network.make_random_net(0)
    board = cc.Board()
    target = from_uci(board, "h2h3")
    net.p_b[network.policy_index(board, target)] = 50.0
    acc = Accumulator.from_board(net, board)
    alphabeta.reset()
    order = lambda: alphabeta._ordered_moves(board, policy=alphabeta._policy(net, acc, board, 2))
    assert not alphabeta.POLICY_ORDERING
    assert order()[0] != target
    assert _with_policy(order)[0] == target


def test_returns_legal_move():
    board = cc.Board()
    mv = alphabeta.bestMove(board, depth=2, time=math.inf, net=NET)
    assert mv in {to_uci(board, m) for m in board.generate_moves()}, mv


def test_no_legal_moves_returns_null():
    assert alphabeta.bestMove(cc.Board.from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"),
                              depth=2, time=math.inf, net=NET) == "0000"


def test_does_not_mutate_board():
    board = cc.Board()
    h, fen = board.hash(), str(board)
    alphabeta.bestMove(board, depth=2, time=math.inf, net=NET)
    assert board.hash() == h and str(board) == fen


def test_repetition_is_drawn():
    board = cc.Board()
    alphabeta.reset()
    acc = Accumulator.from_board(NET, board)
    assert alphabeta.negamax(board, acc, NET, 2, -INF, INF, seen={board.hash()}) == 0


def test_respects_time_budget():
    board = cc.Board()
    t0 = time.monotonic()
    mv = alphabeta.bestMove(board, depth=64, time=0.05, net=NET)
    assert time.monotonic() - t0 < 0.5
    assert mv in {to_uci(board, m) for m in board.generate_moves()}, mv


def test_requires_net():
    try:
        alphabeta.bestMove(cc.Board())
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_bestmove_repetition_rule():
    net = material_net()
    check_repetition_rule(lambda board, history: alphabeta.bestMove(
        board, depth=2, time=math.inf, history=history, net=net))


def test_bestmove_uses_history():
    net = copy.copy(NET)
    net.eval_cp = lambda acc, stm: 5000  #side to move always "winning", so a repetition draw (0) is the best root move
    b = cc.Board()
    c = copy.copy(b)
    c.play(from_uci(b, "g1f3"))
    plain = alphabeta.bestMove(b, depth=1, time=math.inf, net=net)
    seeded = alphabeta.bestMove(b, depth=1, time=math.inf, history=[c.hash()] * 2, net=net)
    assert plain != "g1f3", plain
    assert seeded == "g1f3", seeded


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
