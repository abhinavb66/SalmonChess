#Tests for the minimax (negamax + alpha-beta) search (cozy-chess backend).
#Runnable with pytest, or directly: `python test_minimax.py`

import copy
import itertools
import math
import random

import chess
import cozy_chess as cc
import numpy as np

import common
import eval
import minimax
from nnue import network


#Reference: quiescence with no alpha-beta pruning, mirroring minimax.quiescence.
def _ref_quiescence(board, ply=0):
    term = minimax._evaluate_terminal(board, ply)
    if term is not None:
        return term
    if len(board.checkers()) > 0:
        best = -minimax.INF
        for m in board.generate_moves():
            c = copy.copy(board)
            c.play(m)
            best = max(best, -_ref_quiescence(c, ply + 1))
        return best
    best = minimax._sign(board) * eval.eval_board(board)
    for m in board.generate_moves():
        if minimax._is_capture(board, m) or m.promotion is not None:
            c = copy.copy(board)
            c.play(m)
            best = max(best, -_ref_quiescence(c, ply + 1))
    return best


#Reference: plain negamax with no negamax-level pruning; its leaf calls the real
#quiescence (exact mode), so a correctly-pruned negamax must match it.
def _plain_negamax(board, depth, ply=0):
    term = minimax._evaluate_terminal(board, ply)
    if term is not None:
        return term
    if depth == 0:
        return minimax.quiescence(board, -minimax.INF, minimax.INF, ply, delta=False)
    best = -minimax.INF
    for m in board.generate_moves():
        c = copy.copy(board)
        c.play(m)
        best = max(best, -_plain_negamax(c, depth - 1, ply + 1))
    return best


#Guard 1: negamax alpha-beta pruning must not change the search value.
def test_alpha_beta_equals_minimax():
    cases = [
        (cc.Board(), 3),                                                          # start
        (cc.Board.from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"), 3),     # sparse endgame
        (cc.Board.from_fen("4k3/8/4p3/3Q4/8/8/8/4K3 w - - 0 1"), 3),             # live recapture
        (cc.Board.from_fen("3rk3/8/8/8/8/5P2/8/3RKN2 w - - 0 1"), 3),            # crosses the endgame phase
        (cc.Board.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1"), 2),
    ]
    for board, max_depth in cases:
        for depth in range(1, max_depth + 1):
            ab = minimax.negamax(board, depth, -minimax.INF, minimax.INF, 0,
                                 delta=False, use_tt=False)
            ref = _plain_negamax(board, depth)
            assert ab == ref, f"depth {depth} {board.fen()}: alpha-beta {ab} != minimax {ref}"


#Guard: null-window searches and their re-searches must keep the exact value,
#with and without the table, over positions with many moves that improve alpha.
def test_principal_variation_search_is_exact():
    cases = [   #sparse enough that the un-pruned reference stays fast
        ("8/5pk1/6p1/8/3P4/1r3P2/5KPP/3R4 b - - 0 1", 3),
        ("4k3/pp3ppp/2n5/8/8/5N2/PPP3PP/4K3 w - - 0 1", 3),
        ("4k3/8/2n1b3/3p4/4P3/2N2B2/8/4K3 w - - 0 1", 3),
        ("r3k3/pp6/8/3n4/4P3/2N5/PP6/4K2R w K - 0 1", 3),
        ("4r1k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 0 1", 3),
    ]
    for fen, max_depth in cases:
        board = cc.Board.from_fen(fen)
        for depth in range(2, max_depth + 1):
            ref = _plain_negamax(board, depth)
            for use_tt in (False, True):
                minimax._tt.clear()
                ab = minimax.negamax(board, depth, -minimax.INF, minimax.INF, 0,
                                     delta=False, use_tt=use_tt)
                assert ab == ref, f"depth {depth} tt={use_tt} {fen}: {ab} != {ref}"


#Guard 2: quiescence's own alpha-beta pruning must not change its value.
def test_quiescence_equals_unpruned():
    positions = [
        cc.Board.from_fen("4k3/8/4p3/3Q4/8/8/8/4K3 b - - 0 1"),         # recapture
        cc.Board.from_fen("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1"),          # promotion/capture
        cc.Board.from_fen("4k3/8/3n4/4P3/2B5/8/8/4K3 w - - 0 1"),       # minor-piece captures
    ]
    for board in positions:
        pruned = minimax.quiescence(board, -minimax.INF, minimax.INF, 0, delta=False)
        ref = _ref_quiescence(board, 0)
        assert pruned == ref, f"{board.fen()}: pruned {pruned} != unpruned {ref}"


#Guard 3: the transposition table must not change the (exact) search value.
def test_transposition_table_preserves_value():
    positions = [
        cc.Board(),
        cc.Board.from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
        cc.Board.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1"),
    ]
    for board in positions:
        for depth in (1, 2, 3):
            minimax._tt.clear()
            with_tt = minimax.negamax(board, depth, -minimax.INF, minimax.INF, 0,
                                      delta=False, use_tt=True)
            without = minimax.negamax(board, depth, -minimax.INF, minimax.INF, 0,
                                      delta=False, use_tt=False)
            assert with_tt == without, f"depth {depth} {board.fen()}: TT {with_tt} != {without}"


#The table must stay bounded however long the search runs, without changing the
#exact value.
def test_transposition_table_is_bounded():
    board = cc.Board.from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")
    old = minimax.TT_LIMIT
    try:
        nodes = {}
        for size in (old, 100):
            minimax.TT_LIMIT = size
            minimax._tt.clear()
            minimax._history.clear()
            for k in minimax._killers:
                k[0] = k[1] = None
            minimax.nodes = 0
            value = minimax.negamax(board, 4, -minimax.INF, minimax.INF, 0, delta=False)
            nodes[size] = value, minimax.nodes, len(minimax._tt)
    finally:
        minimax.TT_LIMIT = old
        minimax._tt.clear()
    (value, full, stored), (small_value, small, small_stored) = nodes[old], nodes[100]
    assert stored > 200, "the position no longer fills the small table"
    assert small_stored <= 100
    assert small_value == value
    assert small > full             #forgetting costs work, so the limit really applied


#Deep searches are the ones worth remembering.
def test_table_forgets_shallow_searches_first():
    old, minimax.TT_LIMIT = minimax.TT_LIMIT, 4
    try:
        table = minimax.Table()
        for key, depth in enumerate((3, 1, 2, 1)):
            table.store(key, (depth,))
        table.store(1, (2,))        #replacing never needs room
        assert [table.get(k) for k in range(4)] == [(3,), (2,), (2,), (1,)]
        table.store(4, (1,))        #dropping depth 1 leaves 3 of 4, still over half
        assert [table.get(k) for k in range(5)] == [(3,), None, None, None, (1,)]
        assert len(table) == 2
    finally:
        minimax.TT_LIMIT = old


def test_transposition_table_reduces_nodes():
    board = cc.Board.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1")
    minimax.nodes = 0
    minimax.negamax(board, 4, -minimax.INF, minimax.INF, 0, delta=True, use_tt=False)
    nodes_no_tt = minimax.nodes
    minimax._tt.clear()
    minimax.nodes = 0
    minimax.negamax(board, 4, -minimax.INF, minimax.INF, 0, delta=True, use_tt=True)
    nodes_tt = minimax.nodes
    assert nodes_tt < nodes_no_tt, f"TT did not cut nodes ({nodes_tt} vs {nodes_no_tt})"


def test_delta_pruning_reduces_nodes():
    board = cc.Board.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1")
    minimax.nodes = 0
    minimax.negamax(board, 3, -minimax.INF, minimax.INF, 0, delta=False, use_tt=False)
    nodes_exact = minimax.nodes
    minimax.nodes = 0
    minimax.negamax(board, 3, -minimax.INF, minimax.INF, 0, delta=True, use_tt=False)
    nodes_delta = minimax.nodes
    assert nodes_delta < nodes_exact, f"delta pruning did not cut nodes ({nodes_delta} vs {nodes_exact})"


def test_finds_mate_in_one():
    board = cc.Board.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert minimax.bestMove(board, depth=3, time=math.inf) == "a1a8"
    assert minimax.negamax(board, 2, -minimax.INF, minimax.INF, 0, use_tt=False) == minimax.MATE - 1


def test_mate_score_is_ply_adjusted():
    mate = cc.Board.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert mate.status() == cc.GameStatus.Won
    assert minimax._evaluate_terminal(mate, 1) == -(minimax.MATE - 1)
    assert minimax._evaluate_terminal(mate, 3) == -(minimax.MATE - 3)
    assert minimax._evaluate_terminal(mate, 1) < minimax._evaluate_terminal(mate, 3)


#Guard: the draw/mate rules at their edges, above all mate against fifty-move.
def test_terminal_result_edge_cases():
    cases = [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "loss"),             #mate
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 100 80", "loss"),          #mate beats fifty-move
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "draw"),             #stalemate
        ("4k3/8/8/8/8/8/8/R3K3 w - - 99 80", None),             #one short of fifty-move
        ("4k3/8/8/8/8/8/8/R3K3 w - - 100 80", "draw"),          #fifty-move
        ("4k3/8/8/8/8/8/8/R3K2r w - - 100 80", "draw"),         #in check with evasions, fifty-move
        ("4k3/8/8/8/8/8/8/R3K2r w - - 0 1", None),              #in check
        ("4k3/8/8/8/8/8/8/4KB2 w - - 0 1", "draw"),             #insufficient material
    ]
    for fen, expected in cases:
        assert common.terminal_result(cc.Board.from_fen(fen)) == expected, fen


#Every mix of up to three minor pieces (either colour, bishops on either square
#colour), plus four-bishop sets and a few with a pawn/rook/queen, placed at
#random in legal positions. Shared with the Rust parity test.
def sparse_material_positions(per_mix=6, seed=0):
    rng = random.Random(seed)
    light = [s for s in chess.SQUARES if chess.BB_SQUARES[s] & chess.BB_LIGHT_SQUARES]
    dark = [s for s in chess.SQUARES if s not in light]
    kinds = [(c, k) for c in chess.COLORS for k in ("N", "Bl", "Bd")]
    mixes = [m for n in range(4)
             for m in itertools.combinations_with_replacement(kinds, n)]
    bishops = [k for k in kinds if k[1] != "N"]
    mixes += list(itertools.combinations_with_replacement(bishops, 4))
    mixes += [((c, k),) + extra for c in chess.COLORS for k in "PRQ"
              for extra in ((), ((not c, "Bl"),), ((c, "N"),))]
    for mix in mixes:
        found = 0
        while found < per_mix:
            board = chess.Board(None)
            board.turn = rng.choice(chess.COLORS)
            pieces = [(chess.WHITE, "K"), (chess.BLACK, "K")] + list(mix)
            for color, kind in pieces:
                pool = {"Bl": light, "Bd": dark,
                        "P": range(8, 56)}.get(kind, chess.SQUARES)
                sq = rng.choice([s for s in pool if board.piece_at(s) is None])
                board.set_piece_at(sq, chess.Piece(
                    chess.PIECE_SYMBOLS.index(kind[0].lower()), color))
            if board.is_valid():
                found += 1
                yield board


def test_insufficient_material_matches_python_chess():
    for board in sparse_material_positions():
        got = common.insufficient_material(cc.Board.from_fen(board.fen()))
        assert got == board.is_insufficient_material(), board.fen()


#Repetition fixtures, shared with the other engines' tests. White is a bishop
#down, and ...Re1 is mate in P. The game went P Kh8 Ra1 Kg8, so a1a2 returns to
#P: once that is only P's second occurrence and Black is free to mate; after a
#further lap of the same moves it is a real threefold and saves White.
MISSED_MATE = "4r1k1/1b3ppp/8/8/8/8/R4PPP/6K1 b - - 0 1"
ONE_VISIT = ["g8h8", "a2a1", "h8g8"]
TWO_VISITS = ONE_VISIT + ["a1a2"] + ONE_VISIT


#(board, history) after playing moves, built as common.run_uci_loop builds them:
#history holds the positions before the current one.
def played(fen, moves):
    board, history = cc.Board.from_fen(fen), []
    for uci in moves:
        history.append(board.hash())
        board.play(common.from_uci(board, uci))
    return board, history


#A net whose value is just the material balance for the side to move, so the
#net engines know who is winning without using a trained artifact.
def material_net():
    ft_w = np.zeros((network.FEATURES, network.ACC_SIZE))
    for side in (0, 1):             #unit 0 sums own material, unit 1 the enemy's
        for piece, value in enumerate((1, 3, 3, 5, 9)):
            start = side * 384 + piece * 64
            ft_w[start:start + 64, side] = value / 50
    l1_w = np.zeros((2 * network.ACC_SIZE, network.L1_SIZE))
    l1_w[0, 0], l1_w[1, 0] = 1, -1
    l1_b = np.zeros(network.L1_SIZE)
    l1_b[0] = 0.5
    v_w = np.zeros(network.L1_SIZE)
    v_w[0] = 8
    return network.Net(
        ft_w, np.zeros(network.ACC_SIZE), l1_w, l1_b, v_w, -4,
        np.zeros((2 * network.ACC_SIZE, network.POLICY_SIZE)),
        np.zeros(network.POLICY_SIZE))


#The three cases every engine must get right; best(board, history) is its move.
def check_repetition_rule(best):
    board, history = played(MISSED_MATE, ONE_VISIT)
    move = best(board, history)
    assert move != "a1a2", "took a second occurrence for a draw and allows mate"
    #the root counts as visited anyway, so including it in history is harmless
    assert best(board, history + [board.hash()]) != "a1a2"

    board, history = played(MISSED_MATE, TWO_VISITS)
    move = best(board, history)
    assert move == "a1a2", f"losing side missed a real threefold: {move}"

    #A rook up: a move that would complete a threefold throws the win away
    board = cc.Board.from_fen("7k/8/8/8/8/8/R7/K7 w - - 0 1")
    natural = best(board, [])
    child = copy.copy(board)
    child.play(common.from_uci(board, natural))
    assert best(board, [child.hash()]) == natural, "one visit is not a draw"
    assert best(board, [child.hash()] * 2) != natural, "winning side drew"


def test_bestmove_repetition_rule():
    check_repetition_rule(lambda board, history: minimax.bestMove(
        board, depth=3, time=math.inf, history=history))


def test_quiescence_quiet_position_is_static():
    board = cc.Board()
    q = minimax.quiescence(board, -minimax.INF, minimax.INF, 0)
    assert q == minimax._sign(board) * eval.eval_board(board)


#Guard: when material alone is far outside the window the positional terms are not
#worth reading, and the result is still a bound on the right side. delta=False
#always reads them.
def test_quiescence_skips_terms_far_outside_the_window():
    ahead = cc.Board.from_fen("6k1/8/8/8/3Q4/8/8/K7 w - - 0 1")     #a queen up, nothing to capture
    behind = cc.Board.from_fen("6k1/8/8/8/3q4/8/8/7K w - - 0 1")
    exact = {board: minimax.quiescence(board, -minimax.INF, minimax.INF, delta=False)
             for board in (ahead, behind)}
    reads, real = [], eval.terms
    eval.terms = lambda board: reads.append(board) or real(board)
    try:
        high = minimax.quiescence(ahead, -50, 50)
        low = minimax.quiescence(behind, -50, 50)
        assert not reads
        assert 50 <= high <= exact[ahead] and exact[behind] <= low <= -50
        near = exact[ahead]
        assert minimax.quiescence(ahead, near - 50, near + 50) == near and reads
        reads.clear()
        assert minimax.quiescence(ahead, -50, 50, delta=False) == near and reads
    finally:
        eval.terms = real


def test_quiescence_resolves_recapture():
    #White just grabbed a pawn with the queen (Qd5); Black recaptures ...exd5.
    board = cc.Board.from_fen("4k3/8/4p3/3Q4/8/8/8/4K3 b - - 0 1")
    naive = minimax._sign(board) * eval.eval_board(board)
    q = minimax.quiescence(board, -minimax.INF, minimax.INF, 0)
    assert naive < 0, "static eval should show Black behind on material"
    assert q > naive, "quiescence should improve Black's score via the recapture"
    assert q > 0, "after winning the queen Black is winning"


def test_quiescence_detects_mate_at_leaf():
    mate = cc.Board.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert minimax.quiescence(mate, -minimax.INF, minimax.INF, 0) == -minimax.MATE


def test_wins_free_material():
    board = cc.Board.from_fen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    assert minimax.bestMove(board, depth=3, time=math.inf) == "d1d5"


def test_delta_pruning_keeps_tactics():
    assert minimax.bestMove(cc.Board.from_fen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"),
                            depth=3, time=math.inf) == "d1d5"
    assert minimax.bestMove(cc.Board.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"),
                            depth=3, time=math.inf) == "a1a8"


def test_returns_legal_move():
    board = cc.Board()
    move = minimax.bestMove(board, depth=3, time=math.inf)
    assert move in {minimax.to_uci(board, m) for m in board.generate_moves()}


def test_no_legal_moves_returns_null():
    mate = cc.Board.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert not list(mate.generate_moves())
    assert minimax.bestMove(mate) == "0000"


def test_does_not_mutate_board():
    board = cc.Board()
    before = board.fen()
    minimax.bestMove(board, depth=3, time=math.inf)
    assert board.fen() == before


def test_repetition_is_drawn():
    #White can shuffle a rook back and forth; a forced repetition scores 0.
    #Verify the path-repetition detector returns a draw when a position recurs.
    board = cc.Board.from_fen("7k/8/8/8/8/8/8/R6K w - - 0 1")
    h = board.hash()
    seen = {h}
    #Searching with the current position already "seen" must report a draw.
    assert minimax.negamax(board, 3, -minimax.INF, minimax.INF, 0, seen=seen) == 0


def test_respects_time_budget():
    import time as _t
    board = cc.Board()
    start = _t.monotonic()
    move = minimax.bestMove(board, depth=64, time=0.3)
    elapsed = _t.monotonic() - start
    assert elapsed < 2.0, f"search ran {elapsed:.2f}s, far over its 0.3s budget"
    assert move in {minimax.to_uci(board, m) for m in board.generate_moves()}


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
