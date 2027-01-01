#DeepSalmon search tests. With its pruning off and Salmon's evaluation alone, the
#search must score positions exactly as Salmon's un-pruned search does; with it on, it must still
#find mates, respect the draw rules and always return a legal move.
#Skips cleanly when the extension is not built. Runnable with pytest, or
#directly: `python test_deep.py`

import math
import random
import time

import chess
import cozy_chess as cc

from common import from_uci, rust_extension, to_uci
from nnue import rust_deep, valuenet
from test_minimax import check_repetition_rule
from test_rust_alphabeta import POSITIONS

rs = rust_extension()
MATE = 1_000_000
NET = valuenet.make_random_net()


def _skip():
    print("  (salmon_nnue_rs not built - skipped)")


def _engine(selective=True, net=NET):
    return rust_deep.make_engine(net, 4, selective)


#Without castling rights: ab.rs counts castling as a capture, so its quiescence
#tries it, and DeepSalmon's doesn't.
def _no_castling(fen):
    parts = fen.split()
    parts[2] = "-"
    return " ".join(parts)


def _random_fens(n, seed):
    rng = random.Random(seed)
    while n:
        board = chess.Board()
        for _ in range(rng.randrange(8, 140)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        fen = _no_castling(board.fen())
        if not chess.Board(fen).is_game_over() and board.halfmove_clock < 90:
            n -= 1
            yield fen


def test_unpruned_score_matches_plain_search():
    if not rs:
        return _skip()
    cases = [(_no_castling(fen), min(d, 3)) for fen, d in POSITIONS]
    cases += [(fen, 1) for fen in _random_fens(30, seed=1)]
    for fen, depth in cases:
        for d in range(1, depth + 1):
            want, _ = rs.classic_value(fen, [], d, False, False)
            got, _ = _engine(selective=False, net=None).value(fen, [], d)
            assert got == want, f"depth {d} {fen}: {got} != {want}"


VALUES = {chess.PAWN: 100, chess.KNIGHT: 325, chess.BISHOP: 330, chess.ROOK: 500,
          chess.QUEEN: 900, chess.KING: 20000}


#What the side to move nets by capturing on `square` with its cheapest piece, or
#not at all, if the other side answers the same way. Pins are ignored; a king
#can't capture a defended piece.
def _exchange(board, square):
    side = board.turn
    own = sorted(board.attackers(side, square), key=lambda s: VALUES[board.piece_type_at(s)])
    if not own:
        return 0
    piece, prize = board.piece_type_at(own[0]), VALUES[board.piece_type_at(square)]
    after = board.copy(stack=False)
    after.remove_piece_at(own[0])
    after.set_piece_at(square, chess.Piece(piece, side))
    after.turn = not side
    if piece == chess.KING and after.attackers(not side, square):
        return 0
    return max(0, prize - _exchange(after, square))


def _see(board, move):
    gain = 0
    if board.is_capture(move):
        gain = 100 if board.is_en_passant(move) else VALUES[board.piece_type_at(move.to_square)]
    if move.promotion:
        gain += VALUES[move.promotion] - 100
    after = board.copy(stack=False)
    piece = after.remove_piece_at(move.from_square)
    if board.is_en_passant(move):
        after.remove_piece_at(chess.square(chess.square_file(move.to_square),
                                           chess.square_rank(move.from_square)))
    after.set_piece_at(move.to_square, chess.Piece(move.promotion or piece.piece_type, board.turn))
    after.turn = not board.turn
    return gain - _exchange(after, move.to_square)


def test_static_exchange():
    if not rs:
        return _skip()
    for fen in [f for f, _ in POSITIONS] + list(_random_fens(150, seed=2)):
        board = chess.Board(fen)
        for move in board.legal_moves:
            if board.is_castling(move):
                continue
            want = _see(board, move)
            for threshold in (want - 1, want, want + 1, 0):
                got = rs.see_ge(fen, move.uci(), threshold)
                assert got == (want >= threshold), f"{fen} {move} is {want}, not >= {threshold}: {got}"


def test_finds_mates():
    if not rs:
        return _skip()
    for net in (NET, None):
        for fen, moves, depth in [
            ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 1, 3),
            ("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 2, 10),
            ("8/8/8/8/8/2k5/1q6/K7 w - - 0 1", None, 3),            #already mated
            ("r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1", 2, 10),
        ]:
            move, score, _, _ = _engine(net=net).search(fen, [], depth, math.inf)
            if moves is None:
                assert move == "0000"
            else:
                #a pruned search need not see the shortest mate first
                assert MATE - 20 < score <= MATE - (2 * moves - 1), f"{fen}: {score}"


def test_repetition_rule():
    if not rs:
        return _skip()
    check_repetition_rule(lambda board, history: _engine(net=None).search(
        board.fen(), [int(h) for h in history], 3, math.inf)[0])


#No legal move is "0000"; a drawn or nearly drawn root still gives a legal one.
def test_root_edge_cases():
    if not rs:
        return _skip()
    for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
        assert _engine().search(fen, [], 5, math.inf)[0] == "0000"
    for fen in ("8/8/8/4k3/8/8/4K2R/8 w - - 99 80", "8/8/8/4k3/8/8/4K1B1/8 w - - 0 1",
                "8/8/8/4k3/8/8/4K2R/8 w - - 98 80"):
        board = cc.Board.from_fen(fen)
        move, score, _, _ = _engine().search(fen, [], 5, math.inf)
        from_uci(board, move)
        if " 98 " not in fen:
            assert score == 0, f"{fen}: {score}"


#Hardly any time still gives a legal move, promptly.
def test_tiny_budgets():
    if not rs:
        return _skip()
    engine = _engine()
    for fen, _ in POSITIONS:
        for budget in (0.0, 0.001, 0.005):
            start = time.monotonic()
            move = engine.search(fen, [], 64, budget)[0]
            assert time.monotonic() - start < budget + 0.1
            from_uci(cc.Board.from_fen(fen), move)


#Pawn endings where the side to move would rather pass: a search that trusts a
#"free move" gets these wrong.
def test_zugzwang():
    if not rs:
        return _skip()
    fen = "8/8/p1p5/1p5p/1P5p/8/PPP2K1p/4R1rk w - - 0 1"
    move = _engine(net=None).search(fen, [], 20, math.inf)[0]
    assert move == "e1f1", move


#One engine object plays game after game: nothing from the last one may leak in
#as a repetition, and long histories are fine.
def test_reuse_across_games():
    if not rs:
        return _skip()
    engine = _engine(net=None)
    rng = random.Random(3)
    for _ in range(3):
        board, history = cc.Board(), []
        for _ in range(150):
            legal = list(board.generate_moves())
            if not legal:
                break
            if rng.random() < 0.3:
                uci = engine.search(board.fen(), [int(h) for h in history], 4, math.inf)[0]
                move = from_uci(board, uci)
            else:
                move = rng.choice(legal)
            history.append(board.hash())
            board.play(move)


#A mate remembered from the turn before is no reason to stop thinking: the engine must
#get closer to it every turn, not repeat positions that are won as well.
def test_mates_in_won_endings():
    if not rs:
        return _skip()
    for fen in ("5k2/8/R7/7K/8/8/8/8 w - - 0 1", "8/4k3/8/8/8/K4B2/5B2/8 w - - 0 1",
                "8/Q5Pp/1K6/8/8/2k5/8/8 w - - 0 1"):
        board, engines, hashes = chess.Board(fen), (_engine(net=None), _engine(net=None)), []
        while not board.is_game_over(claim_draw=True):
            lost = len(hashes) % 2
            uci = engines[lost].search(board.fen(), hashes, 12 if lost else 99, 0.05)[0]
            hashes.append(int(cc.Board.from_fen(board.fen()).hash()))
            board.push_uci(uci)
        assert board.is_checkmate(), f"{fen}: {board.outcome(claim_draw=True)}"


#The ply cap: endless checks and a huge depth must neither crash nor hang.
def test_deep_lines():
    if not rs:
        return _skip()
    for fen in ("7k/8/8/8/8/8/6q1/K7 b - - 0 1", "8/8/8/8/8/4k3/4p3/4K3 b - - 0 1",
                "k7/8/8/8/8/8/8/KQ6 w - - 0 1"):
        move = _engine().search(fen, [], 5000, 0.3)[0]
        from_uci(cc.Board.from_fen(fen), move)


#The tree must not explode, however erratic the evaluation: if a rule lets the depth
#stop falling along a line, a search can take a thousand times as long.
def test_tree_stays_small():
    if not rs:
        return _skip()
    net = valuenet.make_random_net()
    half = net.outputs.shape[1] // 2
    for noise in (slice(64, half), slice(half + 64, None)):     #all but the piece values
        net.outputs[:, noise] *= 4
    for fen in _random_fens(30, seed=2):
        nodes = _engine(net=net).search(fen, [], 7, 2.0)[2]
        assert nodes < 100_000, f"{nodes} nodes: {fen}"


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
