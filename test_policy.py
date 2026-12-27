#SalmonPolicy tests: the move played is legal and is the policy head's
#highest-logit legal move, with no search.
#Runnable with pytest, or directly: `python test_policy.py`

import random

import cozy_chess as cc
import numpy as np

import common
import SalmonPolicy
from nnue.network import Accumulator, make_random_net, policy_index

NET = make_random_net(seed=0)


#A net whose policy logits are `logits` for every position.
def _net_preferring(logits):
    net = make_random_net(seed=0)
    net.p_w[:] = 0.0
    net.p_b[:] = 0.0
    for idx, value in logits.items():
        net.p_b[idx] = value
    return net


def _legal(board):
    return {common.to_uci(board, m): m for m in board.generate_moves()}


def test_plays_highest_prior_legal_move_over_random_positions():
    rng = random.Random(0)
    for _ in range(10):
        board = cc.Board()
        for _ in range(60):
            legal = _legal(board)
            if not legal:
                break
            _, logits = NET.value_policy(Accumulator.from_board(NET, board),
                                         board.side_to_move())
            move = SalmonPolicy.bestMove(board, net=NET)
            assert move in legal, f"{move} illegal in {board}"
            assert (logits[policy_index(board, legal[move])]
                    == max(logits[policy_index(board, m)] for m in legal.values()))
            board.play(legal[rng.choice(sorted(legal))])


#All four promotions share one policy cell.
def test_promotes_to_queen():
    for fen, uci in (("8/P6k/8/8/8/8/7K/8 w - - 0 1", "a7a8q"),
                     ("8/7k/8/8/8/8/p6K/8 b - - 0 1", "a2a1q")):
        board = cc.Board.from_fen(fen)
        net = _net_preferring({policy_index(board, _legal(board)[uci]): 10.0})
        assert SalmonPolicy.bestMove(board, net=net) == uci


def test_castles_in_standard_uci():
    for fen, uci in (("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1g1"),
                     ("r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1", "e8c8")):
        board = cc.Board.from_fen(fen)
        net = _net_preferring({policy_index(board, _legal(board)[uci]): 10.0})
        assert SalmonPolicy.bestMove(board, net=net) == uci


def test_single_legal_move():
    board = cc.Board.from_fen("k7/8/8/8/8/8/1r6/K7 w - - 0 1")
    assert list(_legal(board)) == ["a1b2"]
    assert SalmonPolicy.bestMove(board, net=NET) == "a1b2"


def test_no_legal_moves():
    for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",      #mate
                "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):     #stalemate
        assert SalmonPolicy.bestMove(cc.Board.from_fen(fen), net=NET) == "0000"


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
