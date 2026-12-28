#UCI entry point for SalmonPolicy: play the policy head's top legal move, with
#no search at all, to show what the policy head knows by itself. Loads the same
#net as SalmonNNUE.

import functools

import cozy_chess as cc
import numpy as np

import common
import SalmonNNUE
from nnue.network import Accumulator, policy_index

VERSION = "0.1"


#Same call shape as minimax.bestMove so common.run_uci_loop can drive it; there
#is no search, so depth, time and history are ignored.
def bestMove(board, depth=0, time=None, history=None, net=None, info=None):
    #All promotions share one policy cell, so only the queen is a candidate.
    moves = [m for m in board.generate_moves()
             if m.promotion in (None, cc.Piece.Queen)]
    if not moves:
        return "0000"
    _, logits = net.value_policy(Accumulator.from_board(net, board),
                                 board.side_to_move())
    best = common.to_uci(board, max(moves, key=lambda m: logits[policy_index(board, m)]))
    if info is not None:
        try:
            _report(info, board, moves, logits, best)
        except Exception:
            pass                        #reporting must never cost the move
    return best


#The head's probability for each candidate is all the "thinking" there is
def _report(info, board, moves, logits, best):
    scores = np.array([logits[policy_index(board, m)] for m in moves], dtype=np.float64)
    odds = np.exp(scores - scores.max())
    percent = 100 * odds / odds.sum()
    order = sorted(range(len(moves)), key=lambda i: scores[i], reverse=True)[:5]
    info(nodes=1, pv=[best],
         shares=[(common.to_uci(board, moves[i]), float(percent[i]), None) for i in order])


if __name__ == "__main__":
    net = SalmonNNUE._load_net()
    common.run_uci_loop("SalmonPolicy" + VERSION, "Abhinav Brahmarouthu",
                        functools.partial(bestMove, net=net))
