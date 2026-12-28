#Adapter to Salmon's search in the Rust extension, a port of minimax.py and
#eval.py with the same bestMove contract.

import common

try:
    import salmon_nnue_rs
except ImportError:
    salmon_nnue_rs = None

#A wheel built before the port, or before it could report, is treated as not built.
AVAILABLE = hasattr(salmon_nnue_rs, "REPORTS")

nodes = 0                       #positions visited by the last search (bench parity)


def bestMove(board, depth=64, time=common.default_movetime, history=None, info=None):
    global nodes
    hist = [int(h) for h in history] if history else []
    move, _, nodes, _ = salmon_nnue_rs.search_classic(board.fen(), hist, max(0, depth),
                                                      float(time), common.depth_report(info))
    return move
