#Adapter to Salmon's search in the Rust extension, a port of minimax.py and
#eval.py with the same bestMove contract.

import common

salmon_nnue_rs = common.rust_extension()
AVAILABLE = salmon_nnue_rs is not None

nodes = 0                       #positions visited by the last search (bench parity)


def bestMove(board, depth=64, time=common.default_movetime, history=None, info=None):
    global nodes
    hist = [int(h) for h in history] if history else []
    move, _, nodes, _ = salmon_nnue_rs.search_classic(board.fen(), hist, max(0, depth),
                                                      float(time), common.depth_report(info))
    return move
