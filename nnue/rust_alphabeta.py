#Adapter to SalmonNNUEPure's alpha-beta in the Rust extension, a port of
#nnue/alphabeta.py with the same bestMove contract. The engine object is the
#same RustEngine SalmonNNUE uses (nnue.rust_engine.make_engine).

import common
from nnue import rust_engine

#A wheel built before the port has no search_ab; treat it as not built.
AVAILABLE = rust_engine.AVAILABLE and hasattr(
    rust_engine.salmon_nnue_rs.RustEngine, "search_ab")

nodes = 0                       #positions visited by the last search (bench parity)


def bestMove(board, depth=64, time=common.default_movetime, history=None, engine=None,
             info=None):
    global nodes
    if engine is None:
        raise ValueError("rust_alphabeta.bestMove requires engine=")
    hist = [int(h) for h in history] if history else []
    move, _, nodes, _ = engine.search_ab(board.fen(), hist, max(0, depth), float(time),
                                         common.depth_report(info))
    return move
