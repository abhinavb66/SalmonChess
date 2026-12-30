#Adapter to DeepSalmon's search in the Rust extension, a port of nnue/deep.py
#with the same bestMove contract.

import sys

import common
from nnue import rust_engine

salmon_nnue_rs = common.rust_extension()
AVAILABLE = hasattr(salmon_nnue_rs, "DeepEngine")
if salmon_nnue_rs and not AVAILABLE:
    print("The Rust build is from before DeepSalmon, so it will play much weaker in Python. "
          "To update it: pip install ./rust", file=sys.stderr)

nodes = 0                       #positions visited by the last search (bench parity)


#The engine remembers what its searches learned until clear() is called. quant is
#as in rust_engine.make_engine.
def make_engine(net, quant=None, table_mb=64):
    return salmon_nnue_rs.DeepEngine(
        rust_engine.make_engine(net, quant=quant, tree_reuse=False), table_mb)


def bestMove(board, depth=64, time=common.default_movetime, history=None, engine=None,
             info=None):
    global nodes
    if engine is None:
        raise ValueError("rust_deep.bestMove requires engine=")
    hist = [int(h) for h in history] if history else []
    move, _, nodes, _ = engine.search(board.fen(), hist, max(0, depth), float(time),
                                      common.depth_report(info))
    return move
