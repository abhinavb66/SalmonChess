#Adapter to DeepSalmon's search in the Rust extension, a port of nnue/deep.py
#with the same bestMove contract.

import sys

import common

salmon_nnue_rs = common.rust_extension()
AVAILABLE = hasattr(salmon_nnue_rs, "DeepEngine")
if salmon_nnue_rs and not AVAILABLE:
    print("The Rust build is from before DeepSalmon, so it will play much weaker in Python. "
          "To update it: pip install ./rust", file=sys.stderr)

nodes = 0                       #positions visited by the last search (bench parity)


#The engine remembers what its searches learned until clear() is called. Without a
#net (a valuenet.ValueNet) it plays Salmon's evaluation.
def make_engine(net, table_mb=64, selective=True, portable=False):
    weights = net and tuple(a.astype(a.dtype.newbyteorder("<")).tobytes()
                            for a in (net.inputs, net.bias, net.outputs, net.output_bias))
    return salmon_nnue_rs.DeepEngine(weights, table_mb, selective, portable)


def bestMove(board, depth=64, time=common.default_movetime, history=None, engine=None,
             info=None):
    global nodes
    if engine is None:
        raise ValueError("rust_deep.bestMove requires engine=")
    hist = [int(h) for h in history] if history else []
    move, _, nodes, _ = engine.search(board.fen(), hist, max(0, depth), float(time),
                                      common.depth_report(info))
    return move
