#UCI entry point for SalmonNNUEPure: alpha-beta search over the NNUE value head
#(see nnue/alphabeta.py, and rust/src/ab.rs for the port preferred when built).
#Loads the same net as SalmonNNUE, so any play difference between the two comes
#from the search.

import functools
import os

import common
import SalmonNNUE
from nnue import alphabeta, rust_alphabeta, rust_engine

VERSION = "0.1"


#SALMON_NNUE_PURE_ENGINE=python forces the pure-Python search. So does the
#policy-ordering experiment, which the port does not have.
def _bestmove_fn(net, env=os.environ):
    if (rust_alphabeta.AVAILABLE and env.get("SALMON_NNUE_PURE_ENGINE") != "python"
            and not alphabeta.POLICY_ORDERING):
        return functools.partial(rust_alphabeta.bestMove,
                                 engine=rust_engine.make_engine(net, tree_reuse=False))
    return functools.partial(alphabeta.bestMove, net=net)


if __name__ == "__main__":
    net = SalmonNNUE._load_net()
    common.run_uci_loop("SalmonNNUEPure" + VERSION, "Abhinav Brahmarouthu",
                        _bestmove_fn(net), default_depth=64)
