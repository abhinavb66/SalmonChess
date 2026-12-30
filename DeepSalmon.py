#UCI entry point for DeepSalmon: a selective alpha-beta search over the average of
#the NNUE value head and Salmon's evaluation (see nnue/deep.py, and
#rust/src/deep.rs for the port preferred when built). Loads the same net as
#SalmonNNUE.

import functools
import os

import common
import SalmonNNUE
from nnue import deep, rust_deep

VERSION = "0.1"


#SALMON_DEEP_ENGINE=python forces the pure-Python search. Either way one engine
#object plays the whole game, and remembers what it learned from turn to turn.
def _bestmove_fn(net, env=os.environ):
    if rust_deep.AVAILABLE and env.get("SALMON_DEEP_ENGINE") != "python":
        return functools.partial(rust_deep.bestMove, engine=rust_deep.make_engine(net))
    return functools.partial(deep.bestMove, net=net, engine=deep.Engine())


if __name__ == "__main__":
    net = SalmonNNUE._load_net()
    common.run_uci_loop("DeepSalmon" + VERSION, "Abhinav Brahmarouthu",
                        _bestmove_fn(net), default_depth=64)
