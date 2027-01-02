#UCI entry point for DeepSalmon: a selective alpha-beta search over a small network
#of its own (see nnue/deep.py and nnue/valuenet.py, and rust/src/ for the port
#preferred when built).

import functools
import os
import sys

import common
from nnue import deep, rust_deep, valuenet

VERSION = "0.3"

#Trained nets are versioned artifacts in nets/ (see nets/README.md).
#SALMON_DEEP_NET plays another one.
_DEFAULT_NET = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "nets", "deep_salmon_v3.npz")


def _load_net():
    path = os.environ.get("SALMON_DEEP_NET") or _DEFAULT_NET
    if os.path.exists(path):
        return valuenet.ValueNet.load(path)
    sys.stdout.reconfigure(line_buffering=True)
    print(f"info string no net at {path}, using random weights")
    return valuenet.make_random_net(0)


#SALMON_DEEP_ENGINE=python forces the pure-Python search. Either way one engine
#object plays the whole game, and remembers what it learned from turn to turn.
def _bestmove_fn(net, env=os.environ):
    if rust_deep.AVAILABLE and env.get("SALMON_DEEP_ENGINE") != "python":
        return functools.partial(rust_deep.bestMove, engine=rust_deep.make_engine(net))
    return functools.partial(deep.bestMove, net=net, engine=deep.Engine())


if __name__ == "__main__":
    common.run_uci_loop("DeepSalmon" + VERSION, "Abhinav Brahmarouthu",
                        _bestmove_fn(_load_net()), default_depth=64)
