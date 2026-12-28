#UCI entry point for SalmonNNUEPure: alpha-beta search over the NNUE value head
#(see nnue/alphabeta.py). Loads the same net as SalmonNNUE, so any play
#difference between the two comes from the search.

import functools

import common
import SalmonNNUE
from nnue import alphabeta

VERSION = "0.1"

if __name__ == "__main__":
    net = SalmonNNUE._load_net()
    common.run_uci_loop("SalmonNNUEPure" + VERSION, "Abhinav Brahmarouthu",
                        functools.partial(alphabeta.bestMove, net=net), default_depth=64)
