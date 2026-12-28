#Main python file for Salmon chess engine
#Designed to interface through Universal Chess Interface (UCI) with a chess GUI
#The UCI loop itself lives in common.run_uci_loop; this entry point just binds
#it to the classical alpha-beta search.
#Built by Abhinav Brahmarouthu

import os

import book
import common
import minimax
import rust_minimax
import tablebase

VERSION = "0.1"


#SALMON_ENGINE=python forces the pure-Python search (the Rust port in
#rust/src/ is preferred when built).
def _search_fn(env=os.environ):
    if rust_minimax.AVAILABLE and env.get("SALMON_ENGINE") != "python":
        return rust_minimax.bestMove
    return minimax.bestMove


_search = _search_fn()


#Book and tablebases are opt-in, so matches measure the search by default.
def bestMove(board, depth, time, history, info=None):
    move = (book.probe(board, os.environ.get("SALMON_BOOK"))
            or tablebase.probe(board, os.environ.get("SALMON_SYZYGY")))
    return move or _search(board, depth=depth, time=time, history=history, info=info)


if __name__ == "__main__":
    #no depth cap under a time control: the Rust search passes 10 within 1 s
    common.run_uci_loop("Salmon" + VERSION, "Abhinav Brahmarouthu", bestMove,
                        default_depth=64)
