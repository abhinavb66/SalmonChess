#Main python file for Salmon chess engine
#Designed to interface through Universal Chess Interface (UCI) with a chess GUI
#The UCI loop itself lives in common.run_uci_loop; this entry point just binds
#it to the classical alpha-beta search.
#Built by Abhinav Brahmarouthu

import os

import book
import common
import minimax
import tablebase

VERSION = "0.1"


#Book and tablebases are opt-in, so matches measure the search by default.
def bestMove(board, depth, time, history):
    move = (book.probe(board, os.environ.get("SALMON_BOOK"))
            or tablebase.probe(board, os.environ.get("SALMON_SYZYGY")))
    return move or minimax.bestMove(board, depth=depth, time=time, history=history)


if __name__ == "__main__":
    common.run_uci_loop("Salmon" + VERSION, "Abhinav Brahmarouthu", bestMove)
