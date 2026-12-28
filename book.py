#Opening book for the classical engine: polyglot files read with python-chess.
#Off unless SALMON_BOOK names one; books/salmon_book.bin ships with the repo.

import random

import chess
import chess.polyglot


#A book move (UCI) for the position, picked by weight, or None to search.
def probe(board, path, rng=random):
    if not path:
        return None
    try:
        with chess.polyglot.open_reader(path) as reader:
            entries = list(reader.find_all(chess.Board(board.fen())))
    except (OSError, ValueError):       #missing or unreadable: play without it
        return None
    if not entries:
        return None
    return rng.choices(entries, weights=[e.weight for e in entries])[0].move.uci()
