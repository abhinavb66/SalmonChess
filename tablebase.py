#Syzygy endgame tablebases for the classical engine, probed at the root with
#python-chess. Off unless SALMON_SYZYGY names a directory of .rtbw/.rtbz files.

import chess
import chess.syzygy

MAX_PIECES = 7          #the largest Syzygy tables that exist


#Rank every move by the result it keeps, then by DTZ: win as fast as possible
#towards the next capture, pawn move or mate, lose as slowly as possible.
def best_move(tables, board):
    def rank(move):
        zeroing = board.is_zeroing(move)
        board.push(move)
        try:
            if board.is_checkmate():
                return 2, 0
            if board.is_stalemate() or board.is_insufficient_material():
                return 0, 0
            wdl = -tables.probe_wdl(board)      #the probes are the opponent's view
            distance = 1 if zeroing else abs(tables.probe_dtz(board)) + 1
            return wdl, -distance if wdl > 0 else distance
        finally:
            board.pop()

    return max(board.legal_moves, key=rank).uci()


#The tablebase move (UCI) for the position, or None to search.
def probe(board, path):
    if not path:
        return None
    board = chess.Board(board.fen())
    if (chess.popcount(board.occupied) > MAX_PIECES or board.castling_rights
            or not any(board.legal_moves)):
        return None
    try:
        with chess.syzygy.open_tablebase(path) as tables:
            return best_move(tables, board)
    #a missing table is a KeyError; a damaged one can raise the others
    except (OSError, KeyError, ValueError, IndexError, AssertionError):
        return None
