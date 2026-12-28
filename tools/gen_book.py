#Generate books/salmon_book.bin from Stockfish analysis: from the start position,
#keep every move within MARGIN centipawns of the best one (up to WIDTH of them)
#and follow each for PLIES plies. Usage: python3 tools/gen_book.py
#Env: STOCKFISH_PATH, BOOK_DEPTH (analysis depth).

import os
import struct

import chess
import chess.engine
import chess.polyglot

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "books", "salmon_book.bin")
STOCKFISH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")
DEPTH = int(os.environ.get("BOOK_DEPTH", "14"))
PLIES = 8
MARGIN = 30
WIDTH = (3, 3, 3, 3, 2, 2, 2, 2)     #most moves kept at each ply


#polyglot's move encoding; castling is written as the king taking its own rook
def _encode(board, move):
    to = move.to_square
    if board.is_castling(move):
        to = chess.square(7 if chess.square_file(to) == 6 else 0, chess.square_rank(to))
    promo = move.promotion - 1 if move.promotion else 0
    return to | (move.from_square << 6) | (promo << 12)


def main():
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    entries = {}                     #(zobrist key, raw move) -> weight
    seen = set()
    frontier = [chess.Board()]
    try:
        for ply in range(PLIES):
            next_frontier = []
            for board in frontier:
                key = chess.polyglot.zobrist_hash(board)
                if key in seen or board.is_game_over():
                    continue
                seen.add(key)
                #a new game id clears the hash, so reruns give the same book
                infos = engine.analyse(board, chess.engine.Limit(depth=DEPTH),
                                       multipv=WIDTH[ply], game=key)
                best = infos[0]["score"].relative.score(mate_score=100000)
                for info in infos:
                    loss = best - info["score"].relative.score(mate_score=100000)
                    if loss > MARGIN:
                        continue
                    move = info["pv"][0]
                    entries[key, _encode(board, move)] = MARGIN + 1 - loss
                    child = board.copy()
                    child.push(move)
                    next_frontier.append(child)
            frontier = next_frontier
            print(f"ply {ply + 1}: {len(entries)} moves", flush=True)
    finally:
        engine.quit()
    with open(OUT, "wb") as f:       #readers binary-search, so sort by key
        for (key, raw), weight in sorted(entries.items()):
            f.write(struct.pack(">QHHI", key, raw, weight, 0))


if __name__ == "__main__":
    main()
