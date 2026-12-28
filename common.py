#Shared engine plumbing used by both Salmon engines: cozy-chess <-> UCI move
#translation, terminal/draw detection, go-command time-control parsing, and the
#UCI stdin/stdout loop scaffold. Engine-specific playing logic stays out of
#this module.

import collections
import functools
import math
import sys
import time

import cozy_chess as cc

default_movetime = 1            #seconds per move when the GUI gives no limit

MATE = 1_000_000                #alpha-beta score for being checkmated at ply 0
_CP_LIMIT = 10000               #centipawns for a win probability of 0 or 1

_SQ_NAMES = ["abcdefgh"[i % 8] + str(i // 8 + 1) for i in range(64)]
_PROMO_CHAR = {cc.Piece.Knight: "n", cc.Piece.Bishop: "b",
               cc.Piece.Rook: "r", cc.Piece.Queen: "q"}


#cozy encodes castling as the king moving onto its own rook (e1h1/e1a1). Convert
#to/from standard UCI (e1g1/e1c1) at the engine boundary only.
def to_uci(board, move):
    fs, ts = int(move.from_square), int(move.to_square)
    if (board.piece_on(move.from_square) == cc.Piece.King
            and board.piece_on(move.to_square) == cc.Piece.Rook
            and board.color_on(move.to_square) == board.color_on(move.from_square)):
        rank = fs - (fs % 8)
        ts = rank + (6 if (ts % 8) == 7 else 2)     #king lands on g- or c-file
    s = _SQ_NAMES[fs] + _SQ_NAMES[ts]
    if move.promotion is not None:
        s += _PROMO_CHAR[move.promotion]
    return s


def from_uci(board, uci):
    for m in board.generate_moves():
        if to_uci(board, m) == uci:
            return m
    raise ValueError(f"illegal or unknown move: {uci}")


#cozy's status() does not flag insufficient material. Same rule as python-chess's
#is_insufficient_material, which ends games in gauntlet.py and the UI.
def insufficient_material(board):
    if (len(board.pieces(cc.Piece.Pawn)) or len(board.pieces(cc.Piece.Rook))
            or len(board.pieces(cc.Piece.Queen))):
        return False
    knights = len(board.pieces(cc.Piece.Knight))
    bishops = board.pieces(cc.Piece.Bishop)
    if knights:             #only a lone knight against a bare king
        return knights == 1 and not len(bishops)
    #any number of bishops, as long as they all stand on one square colour
    return (bishops.is_subset(cc.BitBoard.DARK_SQUARES)
            or bishops.is_subset(cc.BitBoard.LIGHT_SQUARES))


#Terminal state of the position from the side to move's view:
#"loss" (checkmated), "draw" (stalemate/fifty-move/insufficient material), or
#None when the game is still on. Score mapping is left to the caller.
def terminal_result(board):
    st = board.status()
    if st == cc.GameStatus.Won:         #side to move is checkmated
        return "loss"
    if st == cc.GameStatus.Drawn:       #stalemate or fifty-move
        return "draw"
    if insufficient_material(board):
        return "draw"
    return None


#Game-history hashes a search may score as a draw on sight: those seen at least
#twice, so that reaching one again is a real threefold. A position seen once is
#searched as usual, or the engine would return to it without looking at the
#reply. history excludes the current position; the searches count that as part
#of their own path.
def repeated_positions(history):
    counts = collections.Counter(history or ())
    return {h for h, n in counts.items() if n >= 2}


#The compiled searches (rust/), or None if they are not built. A build from
#before they could report counts as not built, but not silently: the Python
#searches are much weaker.
@functools.cache
def rust_extension():
    try:
        import salmon_nnue_rs
    except ImportError:
        return None
    if not hasattr(salmon_nnue_rs, "REPORTS"):
        print("The Rust searches are out of date, so the slower Python ones will be used. "
              "To update them: pip install ./rust", file=sys.stderr)
        return None
    return salmon_nnue_rs


#An alpha-beta score as UCI writes it, from the side to move's view.
def uci_score(score):
    if abs(score) < MATE - 1000:
        return f"cp {score}"
    moves = (MATE - abs(score) + 1) // 2
    return f"mate {moves if score > 0 else -moves}"


#The same for a tree search's value in [-1,1], on the scale of Net.eval_cp
def value_score(q):
    if abs(q) >= 1:
        return f"cp {int(math.copysign(_CP_LIMIT, q))}"
    cp = round(400 * math.log((1 + q) / (1 - q)))
    return f"cp {max(-_CP_LIMIT, min(_CP_LIMIT, cp))}"


#Prints what a search reports while it runs. The searches call it with the node
#(or simulation) count, the best line as UCI moves and, where they have them, a
#depth, a score (from the two functions above) and each candidate move's share
#as (move, percent, score or None). UCI has no field for shares, so they follow
#as "info string share <move> <percent> [cp|mate <n>] share ...".
class Reporter:
    def __init__(self, write=print):
        self.write = write
        self.start = time.monotonic()

    def __call__(self, nodes, pv, depth=None, score=None, shares=()):
        elapsed = max(time.monotonic() - self.start, 1e-6)
        line = "info"
        if depth is not None:
            line += f" depth {depth}"
        if score is not None:
            line += f" score {score}"
        line += f" nodes {nodes} nps {int(nodes / elapsed)} time {int(elapsed * 1000)}"
        if pv:
            line += " pv " + " ".join(pv)
        self.write(line)
        if shares:
            self.write("info string " + " ".join(
                f"share {move} {percent:.1f}" + (f" {s}" if s else "")
                for move, percent, s in shares))


#What the Rust alpha-beta calls after each depth, with its score still a number
def depth_report(info):
    if info is None:
        return None
    return lambda depth, score, nodes, pv: info(depth=depth, score=uci_score(score),
                                                nodes=nodes, pv=pv)


#Parse the integer-valued go parameters into (max_depth, movetime_seconds).
#movetime is math.inf for a pure fixed-depth search ("go depth N").
def parse_go(arg, default_depth, white_to_move):
    params = {}
    i = 1
    while i < len(arg):
        if arg[i] in ("movetime", "depth", "wtime", "btime", "winc", "binc", "nodes"):
            if i + 1 < len(arg):
                try:
                    params[arg[i]] = int(arg[i + 1])
                except ValueError:
                    pass
            i += 2
        else:
            i += 1

    max_depth = params.get("depth", default_depth)

    #Decide the time budget (seconds) from the GUI's instructions
    if "movetime" in params:
        movetime = params["movetime"] / 1000.0
    elif "wtime" in params or "btime" in params:
        remaining = params.get("wtime" if white_to_move else "btime", 0)
        inc = params.get("winc" if white_to_move else "binc", 0)
        movetime = max(0.05, (remaining / 20.0 + inc / 2.0) / 1000.0)
    elif "depth" in params:
        movetime = math.inf     #pure fixed-depth search
    else:
        movetime = default_movetime

    return max_depth, movetime


#UCI stdin/stdout main loop, parameterized by the engine's move function:
#bestmove_fn(board, depth=..., time=..., history=[...], info=Reporter) -> UCI
#move string. It reports from the thread that searches and before returning, so
#no info line can follow the bestmove.
#UCI protocol: https://www.wbec-ridderkerk.nl/html/UCIProtocol.html
def run_uci_loop(name, author, bestmove_fn, default_depth=10):
    sys.stdout.reconfigure(line_buffering=True)

    board = cc.Board()
    history = []            #position hashes preceding the current one (for repetition)
    depth = default_depth

    while True:
        line = input()
        if not line:
            continue
        arg = line.split()

        #Respond to request for engine info
        if(arg[0] == "uci"):
            print("id name " + name)
            print("id author " + author)
            print("uciok")

        #end program if requested
        elif(arg[0] == "quit"):
            break

        #respond to ready check
        elif(arg[0] == "isready"):
            print("readyok")

        #handle internal parameter change requests
        elif(arg[0] == "setoption"):
            if(arg[2] == "depth"):
                depth = int(arg[4])

        #Set up requested position
        elif(arg[0] == "position"):
            if(arg[1] == "startpos"):
                board = cc.Board()
                moves_start = 2
            elif(arg[1] == "fen"):
                board = cc.Board.from_fen(" ".join(arg[2:8]))
                moves_start = 8
            else:
                continue #bad command

            history = []
            if len(arg) > moves_start and arg[moves_start] == "moves":
                for move in arg[moves_start + 1:]:
                    history.append(board.hash())
                    board.play(from_uci(board, move))

        #Start calculating current position
        elif(arg[0] == "go"):
            white_to_move = board.side_to_move() == cc.Color.White
            max_depth, movetime = parse_go(arg, depth, white_to_move)
            move = bestmove_fn(board, depth=max_depth, time=movetime, history=history,
                               info=Reporter())
            print(f"bestmove {move}")
