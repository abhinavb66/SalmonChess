#Minimax (negamax + alpha-beta) search for the Salmon chess engine.
#
#Board representation is cozy-chess (a fast, native Rust move generator). Boards
#are advanced by copy + play (cozy boards are cheap value types with no unmake),
#and the transposition-table key is cozy's built-in incremental Zobrist hash.
#
#eval.eval_board returns an absolute score (+ favors White, - favors Black);
#the search flips it to the side-to-move (negamax) convention.

import copy
import math
import time as _time

import cozy_chess as cc

import eval
from common import (MATE, to_uci, from_uci, insufficient_material, terminal_result,
                    repeated_positions, uci_score)

default_movetime = 1            #seconds per move when the GUI gives no limit

MATE_THRESHOLD = MATE - 1000    #scores at least this large represent a forced mate
INF = MATE + 1

DELTA_MARGIN = 200              #centipawn safety margin for quiescence delta pruning
LAZY_MARGIN = 150               #more than eval.terms adds in 99.8% of quiet positions

nodes = 0                       #positions visited in the current search

#Transposition table: zobrist key -> (depth, value, flag, best_move).
_EXACT, _LOWER, _UPPER = 0, 1, 2
_MAX_PLY = 256

#Most positions the table holds, so that a long search can't fill the memory.
#Rust has the same limit (ab.rs, TT_LIMIT): about 300 MB there, more in Python.
TT_LIMIT = 7_000_000


#A dict that forgets its shallowest searches when full. They are most of the
#entries and the cheapest to redo; forgetting the oldest cost far more nodes.
class Table:
    def __init__(self):
        self._entries = {}

    def __len__(self):
        return len(self._entries)

    def clear(self):
        self._entries = {}

    def get(self, key):
        return self._entries.get(key)

    #entry[0] is the search depth
    def store(self, key, entry):
        if len(self._entries) >= TT_LIMIT and key not in self._entries:
            shallow = 0
            while len(self._entries) > TT_LIMIT // 2:
                shallow += 1
                self._entries = {k: e for k, e in self._entries.items() if e[0] > shallow}
        self._entries[key] = entry


_tt = Table()
#Move-ordering heuristics, reset per search: two killer moves per ply and a
#(color, piece, to-square) -> cutoff-weight history table.
_killers = [[None, None] for _ in range(_MAX_PLY)]
_history = {}

class _Timeout(Exception):
    """Raised internally to unwind the search when the time budget is spent."""


def _sign(board):
    return 1 if board.side_to_move() == cc.Color.White else -1


#A move is a capture if the destination is occupied, or it is an en-passant
#pawn push (a pawn changing file onto an empty square).
def _is_capture(board, move):
    if board.piece_on(move.to_square) is not None:
        return True
    return (board.piece_on(move.from_square) == cc.Piece.Pawn
            and (int(move.from_square) % 8) != (int(move.to_square) % 8))


def _victim_value(board, move):
    victim = board.piece_on(move.to_square)
    return eval.pieceVals[victim] if victim is not None else eval.pieceVals[cc.Piece.Pawn]


#Most-valuable-victim / least-valuable-attacker score for a noisy move.
def _mvv_lva(board, move):
    victim = _victim_value(board, move) if _is_capture(board, move) else 0
    attacker = eval.pieceVals[board.piece_on(move.from_square)]
    promo = (eval.pieceVals[move.promotion] - eval.pieceVals[cc.Piece.Pawn]
             if move.promotion is not None else 0)
    return 10 * victim - attacker + promo


#Terminal score relative to the side to move, or None if not terminal.
#Maps common.terminal_result onto the search's ply-adjusted mate convention.
def _evaluate_terminal(board, ply):
    result = terminal_result(board)
    if result == "loss":                #side to move is checkmated
        return -(MATE - ply)
    if result == "draw":
        return 0
    return None


#Order moves best-first: hint move (TT/PV), then captures/promotions by MVV-LVA,
#then killer moves, then quiet moves by history score.
def _ordered_moves(board, hint_move=None, ply=None):
    killers = _killers[ply] if (ply is not None and ply < _MAX_PLY) else ()
    stm = board.side_to_move()

    def score(m):
        if hint_move is not None and m == hint_move:
            return 3_000_000
        if _is_capture(board, m) or m.promotion is not None:
            return 2_000_000 + _mvv_lva(board, m)
        if m in killers:
            return 1_000_000
        return min(_history.get((stm, board.piece_on(m.from_square), int(m.to_square)), 0),
                   999_999)

    return sorted(board.generate_moves(), key=score, reverse=True)


def _ordered_captures(board):
    moves = [m for m in board.generate_moves()
             if _is_capture(board, m) or m.promotion is not None]
    moves.sort(key=lambda m: _mvv_lva(board, m), reverse=True)
    return moves


def _record_killer(move, ply):
    if ply < _MAX_PLY and _killers[ply][0] != move:
        _killers[ply][1] = _killers[ply][0]
        _killers[ply][0] = move


def _record_history(board, move, depth):
    key = (board.side_to_move(), board.piece_on(move.from_square), int(move.to_square))
    _history[key] = _history.get(key, 0) + depth * depth


def _tt_store_score(score, ply):
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def _tt_load_score(score, ply):
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


#Quiescence search: resolve captures/promotions until the position is quiet
#before evaluating, avoiding the horizon effect. Fail-soft, like negamax.
#ev is eval.state(board), carried down the tree; None computes it here.
def quiescence(board, alpha, beta, ply=0, deadline=None, delta=True, ev=None):
    global nodes
    if deadline is not None and _time.monotonic() >= deadline:
        raise _Timeout()
    nodes += 1

    term = _evaluate_terminal(board, ply)
    if term is not None:
        return term
    if ev is None:
        ev = eval.state(board)

    #In check there is no safe "do nothing" option, so search every evasion.
    if len(board.checkers()) > 0:
        best = -INF
        for move in _ordered_moves(board):
            child = copy.copy(board)
            child.play(move)
            score = -quiescence(child, -beta, -alpha, ply + 1, deadline, delta,
                                eval.update(ev, board, move))
            if score > best:
                best = score
                if best > alpha:
                    alpha = best
            if alpha >= beta:
                break
        return best

    #Lazy evaluation: when material and square tables alone are far outside the
    #window, the positional terms would not bring the score back into it.
    static = _sign(board) * eval.score(ev)
    if delta and static - LAZY_MARGIN >= beta:
        return static - LAZY_MARGIN
    if delta and static + LAZY_MARGIN <= alpha:
        best = static + LAZY_MARGIN
    else:
        best = static = _sign(board) * eval.evaluate(ev, board)
    if best > alpha:
        alpha = best
    if alpha >= beta:
        return best

    for move in _ordered_captures(board):
        #Delta pruning: skip captures too small to raise alpha (never promotions).
        if delta and move.promotion is None:
            if static + _victim_value(board, move) + DELTA_MARGIN <= alpha:
                continue
        child = copy.copy(board)
        child.play(move)
        score = -quiescence(child, -beta, -alpha, ply + 1, deadline, delta,
                            eval.update(ev, board, move))
        if score > best:
            best = score
            if best > alpha:
                alpha = best
        if alpha >= beta:
            break
    return best


#Principal variation search: once one move has been searched, the others only
#need to prove they cannot beat alpha, which a null window does cheaply. One that
#does beat it is searched again with the full window for its exact score.
def _pvs(child, depth, alpha, beta, first, ply, deadline, delta, use_tt, seen, ev):
    if not first:
        score = -negamax(child, depth, -alpha - 1, -alpha, ply, deadline, delta, use_tt, seen, ev)
        if not alpha < score < beta:
            return score
    return -negamax(child, depth, -beta, -alpha, ply, deadline, delta, use_tt, seen, ev)


#Fail-soft alpha-beta negamax with a transposition table. With a full window at
#the root and delta=False, the returned value equals the true minimax value.
#use_tt=False disables the table; seen holds position hashes on the path from the
#root (plus game history) for draw-by-repetition detection.
def negamax(board, depth, alpha, beta, ply=0, deadline=None, delta=True, use_tt=True, seen=None,
            ev=None):
    global nodes
    if deadline is not None and _time.monotonic() >= deadline:
        raise _Timeout()
    nodes += 1
    if seen is None:
        seen = set()

    h = board.hash()
    if h in seen:                       #repetition on the search path -> draw
        return 0
    term = _evaluate_terminal(board, ply)
    if term is not None:
        return term
    if depth == 0:
        return quiescence(board, alpha, beta, ply, deadline, delta, ev)

    alpha_orig = alpha
    tt_move = None
    if use_tt:
        entry = _tt.get(h)
        if entry is not None:
            e_depth, e_value, e_flag, tt_move = entry
            if e_depth >= depth:
                val = _tt_load_score(e_value, ply)
                if e_flag == _EXACT:
                    return val
                if e_flag == _LOWER and val >= beta:
                    return val
                if e_flag == _UPPER and val <= alpha:
                    return val

    if ev is None:
        ev = eval.state(board)
    best = -INF
    best_move = None
    seen.add(h)
    try:
        for move in _ordered_moves(board, tt_move, ply):
            child = copy.copy(board)
            child.play(move)
            score = _pvs(child, depth - 1, alpha, beta, best_move is None, ply + 1,
                         deadline, delta, use_tt, seen, eval.update(ev, board, move))
            if score > best:
                best = score
                best_move = move
                if best > alpha:
                    alpha = best
            if alpha >= beta:
                if not _is_capture(board, move) and move.promotion is None:
                    _record_killer(move, ply)
                    _record_history(board, move, depth)
                break
    finally:
        seen.discard(h)

    if use_tt:
        if best <= alpha_orig:
            flag = _UPPER
        elif best >= beta:
            flag = _LOWER
        else:
            flag = _EXACT
        prev = _tt.get(h)
        if prev is None or prev[0] <= depth:       #depth-preferred replacement
            _tt.store(h, (depth, _tt_store_score(best, ply), flag, best_move))
    return best


#Search every root move at a fixed depth, returning (best_move, best_score).
def search_root(board, depth, deadline=None, pv_move=None, seen=None):
    if seen is None:
        seen = set()
    alpha, beta = -INF, INF
    moves = _ordered_moves(board, pv_move, 0)
    best_move = moves[0]
    best_score = -INF
    first = True
    h = board.hash()
    ev = eval.state(board)
    seen.add(h)
    try:
        for move in moves:
            child = copy.copy(board)
            child.play(move)
            score = _pvs(child, depth - 1, alpha, beta, first, 1, deadline,
                         True, True, seen, eval.update(ev, board, move))
            first = False
            if score > best_score:
                best_score = score
                best_move = move
                if best_score > alpha:
                    alpha = best_score
    finally:
        seen.discard(h)
    return best_move, best_score


#The line a finished iteration expects, for reporting: the root move, then the
#table's best moves. It only reads the table. An upper bound's move was never
#shown to be best, so the line stops there.
def principal_variation(board, move, table, length):
    board = copy.copy(board)
    line, seen = [], set()
    while True:
        line.append(to_uci(board, move))
        seen.add(board.hash())
        board.play(move)
        entry = table.get(board.hash())
        if (len(line) >= length or entry is None or entry[2] == _UPPER
                or board.hash() in seen):
            return line
        move = entry[3]
        if move is None or move not in list(board.generate_moves()):
            return line


#Find the best move via iterative deepening within the time budget.
#depth caps the maximum search depth; time is the budget in seconds (pass
#math.inf for a pure fixed-depth search). history is the list of position
#hashes preceding the current one, for draw-by-repetition detection. info, if
#given, is told about each completed depth (see common.Reporter).
def bestMove(board, depth=64, time=default_movetime, history=None, info=None):
    global nodes, _history
    nodes = 0
    _tt.clear()                 #table persists across deepening iterations, not searches
    _history = {}
    for k in _killers:
        k[0] = k[1] = None
    legal = list(board.generate_moves())
    if not legal:
        return "0000"

    base_seen = repeated_positions(history)
    deadline = None if time == math.inf else _time.monotonic() + max(0.0, time)
    best_move = legal[0]
    pv_move = None

    for d in range(1, depth + 1):
        try:
            move, score = search_root(board, d, deadline, pv_move, set(base_seen))
        except _Timeout:
            break                       #discard the incomplete depth, keep last best
        best_move = move
        pv_move = move
        if info is not None:
            try:
                info(depth=d, score=uci_score(score), nodes=nodes,
                     pv=principal_variation(board, move, _tt, d))
            except Exception:
                info = None             #reporting must never cost the move
        if abs(score) >= MATE_THRESHOLD:
            break                       #forced mate found, no need to search deeper
        if deadline is not None and _time.monotonic() >= deadline:
            break

    return to_uci(board, best_move)
