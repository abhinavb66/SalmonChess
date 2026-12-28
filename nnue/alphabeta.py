#"Pure NNUE" search: alpha-beta over the NNUE value head (the Stockfish shape).
#
#Mirrors minimax.py (fail-soft negamax, quiescence with delta pruning, a
#transposition table, killer/history ordering) but scores leaves with the net
#instead of eval.eval_board, and threads an incrementally-updated
#nnue.network.Accumulator down the tree (one Accumulator.play per move). Unlike
#nnue/mcts.py there is no tree of visit statistics and, by default, no policy
#head: the value head alone drives a plain alpha-beta. Net.eval_cp is
#side-to-move relative, so there is no minimax._sign here. The stateless helpers
#and constants are imported from minimax; the mutable TT/killer/history state is
#this module's own.

import copy
import math
import os
import time as _time

import numpy as np

from common import to_uci, repeated_positions, uci_score
import minimax
from nnue.network import Accumulator, policy_index
from minimax import (MATE_THRESHOLD, INF, DELTA_MARGIN, _EXACT, _LOWER, _UPPER,
                     _MAX_PLY, Table, _Timeout, _is_capture, _mvv_lva, _victim_value,
                     _evaluate_terminal, _tt_store_score, _tt_load_score)

#Experiment switch, off so SalmonNNUEPure stays "pure": rank quiet moves by the
#policy head (added to log history) at nodes with at least POLICY_MIN_DEPTH
#remaining. Depth 1 nodes are too many to repay the cost.
#The Rust port has no policy ordering, so switching it on also selects this
#search.
POLICY_ORDERING = os.environ.get("SALMON_NNUE_PURE_POLICY") == "1"
POLICY_MIN_DEPTH = 2
_policy_cache = (None, None)    #(net, its policy weights transposed)

nodes = 0                       #positions visited in the current search
_tt = Table()                   #zobrist key -> (depth, value, flag, best_move)
_killers = [[None, None] for _ in range(_MAX_PLY)]
_history = {}


def reset():
    global nodes
    nodes = 0
    _tt.clear()
    _history.clear()
    for k in _killers:
        k[0] = k[1] = None


#Policy logits {move: logit} for the legal moves, or None where ordering does
#not use them. Gathers only those rows from a transposed copy of the head, which
#is several times cheaper than the full [512,4096] product.
def _policy(net, acc, board, depth):
    global _policy_cache
    if not POLICY_ORDERING or depth < POLICY_MIN_DEPTH:
        return None
    if _policy_cache[0] is not net:
        _policy_cache = (net, np.ascontiguousarray(net.p_w.T))
    moves = list(board.generate_moves())
    idx = [policy_index(board, m) for m in moves]
    logits = _policy_cache[1][idx] @ net._hidden(acc, board.side_to_move()) + net.p_b[idx]
    return dict(zip(moves, logits.tolist()))


#Local copies of minimax's ordering helpers (those write minimax's globals).
def _ordered_moves(board, hint_move=None, ply=None, policy=None):
    killers = _killers[ply] if (ply is not None and ply < _MAX_PLY) else ()
    stm = board.side_to_move()

    def score(m):
        if hint_move is not None and m == hint_move:
            return 3_000_000
        if _is_capture(board, m) or m.promotion is not None:
            return 2_000_000 + _mvv_lva(board, m)
        if m in killers:
            return 1_000_000
        h = _history.get((stm, board.piece_on(m.from_square), int(m.to_square)), 0)
        if policy is not None:
            return math.log1p(h) + policy[m]
        return min(h, 999_999)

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


def quiescence(board, acc, net, alpha, beta, ply=0, deadline=None, delta=True):
    global nodes
    if deadline is not None and _time.monotonic() >= deadline:
        raise _Timeout()
    nodes += 1

    term = _evaluate_terminal(board, ply)
    if term is not None:
        return term

    #In check there is no safe "do nothing" option, so search every evasion.
    if len(board.checkers()) > 0:
        best = -INF
        for move in _ordered_moves(board):
            child = copy.copy(board)
            child.play(move)
            score = -quiescence(child, acc.play(net, board, move, child), net,
                                -beta, -alpha, ply + 1, deadline, delta)
            if score > best:
                best = score
                if best > alpha:
                    alpha = best
            if alpha >= beta:
                break
        return best

    stand_pat = net.eval_cp(acc, board.side_to_move())
    best = stand_pat
    if best > alpha:
        alpha = best
    if alpha >= beta:
        return best

    for move in _ordered_captures(board):
        #Delta pruning: skip captures too small to raise alpha (never promotions).
        if delta and move.promotion is None:
            if stand_pat + _victim_value(board, move) + DELTA_MARGIN <= alpha:
                continue
        child = copy.copy(board)
        child.play(move)
        score = -quiescence(child, acc.play(net, board, move, child), net,
                            -beta, -alpha, ply + 1, deadline, delta)
        if score > best:
            best = score
            if best > alpha:
                alpha = best
        if alpha >= beta:
            break
    return best


def negamax(board, acc, net, depth, alpha, beta, ply=0, deadline=None, delta=True,
            use_tt=True, seen=None):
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
        return quiescence(board, acc, net, alpha, beta, ply, deadline, delta)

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

    best = -INF
    best_move = None
    seen.add(h)
    try:
        for move in _ordered_moves(board, tt_move, ply, _policy(net, acc, board, depth)):
            child = copy.copy(board)
            child.play(move)
            score = -negamax(child, acc.play(net, board, move, child), net, depth - 1,
                             -beta, -alpha, ply + 1, deadline, delta, use_tt, seen)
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
def search_root(board, acc, net, depth, deadline=None, pv_move=None, seen=None):
    if seen is None:
        seen = set()
    alpha, beta = -INF, INF
    moves = _ordered_moves(board, pv_move, 0, _policy(net, acc, board, depth))
    best_move = moves[0]
    best_score = -INF
    h = board.hash()
    seen.add(h)
    try:
        for move in moves:
            child = copy.copy(board)
            child.play(move)
            score = -negamax(child, acc.play(net, board, move, child), net, depth - 1,
                             -beta, -alpha, 1, deadline, True, True, seen)
            if score > best_score:
                best_score = score
                best_move = move
                if best_score > alpha:
                    alpha = best_score
    finally:
        seen.discard(h)
    return best_move, best_score


def bestMove(board, depth=64, time=minimax.default_movetime, history=None, net=None,
             info=None):
    if net is None:
        raise ValueError("alphabeta.bestMove requires a net")
    reset()
    legal = list(board.generate_moves())
    if not legal:
        return "0000"

    base_seen = repeated_positions(history)
    deadline = None if time == math.inf else _time.monotonic() + max(0.0, time)
    acc = Accumulator.from_board(net, board)
    best_move = legal[0]
    pv_move = None

    for d in range(1, depth + 1):
        try:
            move, score = search_root(board, acc, net, d, deadline, pv_move, set(base_seen))
        except _Timeout:
            break                       #discard the incomplete depth, keep last best
        best_move = move
        pv_move = move
        if info is not None:
            try:
                info(depth=d, score=uci_score(score), nodes=nodes,
                     pv=minimax.principal_variation(board, move, _tt, d))
            except Exception:
                info = None             #reporting must never cost the move
        if abs(score) >= MATE_THRESHOLD:
            break                       #forced mate found, no need to search deeper
        if deadline is not None and _time.monotonic() >= deadline:
            break

    return to_uci(board, best_move)
