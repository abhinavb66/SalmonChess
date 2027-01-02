#DeepSalmon's search in Python, and the reference for rust/src/deep.rs, which
#makes the same decisions node for node (test_rust_deep.py): change both together.
#
#Principal variation search that spends its time unevenly. Moves that look good
#from what the search has learned so far get the full depth; the rest get less, or
#are skipped where the static evaluation says they can't matter. What it learns is
#kept from one turn to the next. With `selective` off nothing is skipped or cut
#short, and scores are exactly those of the plain search.

import copy
import math
import time as _time

import cozy_chess as cc

import common
from common import MATE as OUTER_MATE, insufficient_material, repeated_positions, to_uci
import eval as classic

MATE = 32_000                   #inside the search; table scores are 16-bit in Rust
MATE_THRESHOLD = MATE - 1000
INF = MATE + 1
NONE = MATE + 2
EVAL_LIMIT = 20_000
NO_BOUND = 32_500               #above any score: as an upper bound it proves nothing
MAX_PLY = 200
HISTORY_LIMIT = 16_384
CORRECTIONS = 1 << 14
EARLY = 4                       #the first plies, whose quiet moves have a history of their own as well
LOWER, UPPER, EXACT = range(3)
FIRST, NOISY, KILLER, LOSING = 1 << 22, 1 << 21, 1 << 20, -(1 << 21)

nodes = 0                       #positions visited by the last search (bench parity)

_M64 = (1 << 64) - 1
_PIECES = (cc.Piece.Pawn, cc.Piece.Knight, cc.Piece.Bishop, cc.Piece.Rook,
           cc.Piece.Queen, cc.Piece.King)
_VALUE = [classic.pieceVals[p] for p in _PIECES]


#0 for White to move, 1 for Black
def _side(board):
    return int(board.side_to_move() == cc.Color.Black)


#Rust's integer division, which rounds towards zero
def _div(a, b):
    return a // b if a >= 0 else -(-a // b)


def _outer_score(score):
    if score >= MATE_THRESHOLD:
        return OUTER_MATE - (MATE - score)
    if score <= -MATE_THRESHOLD:
        return -OUTER_MATE + (MATE + score)
    return score


#Mate scores count from the position in the table, and from the root in the search
def _table_score(score, ply):
    return score + (ply if score >= MATE_THRESHOLD else -ply if score <= -MATE_THRESHOLD else 0)


def _search_score(score, ply):
    return score - (ply if score >= MATE_THRESHOLD else -ply if score <= -MATE_THRESHOLD else 0)


#Whether a score of this kind settles a search with this window
def _proves(bound, value, alpha, beta):
    return bound == EXACT or (value >= beta if bound == LOWER else value <= alpha)


#A move as a small number; 0, which is no move, means none
def _pack(move):
    promotion = 0 if move.promotion is None else int(move.promotion)
    return int(move.from_square) | int(move.to_square) << 6 | promotion << 12


class Entry:
    __slots__ = ("key", "value", "eval", "move", "depth", "age", "bound")

    def __init__(self, key, value, eval, move, depth, age, bound):
        self.key, self.value, self.eval, self.move = key, value, eval, move
        self.depth, self.age, self.bound = depth, age, bound


#Positions kept from one turn to the next, five to a bucket. A full bucket loses
#its shallowest entry, counting each turn of age as some depth. An entry holds only
#the half of the hash that doesn't choose the bucket.
class Table:
    WAYS = 5

    def __init__(self, mb):
        self.mask = (1 << ((max(mb, 1) << 20) // 64).bit_length() - 1) - 1
        self.buckets = {}
        self.age = 0

    def get(self, key):
        for e in self.buckets.get(key & self.mask, ()):
            if e.key == key >> 32:
                return e
        return None

    def store(self, key, depth, value, eval, move, bound):
        bucket = self.buckets.setdefault(key & self.mask, [])
        new = Entry(key >> 32, value, eval, move, min(depth, 255), self.age, bound)
        for i, old in enumerate(bucket):
            if old.key == key >> 32:
                new.move = move or old.move
                if bound == EXACT or old.age != self.age or depth + 3 >= old.depth:
                    bucket[i] = new
                return
        if len(bucket) < self.WAYS:
            bucket.append(new)
            return
        worth = [e.depth - 8 * (self.age - e.age & 63) for e in bucket]
        bucket[worth.index(min(worth))] = new


#Scores of moves by what they did before, each within +-HISTORY_LIMIT: the closer
#it already is, the less a bonus moves it.
class Scores(dict):
    def __missing__(self, key):
        return 0

    def nudge(self, key, bonus):
        old = self[key]
        self[key] = old + bonus - _div(old * abs(bonus), HISTORY_LIMIT)


#What earlier searches learned, kept between turns
class Engine:
    def __init__(self, table_mb=64, selective=True):
        self.table_mb, self.selective = table_mb, selective
        self.reductions = [[int((0.8 + math.log(depth) * math.log(i) / 2.3) * 1024)
                            if depth and i else 0 for i in range(64)] for depth in range(64)]
        self.clear()

    def clear(self):
        self.table = Table(self.table_mb)
        self.quiet = Scores()           #(side, risk, from, to)
        self.early = Scores()           #(ply, from, to), of this turn only
        self.follow = Scores()          #(plies ago, its piece, its to, piece, to)
        self.correction = Scores()      #(side, which key, key)
        self.line_correction = Scores() #the last two moves: (piece, to, piece, to)


def _mix(bits):
    x = (bits ^ bits >> 32) * 0x9E37_79B9_7F4A_7C15 & _M64
    return x ^ x >> 29


#Which corrections a position uses: by its pawns, and by each side's other pieces
def _correction_keys(board):
    pawns, knights, _, rooks, queens, kings = (int(board.pieces(p)) for p in _PIECES)
    white, black = int(board.colors(cc.Color.White)), int(board.colors(cc.Color.Black))
    key = lambda a, b: _mix(_mix(a) + b & _M64) >> 50

    def men(side):
        own = side & ~pawns
        heavy, odd = own & (rooks | queens | kings), own & (knights | queens)
        return _mix(_mix(heavy) + odd & _M64) + own & _M64

    return key(pawns & white, pawns & black), key(men(white), 1), key(men(black), 2)


def _is_castling(board, move):
    return (board.piece_on(move.from_square) == cc.Piece.King
            and board.piece_on(move.to_square) == cc.Piece.Rook
            and board.color_on(move.to_square) == board.color_on(move.from_square))


#Castling, which cozy writes as the king taking its rook, doesn't count
def _is_capture(board, move):
    if board.piece_on(move.to_square) is not None:
        return board.color_on(move.to_square) != board.color_on(move.from_square)
    return (board.piece_on(move.from_square) == cc.Piece.Pawn
            and int(move.from_square) % 8 != int(move.to_square) % 8)


def _is_quiet(board, move):
    return move.promotion is None and not _is_capture(board, move)


#En passant has an empty destination; its victim is a pawn
def _victim(board, move):
    piece = board.piece_on(move.to_square)
    return 0 if piece is None else int(piece)


def _noisy_gain(board, move):
    gain = _VALUE[_victim(board, move)] if _is_capture(board, move) else 0
    return gain + (0 if move.promotion is None else _VALUE[int(move.promotion)] - _VALUE[0])


def _has_pieces(board):
    own = board.colors(board.side_to_move())
    return len(own) > len(own & (board.pieces(cc.Piece.Pawn) | board.pieces(cc.Piece.King)))


def _has_move(board):
    return any(True for _ in board.generate_moves())


#Every square the opponent of the side to move attacks
def _attacked(board):
    side, occupied, all = _side(board) ^ 1, board.occupied(), 0
    color = (cc.Color.White, cc.Color.Black)[side]
    for sq in board.colors(color):
        piece = int(board.piece_on(sq))
        if piece == 0:
            all |= int(cc.get_pawn_attacks(sq, color))
        if piece == 1:
            all |= int(cc.get_knight_moves(sq))
        if piece in (2, 4):
            all |= int(cc.get_bishop_moves(sq, occupied))
        if piece in (3, 4):
            all |= int(cc.get_rook_moves(sq, occupied))
        if piece == 5:
            all |= int(cc.get_king_moves(sq))
    return all


#Whether a move leaves an attacked square, and whether it goes to one
def _risk(danger, move):
    return (danger >> int(move.from_square) & 1) * 2 + (danger >> int(move.to_square) & 1)


#Static exchange evaluation: does `move`, followed by the best series of captures
#on its square by either side, win at least `threshold`? Pins are ignored.
def see_ge(board, move, threshold):
    if _is_castling(board, move):
        return threshold <= 0
    balance = _noisy_gain(board, move) - threshold
    if balance < 0:
        return False
    piece = board.piece_on(move.from_square)
    balance -= _VALUE[int(piece if move.promotion is None else move.promotion)]
    if balance >= 0:
        return True
    sq, to, start = move.to_square, int(move.to_square), int(move.from_square)
    occupied = int(board.occupied()) ^ 1 << start | 1 << to
    if piece == cc.Piece.Pawn and to % 8 != start % 8 and board.piece_on(sq) is None:
        occupied ^= 1 << (start - start % 8 + to % 8)       #en passant
    men = [int(board.pieces(p)) for p in _PIECES]
    colors = [int(board.colors(c)) for c in (cc.Color.White, cc.Color.Black)]
    diagonal, straight = men[2] | men[4], men[3] | men[4]
    slide = lambda moves, blockers: int(moves(sq, cc.BitBoard(blockers)))
    left = (int(cc.get_pawn_attacks(sq, cc.Color.Black)) & men[0] & colors[0]
            | int(cc.get_pawn_attacks(sq, cc.Color.White)) & men[0] & colors[1]
            | int(cc.get_knight_moves(sq)) & men[1] | int(cc.get_king_moves(sq)) & men[5]
            | slide(cc.get_bishop_moves, occupied) & diagonal
            | slide(cc.get_rook_moves, occupied) & straight) & occupied
    mover = side = _side(board)
    side ^= 1
    #`balance` is from the view of whoever just captured; the side to capture is
    #losing the exchange if it stops now.
    while own := left & colors[side]:
        kind = next(i for i in range(6) if own & men[i])
        own &= men[kind]
        occupied ^= own & -own
        if kind in (0, 2, 4):
            left |= slide(cc.get_bishop_moves, occupied) & diagonal
        if kind in (3, 4):
            left |= slide(cc.get_rook_moves, occupied) & straight
        left &= occupied
        side ^= 1
        balance = -balance - 1 - _VALUE[kind]
        if balance >= 0:
            #A king can't capture into an attack, so that capture didn't happen
            if kind == 5 and left & colors[side]:
                side ^= 1
            break
    return side != mover


#Takes out the best of [score, move] pairs, the first of equals. The last one
#fills its place.
def _take_best(moves):
    best = 0
    for i, (score, _) in enumerate(moves):
        if score > moves[best][0]:
            best = i
    moves[best], moves[-1] = moves[-1], moves[best]
    return moves.pop()


class _Timeout(Exception):
    pass


#One step of the line being searched
class _Step:
    def __init__(self):
        self.board = self.state = None  #state: for the evaluation, None until needed
        self.move = None                #the move that led here; None for a null move
        self.moved = None               #what it moved, and where to
        self.eval = NONE                #static evaluation, NONE in check
        self.excluded = 0               #left out while testing whether it is the only good move
        self.killers = (0, 0)
        self.danger = 0                 #the squares the opponent attacks
        self.reduced = 0                #how many plies less than usual this is being searched
        self.cutoffs = 0            #how many positions here had one, since two plies up began
        self.skip_quiets = False
        self.tried = []                 #the moves searched here so far


class _Search:
    def __init__(self, evaluator, engine, board, history=None, deadline=None):
        self.evaluator, self.engine, self.deadline = evaluator, engine, deadline
        self.line = [_Step() for _ in range(MAX_PLY + 2)]
        self.line[0].board, self.line[0].state = board, evaluator.root(board)
        self.path = []                  #hashes of the positions above the current one
        self.repeated = repeated_positions(history)
        self.nodes = 0
        self.best = None                #(move, score) of the root
        self.fresh = False              #whether it is from the depth being searched

    def tick(self):
        self.nodes += 1
        if self.deadline is not None and _time.monotonic() >= self.deadline:
            raise _Timeout()

    #States are carried from the nearest step that has one
    def evaluate(self, ply):
        start = ply
        while self.line[start].state is None:
            start -= 1
        for above, here in zip(self.line[start:ply], self.line[start + 1:ply + 1]):
            here.state = above.state if here.move is None else self.evaluator.child(
                above.state, above.board, here.move, here.board)
        here = self.line[ply]
        return max(-EVAL_LIMIT, min(EVAL_LIMIT, self.evaluator.eval(here.state, here.board)))

    #What the last two moves moved, and where to, as a key of `line_correction`
    def last_two(self, ply):
        last, before = self.line[ply].moved, self.line[ply - 1].moved if ply else None
        return last + before if last and before else None

    #The evaluation as the search uses it: moved by what searches of similar
    #positions, or after the same two moves, found
    def adjusted(self, ply, raw):
        if not self.engine.selective:
            return raw
        board, table = self.line[ply].board, self.engine.correction
        side = _side(board)
        errors = sum(table[side, i, key] for i, key in enumerate(_correction_keys(board)))
        if moves := self.last_two(ply):
            errors += self.engine.line_correction[moves]
        return max(-EVAL_LIMIT, min(EVAL_LIMIT, raw + _div(errors, 260)))

    def learn_correction(self, ply, depth, error):
        board = self.line[ply].board
        bonus = max(-4096, min(4096, error * depth * 4))
        for i, key in enumerate(_correction_keys(board)):
            self.engine.correction.nudge((_side(board), i, key), bonus)
        if moves := self.last_two(ply):
            self.engine.line_correction.nudge(moves, bonus)

    def play(self, ply, move):
        here, after = self.line[ply], self.line[ply + 1]
        after.board = copy.copy(here.board)
        after.board.play_unchecked(move)
        after.move, after.state = move, None
        after.moved = int(here.board.piece_on(move.from_square)), int(move.to_square)

    #Drawn by the fifty-move rule or lack of material, given that the side to move
    #has a legal move
    def drawn(self, board):
        return board.halfmove_clock >= 100 or insufficient_material(board)

    def repeats(self, key):
        return key in self.path or key in self.repeated

    #What is known about a quiet move: its own record, and its record after the
    #last two moves
    def quiet_history(self, ply, move):
        here, start, to = self.line[ply], int(move.from_square), int(move.to_square)
        board = here.board
        score = self.engine.quiet[_side(board), _risk(here.danger, move), start, to]
        if ply < EARLY:
            score += _div(2 * self.engine.early[ply, start, to], 1 + ply)
        piece = int(board.piece_on(move.from_square))
        for back in range(min(ply, 1) + 1):
            if moved := self.line[ply - back].moved:
                score += self.engine.follow[(back, *moved, piece, to)]
        return score

    #The moves to try, best first, each with its score: first the table's move
    #(FIRST), then captures and promotions (above NOISY / 2), killers and other quiet
    #moves (KILLER, or their history), and last the captures that lose material
    #(below LOSING / 2). Each kind is scored when its turn comes.
    def moves(self, ply, first, noisy_only):
        here = self.line[ply]
        board, engine = here.board, self.engine
        every = list(board.generate_moves())
        chosen = next((m for m in every if _pack(m) == first), None) if first else None
        if chosen is not None and not (noisy_only and _is_quiet(board, chosen)):
            yield chosen, FIRST
        noisy, quiet, losing = [], [], []
        for move in every:
            if move == chosen:
                continue
            if _is_quiet(board, move):
                quiet.append([0, move])
                continue
            piece = int(board.piece_on(move.from_square))
            noisy.append([NOISY + 32 * _noisy_gain(board, move) - _VALUE[piece] // 8, move])
        while noisy:
            score, move = _take_best(noisy)
            if engine.selective and not see_ge(board, move, 0):
                losing.append([score - NOISY + LOSING, move])
                continue
            yield move, score
        if not noisy_only and not here.skip_quiets:
            for pair in quiet:
                packed = _pack(pair[1])
                pair[0] = (KILLER + 1 - here.killers.index(packed) if packed in here.killers
                           else self.quiet_history(ply, pair[1]))
            while quiet and not here.skip_quiets:
                score, move = _take_best(quiet)
                yield move, score
        while losing:
            score, move = _take_best(losing)
            yield move, score

    def quiescence(self, ply, alpha, beta):
        self.tick()
        engine, board = self.engine, self.line[ply].board
        in_check = len(board.checkers()) > 0
        #Being mated shows below, when no move is found. Stalemate is only looked for
        #where it is likely, as this takes time.
        if not in_check and not (engine.selective and _has_pieces(board)) and not _has_move(board):
            return 0
        if self.drawn(board):
            return ply - MATE if in_check and not _has_move(board) else 0
        if ply >= MAX_PLY:
            return self.evaluate(ply)

        key = board.hash()
        hit = engine.table.get(key) if engine.selective else None
        if hit and beta - alpha == 1:
            value = _search_score(hit.value, ply)
            if _proves(hit.bound, value, alpha, beta):
                return value

        #In check there is no safe "do nothing" option, so search every evasion.
        best, raw = -INF, NONE
        if not in_check:
            raw = hit.eval if hit and hit.eval != NONE else self.evaluate(ply)
            best = self.adjusted(ply, raw)
            if hit:
                value = _search_score(hit.value, ply)
                if _proves(hit.bound, value, best, best + 1):
                    best = value
            if best >= beta:
                if not hit and engine.selective:
                    engine.table.store(key, 0, _table_score(best, ply), raw, 0, LOWER)
                return best
            alpha = max(alpha, best)
        floor, best_move = best, 0
        self.line[ply].skip_quiets = False
        if in_check:
            self.line[ply].danger = _attacked(board)
        for move, order in self.moves(ply, hit.move if hit else 0, not in_check):
            if engine.selective and not in_check:
                if order < 0:
                    break               #only losing captures are left
                hope = floor + _noisy_gain(board, move) + 200
                if hope <= alpha and order != FIRST:
                    best = max(best, hope)
                    continue
                #So far behind that an even exchange doesn't help either
                if floor + 200 <= alpha and not see_ge(board, move, 1):
                    best = max(best, floor + 200)
                    continue
            self.play(ply, move)
            score = -self.quiescence(ply + 1, -beta, -alpha)
            if score > best:
                best = score
                if score > alpha:
                    alpha, best_move = score, _pack(move)
                if alpha >= beta:
                    break
        if best == -INF:
            return ply - MATE
        if engine.selective:
            engine.table.store(key, 0, _table_score(best, ply), raw, best_move,
                               LOWER if best >= beta else UPPER)
        return best

    #`cut` marks a position where a cutoff is expected
    def negamax(self, ply, depth, alpha, beta, cut):
        engine, here = self.engine, self.line[ply]
        board, excluded, selective = here.board, here.excluded, engine.selective
        reduced_by, here.reduced = here.reduced, 0
        key = board.hash()
        if ply > 0 and not excluded and self.repeats(key):
            self.nodes += 1
            return 0
        in_check = len(board.checkers()) > 0
        if depth <= 0 or ply >= MAX_PLY:
            return self.quiescence(ply, alpha, beta)
        self.tick()
        if ply > 0 and self.drawn(board):
            mated = in_check and not _has_move(board)
            return ply - MATE if mated else 0

        pv = beta - alpha > 1
        hit = None if excluded else engine.table.get(key)
        table_value = _search_score(hit.value, ply) if hit else NONE
        if (hit and selective and ply > 0 and not pv and hit.depth >= depth
                and _proves(hit.bound, table_value, alpha, beta)):
            return table_value
        first = hit.move if hit else 0
        if ply == 0 and self.best:
            first = _pack(self.best[0])

        raw = eval = NONE
        if selective and not in_check:
            if excluded:
                eval = here.eval
            else:
                raw = hit.eval if hit and hit.eval != NONE else self.evaluate(ply)
                if not hit:
                    #only for the evaluation: this bound proves nothing
                    engine.table.store(key, 0, NO_BOUND, raw, 0, UPPER)
                eval = self.adjusted(ply, raw)
        here.eval = eval
        improving = (not in_check and ply >= 2
                     and (self.line[ply - 2].eval == NONE or eval > self.line[ply - 2].eval))
        #The last move was hardly looked at, yet it cost the side that played it nothing.
        before = self.line[ply - 1].eval if ply else NONE
        if reduced_by >= 3 and eval != NONE and before != NONE and eval <= -before:
            depth += 1
        here.danger = _attacked(board)
        self.line[ply + 1].killers = (0, 0)
        self.line[ply + 2].cutoffs = 0

        if selective and not pv and not in_check and not excluded and abs(beta) < MATE_THRESHOLD:
            #The table may know better than the static evaluation.
            known = hit and _proves(hit.bound, table_value, eval, eval + 1)
            estimate = table_value if known else eval

            #So far ahead that a few quiet moves won't change it.
            if (depth <= 8 and estimate < MATE_THRESHOLD
                    and estimate - (30 + 46 * depth - 50 * improving) >= beta):
                return _div(estimate + beta, 2)
            #So far behind that only captures could help.
            if depth <= 3 and estimate + 250 * depth <= alpha:
                score = self.quiescence(ply, alpha, beta)
                if score <= alpha:
                    return score
            #Still ahead after passing. In pawn endings a pass can be better than any
            #move, so it proves nothing there.
            if (depth >= 3 and here.move is not None and estimate >= beta and eval >= beta
                    and _has_pieces(board)):
                reduction = 3 + depth // 3 + min((estimate - beta) // 200, 3)
                after = self.line[ply + 1]
                after.board, after.state = board.null_move(), None
                after.move = after.moved = None
                self.path.append(key)
                score = -self.negamax(ply + 1, depth - reduction, -beta, -beta + 1, not cut)
                self.path.pop()
                if score >= beta:
                    return beta if score >= MATE_THRESHOLD else score
            #A capture that wins well more than needed in a shallower search will win
            #enough in a full one, unless the table already says otherwise.
            target = beta + 180
            doubted = hit and hit.depth >= depth - 3 and table_value < target
            if depth >= 5 and target < MATE_THRESHOLD and not doubted:
                self.path.append(key)
                for move, order in self.moves(ply, first, True):
                    if order < 0:
                        break           #only losing captures are left
                    if not see_ge(board, move, target - eval):
                        continue
                    self.play(ply, move)
                    score = -self.quiescence(ply + 1, -target, -target + 1)
                    if score >= target:
                        score = -self.negamax(ply + 1, depth - 4, -target, -target + 1, not cut)
                    if score >= target:
                        self.path.pop()
                        engine.table.store(key, depth - 3, _table_score(score, ply), raw,
                                           _pack(move), LOWER)
                        return score if score >= MATE_THRESHOLD else score - 180
                self.path.pop()

        #Is the table's move the only good one? Then look at it more deeply.
        extension = 0
        if (hit and selective and ply > 0 and depth >= 6 and hit.move and hit.depth >= depth - 3
                and hit.bound != UPPER and abs(table_value) < MATE_THRESHOLD):
            target = table_value - 2 * depth
            here.excluded = hit.move
            score = self.negamax(ply, (depth - 1) // 2, target - 1, target, cut)
            here.excluded = 0
            if score < target:
                extension = 2 if not pv and score < target - 20 else 1
            elif target >= beta:
                return target           #even without it, another move is good enough
            elif table_value >= beta:
                extension = -2
        if ply > 72:
            extension = min(extension, 0)

        alpha_orig, best, best_move = alpha, -INF, None
        prune = selective and ply > 0 and _has_pieces(board)
        here.skip_quiets, here.tried = False, []
        tried = here.tried
        self.path.append(key)
        for move, order in self.moves(ply, first, False):
            packed = _pack(move)
            if packed == excluded:
                continue
            quiet = _is_quiet(board, move)
            history = 0
            if quiet:
                history = order if order < KILLER else self.quiet_history(ply, move)
            reduction = engine.reductions[min(depth, 63)][min(len(tried), 63)]
            if prune and best > -MATE_THRESHOLD:
                reduced = max(depth - _div(reduction, 1024), 0)
                if quiet:
                    if len(tried) >= (5 + 3 * depth * depth // 2) // (2 - improving):
                        here.skip_quiets = True
                        continue
                    #So far behind that a quiet move hardly ever makes up for it.
                    if (not in_check and reduced <= 7 and order < KILLER
                            and eval + 80 + 70 * reduced + _div(history, 128) <= alpha):
                        here.skip_quiets = True
                        continue
                    if reduced <= 8 and not see_ge(board, move, -25 * reduced * reduced):
                        continue
                elif depth <= 8 and order < 0 and not see_ge(board, move, -100 * depth):
                    continue

            self.play(ply, move)
            tried.append(move)
            deeper = depth - 1 + (extension if packed == first else 0)
            score = -INF
            if len(tried) > 1:
                shallow = deeper
                if selective and depth >= 2 and (quiet or order < 0):
                    reduction += 1024 * (not pv) + 1024 * cut + 512 * (not improving)
                    reduction -= 1024 * (order >= KILLER) + _div(history, 12)
                    #Where the evaluation needs a large correction, little is certain.
                    reduction -= 20 * abs(eval - raw) if raw != NONE else 0
                    #Replies to the other moves keep refuting them, so probably this one too.
                    reduction += 1024 * (self.line[ply + 1].cutoffs > 3)
                    reduction -= 1024 * (len(self.line[ply + 1].board.checkers()) > 0)
                    shallow = max(min(1, deeper), min(deeper, deeper - _div(reduction, 1024)))
                #Later moves only have to be shown to be worse, which a null window does
                #cheaply; one that isn't gets its full depth, then the full window.
                self.line[ply + 1].reduced = deeper - shallow
                score = -self.negamax(ply + 1, shallow, -alpha - 1, -alpha, True)
                if score > alpha and shallow < deeper:
                    score = -self.negamax(ply + 1, deeper, -alpha - 1, -alpha, not cut)
            if len(tried) == 1 or (score > alpha and pv):
                score = -self.negamax(ply + 1, deeper, -beta, -alpha, not pv and not cut)
            if score > best:
                best = score
                if score > alpha:
                    alpha, best_move = score, move
                    if ply == 0:
                        self.best, self.fresh = (move, score), True
                if alpha >= beta:
                    self.remember(ply, depth, tried)
                    #The move that allowed this was thought the best one: it isn't.
                    if ply > 0 and not excluded and len(self.line[ply - 1].tried) == 1:
                        self.credit(ply - 1, depth, -1)
                    here.cutoffs += 1
                    break
        self.path.pop()
        if not tried:
            #No move is legal, or only the excluded one.
            return alpha if excluded else ply - MATE if in_check else 0

        if not excluded:
            bound = LOWER if best >= beta else EXACT if best > alpha_orig else UPPER
            if (selective and not in_check and (best_move is None or _is_quiet(board, best_move))
                    and _proves(bound, best, eval, eval + 1) and abs(best) < MATE_THRESHOLD):
                self.learn_correction(ply, depth, best - eval)
            if bound == UPPER and ply > 0:
                self.credit(ply - 1, depth, 1)
            engine.table.store(key, depth, _table_score(best, ply), raw,
                               _pack(best_move) if best_move else 0, bound)
        return best

    #If the move just played from `ply` is quiet, try it earlier next time (`sign` 1, as no
    #reply to it is good enough), or later (-1).
    def credit(self, ply, depth, sign):
        here, move = self.line[ply], self.line[ply + 1].move
        if move is None or not _is_quiet(here.board, move):
            return
        bonus = max(0, min(1000, 100 * depth - 60)) * sign
        piece, to = int(here.board.piece_on(move.from_square)), int(move.to_square)
        key = _side(here.board), _risk(here.danger, move), int(move.from_square), to
        self.engine.quiet.nudge(key, bonus)
        if here.moved:
            self.engine.follow.nudge((0, *here.moved, piece, to), bonus)

    #The last move tried caused a cutoff. If it is quiet, try it earlier next time,
    #and the quiet moves tried before it later.
    def remember(self, ply, depth, tried):
        engine, here = self.engine, self.line[ply]
        board, best = here.board, tried[-1]
        if not _is_quiet(board, best):
            return
        if here.killers[0] != _pack(best):
            here.killers = _pack(best), here.killers[0]
        for move in tried:
            if not _is_quiet(board, move):
                continue
            bonus = max(0, min(1700, 170 * depth - 100)) * (1 if move is best else -1)
            piece, start = int(board.piece_on(move.from_square)), int(move.from_square)
            to = int(move.to_square)
            engine.quiet.nudge((_side(board), _risk(here.danger, move), start, to), bonus)
            if ply < EARLY:
                engine.early.nudge((ply, start, to), bonus)
            for back in range(min(ply, 1) + 1):
                if moved := self.line[ply - back].moved:
                    engine.follow.nudge((back, *moved, piece, to), bonus)

    #One depth, first with a narrow window around the last score
    def search_root(self, depth, last):
        width, alpha, beta = 15, -INF, INF
        if self.engine.selective and depth >= 4 and abs(last) < MATE_THRESHOLD:
            alpha, beta = last - width, last + width
        self.fresh = False
        while True:
            score = self.negamax(0, depth, alpha, beta, False)
            width *= 2
            if score <= alpha and alpha > -INF:
                beta = _div(alpha + beta, 2)
                alpha = -INF if width > 500 else max(score - width, -INF)
            elif score >= beta and beta < INF:
                beta = INF if width > 500 else min(score + width, INF)
            else:
                return

    #The root move, then the table's best moves
    def principal_variation(self, move, length):
        board, names, seen = copy.copy(self.line[0].board), [], []
        while move is not None:
            names.append(to_uci(board, move))
            seen.append(board.hash())
            board.play_unchecked(move)
            hit = self.engine.table.get(board.hash())
            if not hit or hit.bound == UPPER or len(names) >= length or board.hash() in seen:
                break
            move = next((m for m in board.generate_moves() if _pack(m) == hit.move), None)
        return names


#Full-window value of one position, for the tests
def value(board, depth, evaluator, engine, history=None):
    global nodes
    search = _Search(evaluator, engine, board, history)
    score = _outer_score(search.negamax(0, depth, -INF, INF, False))
    nodes = search.nodes
    return score


#(move, score, depth) of the deepest search the budget allows
def search(board, depth, time, evaluator, engine, history=None, info=None):
    global nodes
    legal = list(board.generate_moves())
    nodes = 0
    if not legal:
        return None, 0, 0
    deadline = None if time == math.inf else _time.monotonic() + max(0.0, time)
    engine.table.age = engine.table.age + 1 & 63
    engine.early.clear()
    run = _Search(evaluator, engine, board, history, deadline)
    best, score, reached = legal[0], 0, 0
    for d in range(1, min(depth, MAX_PLY - 1) + 1):
        try:
            run.search_root(d, score)
            stopped = False
        except _Timeout:
            stopped = True
        #A depth cut short still counts if it has a move: the previous best is
        #searched first, so any other move beat it.
        if not run.fresh:
            break
        changed, best = run.best[0] != best, run.best[0]
        latest = _outer_score(run.best[1])
        if not stopped:
            score, reached = latest, d
        if info and (not stopped or changed):
            try:
                info(depth=d, score=common.uci_score(latest), nodes=run.nodes,
                     pv=run.principal_variation(best, d))
            except Exception:
                info = None             #reporting must never cost the move
        #Mate within the depth searched can't be improved on. One further away may only
        #be remembered: stopping there, turn after turn, gets no closer to it.
        if (stopped or (deadline is not None and _time.monotonic() >= deadline)
                or MATE - abs(run.best[1]) <= d):
            break
    nodes = run.nodes
    return best, score, reached


def bestMove(board, depth=64, time=common.default_movetime, history=None, net=None, engine=None,
             info=None):
    move, _, _ = search(board, depth, time, net, engine or Engine(), history, info)
    return "0000" if move is None else to_uci(board, move)
